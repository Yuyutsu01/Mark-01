"""The verified gap loop: read, extract, verify, find gaps, choose, act."""
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, TypedDict
from urllib.parse import urlsplit

from langgraph.graph import END, StateGraph

from enricher.clean import build_context, estimate_tokens, html_to_markdown
from enricher.config import Settings
from enricher.discover import guess_urls, normalize_url, rank_links
from enricher.gaps import find_gaps, should_stop
from enricher.harvest import harvest_emails, harvest_linkedin, host_matches
from enricher.llm import LLMError, choose_action, extract
from enricher.models import Action, CompanyRecord, Link, LinkedInLink, LLMPerson
from enricher.score import calculate_confidence, derive_status
from enricher.verify import (MAX_PEOPLE, explain_rejections, match_linkedin, normalize,
                             split_sentences, trim_to_two_sentences, verify_people)

log = logging.getLogger("enricher")
GUESS_SCORE = 1
PROMPT_OVERHEAD_TOKENS = 600
CHOOSER_TOKENS = 1_500
TOP_ROLE = re.compile(r"founder|\bceo\b|\bcto\b|chief executive", re.IGNORECASE)


@dataclass
class Deps:
    fetcher: Any
    llm: Any
    search: Any | None
    rules: list[str] = field(default_factory=list)
    settings: Settings = field(default_factory=Settings)
    agent_version: str = "v001"


@dataclass
class Run:
    record: CompanyRecord
    deps: Deps
    domains: set[str]
    pages: dict[str, str] = field(default_factory=dict)  # url -> markdown
    linkedin: dict[str, LinkedInLink] = field(default_factory=dict)
    links: dict[str, Link] = field(default_factory=dict)
    unseen: list[str] = field(default_factory=list)  # pages not yet sent to the LLM
    proposed: list[LLMPerson] = field(default_factory=list)
    feedback: str = ""
    history: list[Action] = field(default_factory=list)
    action: Action | None = None
    retried: bool = False
    retrying: bool = False
    searched_founders: bool = False
    searched_names: set[str] = field(default_factory=set)
    facts_before_round: int = 0
    facts_first_pass: int | None = None
    idle_rounds: int = 0
    stop_reason: str = ""

    def unread_links(self) -> list[Link]:
        if len(self.record.pages) >= self.deps.settings.max_pages:
            return []
        read = {normalize_url(url) for url in self.record.pages}
        ranked = sorted(self.links.values(), key=lambda l: -l.score)
        return [l for l in ranked if l.url not in read]

    def has_top_leader(self) -> bool:
        return any(TOP_ROLE.search(p.role or "") for p in self.record.leaders)

    def names_to_search(self) -> list[str]:
        return [p.name for p in self.record.leaders
                if not p.linkedin_url and p.name not in self.searched_names]

    def can_search(self) -> bool:
        if self.deps.search is None:
            return False
        if not self.has_top_leader() and not self.searched_founders:
            return True
        return bool(self.names_to_search())


class State(TypedDict):
    run: Run


def context_budget(settings: Settings, rules: list[str], feedback: str) -> int:
    """Rules and retry feedback come out of the page text, so a request stays under the cap."""
    extra = estimate_tokens("\n".join(rules) + feedback) + 2 * len(rules)
    room = settings.max_request_tokens - settings.output_tokens - PROMPT_OVERHEAD_TOKENS - extra
    return min(settings.context_tokens, room)


def fact_count(record: CompanyRecord) -> int:
    people = sum(1 + bool(p.role) + bool(p.linkedin_url) for p in record.leaders)
    return bool(record.overview) + bool(record.target_audience) + len(record.emails) + people


async def load_page(run: Run, url: str, homepage: bool = False) -> bool:
    record = run.record
    if len(record.pages) >= run.deps.settings.max_pages:
        return False
    result = await run.deps.fetcher.fetch(url)
    record.pages[url] = result.status
    log.info("fetch %s -> %s", url, result.status)
    if result.status != "ok":
        record.errors.append(f"{url}: {result.error or result.status}")
        return False
    host = (urlsplit(result.final_url).hostname or "").lower()
    if homepage:
        run.domains.add(host.removeprefix("www."))  # follow a rebrand
    elif not host_matches(host, run.domains):
        record.errors.append(f"{url}: redirected off site to {host}, ignored")
        return False
    final = normalize_url(result.final_url)
    if final in run.pages:
        return False
    run.pages[final] = html_to_markdown(result.html)
    run.unseen.append(final)
    for email in harvest_emails(result.html, run.domains):
        if email not in record.emails:
            record.emails.append(email)
    for item in harvest_linkedin(result.html):
        run.linkedin.setdefault(item.url, item)
    for found in rank_links(result.html, result.final_url, run.domains):
        run.links.setdefault(found.url, found)
    return True


async def read(state: State) -> State:
    run = state["run"]
    domain = run.record.domain
    if not await load_page(run, f"https://{domain}/", homepage=True):
        if not await load_page(run, f"https://www.{domain}/", homepage=True):
            run.stop_reason = "no_pages"
            return state
    site = next((d for d in run.domains if d != domain), domain)
    ranked = sorted(run.links.values(), key=lambda l: -l.score)
    for url in guess_urls(site, ranked):
        run.links.setdefault(url, Link(url=url, text="guessed", score=GUESS_SCORE))
    for found in run.unread_links()[: run.deps.settings.first_pages - 1]:
        await load_page(run, found.url)
    return state


async def extract_step(state: State) -> State:
    run = state["run"]
    record, settings = run.record, run.deps.settings
    run.proposed = []
    urls, run.unseen = run.unseen, []
    if not urls or record.stats.llm_requests >= settings.max_llm_requests:
        return state
    context = build_context({url: run.pages[url] for url in urls},
                            context_budget(settings, run.deps.rules, run.feedback))
    estimate = estimate_tokens(context) + settings.output_tokens + PROMPT_OVERHEAD_TOKENS
    if record.usage.input_tokens + record.usage.output_tokens + estimate > settings.max_tokens:
        record.errors.append("extraction skipped: token budget")
        return state
    record.stats.llm_requests += 1
    log.info("extract: reading %d page(s) with the model", len(urls))
    try:
        result, usage = await extract(run.deps.llm, record.domain, context, run.deps.rules,
                                      run.feedback, settings.output_tokens)
    except LLMError as exc:
        record.errors.append(f"extraction failed: {exc}")
        log.info("extract failed: %s", exc)
        return state
    record.usage.add(usage)
    run.feedback = ""
    overview = trim_to_two_sentences(result.overview or "")
    if not record.overview and len(split_sentences(overview)) == 2:
        record.overview = overview
    record.target_audience = record.target_audience or (result.target_audience or "").strip() or None
    run.proposed = result.people
    return state


async def verify_step(state: State) -> State:
    run = state["run"]
    record = run.record
    links = list(run.linkedin.values())
    if run.proposed:
        company = record.domain.split(".")[0]
        rejected = explain_rejections(run.proposed, run.pages, company)
        quotes = {p.name: p.evidence for p in run.proposed}
        if not run.retrying:  # a retry re-proposes the same people
            record.stats.people_proposed += len(run.proposed)
            record.stats.people_verified += len(run.proposed) - len(rejected)
        run.feedback = "\n".join(rejected[:MAX_PEOPLE])
        # Investors and customers are expected drops; a dropped staff member is worth seeing.
        for reason in rejected:
            note = f"rejected {reason}"
            if "evidence" in reason:
                note += f" (quoted: {quotes.get(reason.split(':')[0], '')[:120]!r})"
            if "not company staff" not in reason and note not in record.errors:
                record.errors.append(note)
        for leader in verify_people(run.proposed, run.pages, links, company):
            known = next((p for p in record.leaders
                          if normalize(p.name) == normalize(leader.name)), None)
            if known is None:
                if len(record.leaders) < MAX_PEOPLE:
                    record.leaders.append(leader)
            else:
                known.role = known.role or leader.role
    for person in record.leaders:  # a later page may carry the profile link
        if not person.linkedin_url and (url := match_linkedin(person.name, links)):
            person.linkedin_url, person.linkedin_via = url, "website"
    run.retrying = False
    if run.proposed:
        log.info("verify: %d proposed, %d leader(s) kept in total",
                 len(run.proposed), len(record.leaders))
    return state


async def gaps_step(state: State) -> State:
    run = state["run"]
    record = run.record
    facts = fact_count(record)
    if run.facts_first_pass is None:
        run.facts_first_pass = facts
    else:
        run.idle_rounds = 0 if facts > run.facts_before_round else run.idle_rounds + 1
    record.stats.facts_added_by_loop = facts - run.facts_first_pass
    run.stop_reason = should_stop(find_gaps(record), record.stats, record.usage,
                                  run.idle_rounds, run.deps.settings) or ""
    return state


def _allowed(run: Run, action: Action, links: list[Link]) -> bool:
    if action.kind == "open_page":
        return action.link_index is not None and 0 <= action.link_index < len(links)
    if action.kind == "search_people":
        return run.can_search()
    if action.kind == "retry_extract":
        return not run.retried and bool(run.feedback)
    return True


async def choose(state: State) -> State:
    run = state["run"]
    record = run.record
    links = run.unread_links()
    action: Action | None = None
    # Pages have stopped paying off and nobody is found yet: search before giving up.
    if (run.idle_rounds and not run.has_top_leader() and not run.searched_founders
            and run.can_search()):
        run.action = Action(kind="search_people", link_index=None, reason="no founder or chief on the pages")
        return state
    used = record.usage.input_tokens + record.usage.output_tokens
    if (record.stats.llm_requests < run.deps.settings.max_llm_requests
            and used + CHOOSER_TOKENS <= run.deps.settings.max_tokens):
        record.stats.llm_requests += 1
        try:
            action, usage = await choose_action(run.deps.llm, record.domain, find_gaps(record),
                                                links, run.history)
            record.usage.add(usage)
        except LLMError as exc:
            record.errors.append(f"chooser failed: {exc}")
    if action is None or not _allowed(run, action, links):
        # Refused or missing choice: take the top unread link instead.
        if links:
            action = Action(kind="open_page", link_index=0, reason="fallback")
        elif run.can_search():
            action = Action(kind="search_people", link_index=None, reason="fallback")
        else:
            run.stop_reason = "no_progress"
            return state
    if action.kind == "stop":
        run.stop_reason = "agent_stop"
    run.action = action
    return state


async def _search(run: Run) -> None:
    record, search = run.record, run.deps.search
    company = record.domain.split(".")[0]
    if not run.has_top_leader() and not run.searched_founders:
        run.searched_founders = True
        known = {normalize(p.name) for p in record.leaders}
        for found in await search.find_founders(company):
            if normalize(found.name) not in known and len(record.leaders) < MAX_PEOPLE:
                record.leaders.append(found)
    for person in record.leaders:
        if person.name in run.names_to_search():
            run.searched_names.add(person.name)
            if url := await search.find_linkedin(person.name, company):
                person.linkedin_url, person.linkedin_via = url, "search"
    record.errors.extend(e for e in search.errors if e not in record.errors)


async def act(state: State) -> State:
    run = state["run"]
    action = run.action
    assert action is not None
    run.facts_before_round = fact_count(run.record)
    run.record.stats.rounds += 1
    run.history.append(action)
    log.info("round %d: %s (%s)", run.record.stats.rounds, action.kind, action.reason[:100])
    if action.kind == "open_page":
        await load_page(run, run.unread_links()[action.link_index or 0].url)
    elif action.kind == "retry_extract":
        run.retried = run.retrying = True
        run.unseen = list(run.pages)
    else:
        await _search(run)
    return state


def build_graph() -> Any:
    graph = StateGraph(State)
    for name, node in [("read", read), ("extract", extract_step), ("verify", verify_step),
                       ("find_gaps", gaps_step), ("choose", choose), ("act", act)]:
        graph.add_node(name, node)
    graph.set_entry_point("read")
    graph.add_conditional_edges("read", lambda s: END if s["run"].stop_reason else "extract")
    graph.add_edge("extract", "verify")
    graph.add_edge("verify", "find_gaps")
    graph.add_conditional_edges("find_gaps", lambda s: END if s["run"].stop_reason else "choose")
    graph.add_conditional_edges("choose", lambda s: END if s["run"].stop_reason else "act")
    graph.add_conditional_edges(
        "act", lambda s: "find_gaps" if s["run"].action.kind == "search_people" else "extract")
    return graph.compile()


GRAPH = build_graph()


def finish(record: CompanyRecord, stop_reason: str, started: float) -> CompanyRecord:
    record.stats.stop_reason = stop_reason
    log.info("stop: %s", stop_reason)
    record.stats.seconds = round(time.monotonic() - started, 2)
    record.confidence = calculate_confidence(record)
    record.status = derive_status(record)
    return record


async def enrich_domain(domain: str, deps: Deps,
                        record: CompanyRecord | None = None) -> CompanyRecord:
    """Pass `record` to keep what was found if the caller cancels this."""
    started = time.monotonic()
    record = record or CompanyRecord(domain=domain, status="failed")
    record.stats.agent_version = deps.agent_version
    if deps.search is not None:
        deps.search.reset(domain.split(".")[0])
    run = Run(record=record, deps=deps, domains={domain})
    await GRAPH.ainvoke({"run": run}, {"recursion_limit": 60})
    return finish(record, run.stop_reason, started)
