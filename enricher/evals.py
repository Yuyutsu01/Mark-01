"""Run a rulebook version on the labelled companies, using saved pages.

  python -m enricher.evals save linear.app render.com   # capture pages to label
  python -m enricher.evals run --mode loop              # score the current version
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Literal

from bs4 import BeautifulSoup
from pydantic import BaseModel

from enricher.clean import build_context, html_to_markdown
from enricher.config import Settings, load_settings
from enricher.discover import rank_links
from enricher.graph import Deps, context_budget, enrich_domain
from enricher.harvest import harvest_emails, harvest_linkedin
from enricher.llm import LLMError, extract
from enricher.metrics import (GoldPerson, append_jsonl, build_report, score_emails,
                              score_linkedin, score_people, stamp)
from enricher.models import CompanyRecord, FetchResult
from enricher.rules import PROMPTS, current_version, load_version
from enricher.score import calculate_confidence
from enricher.verify import normalize, verify_people

GOLD = Path(__file__).resolve().parent.parent / "gold"
Split = Literal["practice", "hidden"]
Mode = Literal["extract", "pipeline", "loop"]


class EvalError(Exception):
    pass


class Company(BaseModel):
    domain: str
    split: Split
    people: list[GoldPerson] = []
    emails: list[str] = []


def _page_key(url: str) -> str:
    """A live site may answer as www.; replay has to treat both the same."""
    return url.replace("://www.", "://", 1).rstrip("/")


class SavedPages:
    """Stands in for the fetcher, so every run sees the same pages."""

    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = {_page_key(url): html for url, html in pages.items()}

    async def fetch(self, url: str) -> FetchResult:
        html = self.pages.get(_page_key(url))
        if html is None:
            return FetchResult(url=url, final_url=url, status="not_found", error="not saved")
        return FetchResult(url=url, final_url=url, status="ok", http_status=200, html=html)


def load_labels(gold: Path = GOLD) -> list[Company]:
    path = gold / "labels.json"
    if not path.exists():
        raise EvalError(f"No labels yet: {path} is missing. See gold/README.md.")
    return [Company.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]


def _saved(gold: Path, domain: str) -> dict[str, str]:
    path = gold / "pages" / f"{domain}.json"
    if not path.exists():
        raise EvalError(f"No saved pages for {domain}: {path} is missing.")
    return json.loads(path.read_text(encoding="utf-8"))


async def _extract_once(company: Company, pages: dict[str, str], deps: Deps) -> CompanyRecord:
    """One LLM request over the saved pages: no crawling, no loop."""
    record = CompanyRecord(domain=company.domain, status="partial",
                           pages={url: "ok" for url in pages})
    markdown = {url: html_to_markdown(html) for url, html in pages.items()}
    links = []
    for html in pages.values():
        record.emails += [e for e in harvest_emails(html, {company.domain})
                          if e not in record.emails]
        links += harvest_linkedin(html)
    context = build_context(markdown, context_budget(deps.settings, deps.rules, ""))
    result, usage = await extract(deps.llm, company.domain, context, deps.rules,
                                  max_output_tokens=deps.settings.output_tokens)
    record.usage = usage
    record.overview, record.target_audience = result.overview, result.target_audience
    record.leaders = verify_people(result.people, markdown, links,
                                   company.domain.split(".")[0])
    record.confidence = calculate_confidence(record)
    return record


def _grade(company: Company, record: CompanyRecord) -> tuple[dict[str, float], list[str]]:
    people = score_people(record.leaders, company.people)
    emails = score_emails(record.emails, company.emails)
    gold = {normalize(p.name): p for p in company.people}
    found = {normalize(p.name): p for p in record.leaders}
    both = gold.keys() & found.keys()
    right_roles = sum(normalize(gold[n].role or "") == normalize(found[n].role or "") for n in both)
    accuracy = (people.f1 + emails.f1) / 2
    metrics = {
        "precision": people.precision, "recall": people.recall, "f1": people.f1,
        "role_accuracy": right_roles / len(both) if both else 1.0,
        "linkedin_precision": score_linkedin(record.leaders, company.people).precision,
        "email_precision": emails.precision, "email_recall": emails.recall,
        "confidence_gap": abs(record.confidence - accuracy),
        "fields_filled": float(sum(bool(v) for v in [
            record.overview, record.target_audience, record.emails, record.leaders,
            any(p.linkedin_url for p in record.leaders)])),
        "tokens": float(record.usage.input_tokens + record.usage.output_tokens),
        "cost_usd": record.usage.cost_usd,
    }
    failures = [f"{company.domain}: listed {found[n].name!r}, who is not a leader "
                f"(source {found[n].source_url})" for n in found.keys() - gold.keys()]
    failures += [f"{company.domain}: missed {gold[n].name!r}" for n in gold.keys() - found.keys()]
    failures += [f"{company.domain}: wrong role for {gold[n].name!r}: {found[n].role!r}, "
                 f"expected {gold[n].role!r}" for n in both
                 if normalize(gold[n].role or "") != normalize(found[n].role or "")]
    return metrics, failures


async def evaluate_detailed(version: str, split: Split, mode: Mode, *, gold: Path = GOLD,
                            prompts: Path = PROMPTS, llm: Any = None,
                            settings: Settings | None = None) -> tuple[dict[str, float], list[str]]:
    companies = [c for c in load_labels(gold) if c.split == split]
    if not companies:
        raise EvalError(f"labels.json has no {split} companies.")
    settings = settings or load_settings()
    settings.metrics_dir = None
    if mode == "pipeline":
        settings.max_rounds = 0
    if llm is None:
        from enricher.cli import make_llm

        if not settings.groq_api_key:
            raise EvalError("GROQ_API_KEY is missing.")
        llm = make_llm(settings)
    rules = load_version(version, prompts).rules
    rows: list[dict[str, float]] = []
    failures: list[str] = []
    for company in companies:
        pages = _saved(gold, company.domain)
        deps = Deps(fetcher=SavedPages(pages), llm=llm, search=None, rules=rules,
                    settings=settings, agent_version=version)
        if mode == "extract":
            record = await _extract_once(company, pages, deps)
        else:
            record = await enrich_domain(company.domain, deps)
            if any("failed: rate limit" in e for e in record.errors):
                raise EvalError(f"Rate limit hit at {company.domain}: scores would be wrong.")
        metrics, wrong = _grade(company, record)
        rows.append(metrics)
        failures += wrong
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}, failures


async def evaluate(version: str, split: Split, mode: Mode, **kwargs: Any) -> dict[str, float]:
    return (await evaluate_detailed(version, split, mode, **kwargs))[0]


def slim(html: str) -> str:
    """Drop what the agent never reads, so saved pages stay small enough to keep."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "svg", "noscript", "iframe"]):
        tag.decompose()
    return str(soup)


async def save_pages(domains: list[str], gold: Path = GOLD) -> None:
    from enricher.fetch import Fetcher

    settings = load_settings()
    (gold / "pages").mkdir(parents=True, exist_ok=True)
    async with Fetcher(settings.page_timeout, settings.retries) as fetcher:
        for domain in domains:
            home = await fetcher.fetch(f"https://{domain}/")
            if home.status != "ok":
                print(f"{domain}: {home.status}, nothing saved")
                continue
            pages = {f"https://{domain}/": home.html}
            for link in rank_links(home.html, home.final_url, {domain}):
                if len(pages) >= settings.max_pages:
                    break
                result = await fetcher.fetch(link.url)
                if result.status == "ok":
                    pages[link.url] = result.html
            (gold / "pages" / f"{domain}.json").write_text(json.dumps({url: slim(html) for url, html in pages.items()}),
                                                    encoding="utf-8")
            print(f"{domain}: saved {len(pages)} pages")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enricher.evals")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("save").add_argument("domains", nargs="+")
    run = commands.add_parser("run")
    run.add_argument("--mode", choices=["extract", "pipeline", "loop"], default="loop")
    run.add_argument("--split", choices=["practice", "hidden"], action="append")
    args = parser.parse_args(argv)
    if args.command == "save":
        asyncio.run(save_pages(args.domains))
        return 0
    metrics_dir = Path("metrics")
    version = current_version()
    for split in args.split or ["practice", "hidden"]:
        try:
            scores = asyncio.run(evaluate(version, split, args.mode))
        except (EvalError, LLMError) as exc:
            print(exc, file=sys.stderr)
            return 2
        print(split, json.dumps(scores, indent=2))
        append_jsonl(metrics_dir / "evals.jsonl", stamp(
            {"agent_version": version, "parent": load_version(version).parent, "split": split,
             "mode": args.mode, "promoted": None, **scores}, load_settings().model))
    build_report(metrics_dir / "runs.jsonl", metrics_dir / "evals.jsonl",
                 metrics_dir / "report.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
