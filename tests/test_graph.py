import json

from enricher.clean import estimate_tokens
from enricher.graph import enrich_domain
from enricher.models import Action
from tests.fakes import (FOUNDER, FakeFetcher, FakeLLM, FakeSearch, a_site, extraction, jane, link,
                         make_deps, page)
from enricher.models import LLMExtraction, LLMPerson


def full_site() -> dict[str, str]:
    return {
        "https://full.co/": page(link("/about", "About"), "hi@full.co"),
        "https://full.co/about": page("<p>Jane Doe, CEO</p>",
                                      link("https://linkedin.com/in/jane-doe", "Jane Doe")),
    }


def open_page(index: int) -> Action:
    return Action(kind="open_page", link_index=index, reason="look")


SEARCH = Action(kind="search_people", link_index=None, reason="no leaders")


async def test_complete_first_pass_skips_the_loop() -> None:
    llm = FakeLLM({"full.co": extraction(jane("https://full.co/about"))})
    record = await enrich_domain("full.co", make_deps(FakeFetcher(full_site()), llm))
    assert record.stats.rounds == 0 and record.stats.llm_requests == 1
    assert record.status == "ok" and record.stats.stop_reason == "complete"
    assert record.leaders[0].linkedin_url == "https://www.linkedin.com/in/jane-doe"


async def test_missing_leader_triggers_search() -> None:
    sites = {"https://noteam.co/": page("hi@noteam.co")}
    llm = FakeLLM({"noteam.co": extraction()}, [SEARCH])
    record = await enrich_domain("noteam.co", make_deps(FakeFetcher(sites), llm, FakeSearch([FOUNDER])))
    assert record.leaders[0].found_via == "search"
    assert record.stats.facts_added_by_loop >= 1
    assert record.stats.llm_requests == 2  # no extraction after a search


async def test_failed_chooser_uses_top_ranked_link() -> None:
    llm = FakeLLM({"a.co": extraction()}, broken=(Action,))
    record = await enrich_domain("a.co", make_deps(FakeFetcher(a_site()), llm))
    assert "https://a.co/contact" in record.pages


async def test_failed_extraction_keeps_harvested_emails() -> None:
    llm = FakeLLM(broken=(LLMExtraction,))
    record = await enrich_domain("a.co", make_deps(FakeFetcher(a_site()), llm))
    assert record.status == "partial" and record.emails == ["info@a.co"]
    assert record.errors


async def test_dead_site_makes_no_llm_call() -> None:
    fetcher = FakeFetcher({})
    record = await enrich_domain("dead.co", make_deps(fetcher, FakeLLM()))
    assert record.status == "failed" and record.stats.llm_requests == 0
    assert fetcher.calls == ["https://dead.co/", "https://www.dead.co/"]


async def test_redirect_to_new_domain_is_followed() -> None:
    fetcher = FakeFetcher({"https://new.co/": page("hi@new.co")},
                          {"https://old.co/": "https://new.co/"})
    assert (await enrich_domain("old.co", make_deps(fetcher, FakeLLM()))).emails == ["hi@new.co"]


async def test_subpage_redirecting_elsewhere_is_ignored() -> None:
    sites = {"https://a.co/": page(link("/careers", "Careers")),
             "https://jobs.example/": page("boss@a.co")}
    fetcher = FakeFetcher(sites, {"https://a.co/careers": "https://jobs.example/"})
    record = await enrich_domain("a.co", make_deps(fetcher, FakeLLM()))
    assert record.emails == []


async def test_repeated_search_is_replaced_and_rounds_are_capped() -> None:
    search = FakeSearch()
    llm = FakeLLM({"a.co": extraction()}, [SEARCH, SEARCH, SEARCH, SEARCH])
    record = await enrich_domain("a.co", make_deps(FakeFetcher(a_site()), llm, search))
    assert search.founder_calls == 1
    assert "https://a.co/contact" in record.pages
    assert record.stats.rounds <= 3 and len(record.pages) <= 6


async def test_later_round_never_deletes_a_fact() -> None:
    sites = a_site()
    sites["https://a.co/about"] = page("<p>Jane Doe, CEO</p>")
    llm = FakeLLM({"a.co": extraction(jane("https://a.co/about"))}, [open_page(0)])
    record = await enrich_domain("a.co", make_deps(FakeFetcher(sites), llm))
    assert [p.name for p in record.leaders] == ["Jane Doe"] and record.overview == "One. Two."


async def test_one_sentence_overview_is_left_missing() -> None:
    llm = FakeLLM({"a.co": extraction(overview="Only one.")})
    record = await enrich_domain("a.co", make_deps(FakeFetcher(a_site()), llm))
    assert record.overview is None


async def test_full_rulebook_still_fits_the_request_cap() -> None:
    sizes: list[int] = []

    class Measuring(FakeLLM):
        async def complete(self, schema, system, user, max_output_tokens):
            if schema is LLMExtraction:
                sizes.append(estimate_tokens(system + user + json.dumps(schema.model_json_schema()))
                             + max_output_tokens)
            return await super().complete(schema, system, user, max_output_tokens)

    sites = {"https://a.co/": page("".join(f"<p>line {i} of text</p>" for i in range(3000)))}
    deps = make_deps(FakeFetcher(sites), Measuring())
    deps.rules = [f"{i} " + "x" * 197 for i in range(15)]
    await enrich_domain("a.co", deps)
    assert sizes and max(sizes) <= 7000


async def test_search_runs_after_a_round_that_found_nothing() -> None:
    search = FakeSearch([FOUNDER])
    llm = FakeLLM({"a.co": extraction()}, [open_page(0), open_page(0), open_page(0)])
    sites = a_site() | {"https://a.co/pricing": page("Plans")}
    record = await enrich_domain("a.co", make_deps(FakeFetcher(sites), llm, search))
    assert search.founder_calls == 1 and record.leaders[0].name == "Sam Lee"


async def test_dropped_company_person_is_explained_in_errors() -> None:
    llm = FakeLLM({"a.co": extraction(jane("https://a.co/"))})
    record = await enrich_domain("a.co", make_deps(FakeFetcher(a_site()), llm))
    assert "rejected Jane Doe: name not found on the page" in record.errors


async def test_founders_are_searched_when_only_another_officer_is_known() -> None:
    counsel = LLMPerson(name="Tracy Lane", role="General Counsel", affiliation="company",
                        evidence="Tracy Lane, General Counsel", source_url="https://a.co/")
    sites = a_site() | {"https://a.co/": a_site()["https://a.co/"] + "<p>Tracy Lane, General Counsel</p>"}
    search = FakeSearch([FOUNDER])
    llm = FakeLLM({"a.co": extraction(counsel)}, [open_page(0), open_page(0), open_page(0)])
    record = await enrich_domain("a.co", make_deps(FakeFetcher(sites), llm, search))
    assert search.founder_calls == 1
    assert [p.name for p in record.leaders] == ["Tracy Lane", "Sam Lee"]
