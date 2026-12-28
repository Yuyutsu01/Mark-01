"""Fakes for every outside service, shared by the loop, CLI and eval tests."""
import re
from typing import Any

from enricher.config import Settings
from enricher.graph import Deps
from enricher.llm import LLMError
from enricher.models import Action, FetchResult, Leader, LLMExtraction, LLMPerson, Usage

FILLER = "<p>We build useful tools for developers.</p>"


def page(*parts: str) -> str:
    return "<html><body>" + "".join(parts) + FILLER + "</body></html>"


def link(href: str, text: str) -> str:
    return f'<a href="{href}">{text}</a>'


class FakeFetcher:
    def __init__(self, sites: dict[str, str], redirects: dict[str, str] | None = None) -> None:
        self.sites, self.redirects = sites, redirects or {}
        self.calls: list[str] = []

    async def fetch(self, url: str) -> FetchResult:
        self.calls.append(url)
        final = self.redirects.get(url, url)
        if final in self.sites:
            return FetchResult(url=url, final_url=final, status="ok", http_status=200,
                               html=self.sites[final])
        return FetchResult(url=url, final_url=url, status="error", error="unreachable")


def extraction(*people: LLMPerson, overview: str | None = "One. Two.",
               audience: str | None = "developers") -> LLMExtraction:
    return LLMExtraction(overview=overview, target_audience=audience, people=list(people))


def jane(url: str) -> LLMPerson:
    return LLMPerson(name="Jane Doe", role="CEO", affiliation="company",
                     evidence="Jane Doe, CEO", source_url=url)


class FakeLLM:
    def __init__(self, extractions: dict[str, LLMExtraction] | None = None,
                 actions: list[Action] | None = None, broken: tuple[type, ...] = ()) -> None:
        self.extractions = extractions or {}
        self.actions = list(actions or [])
        self.broken = broken

    async def complete(self, schema: type, system: str, user: str, max_output_tokens: int) -> Any:
        if schema in self.broken:
            raise LLMError("broken")
        usage = Usage(input_tokens=100, output_tokens=20)
        if schema is Action:
            action = self.actions.pop(0) if self.actions else Action(
                kind="stop", link_index=None, reason="done")
            return action, usage
        domain = re.search(r"Company domain: (\S+)", user).group(1)
        return self.extractions.get(domain, extraction(overview=None, audience=None)), usage


class FakeSearch:
    def __init__(self, founders: list[Leader] | None = None) -> None:
        self.founders = founders or []
        self.errors: list[str] = []
        self.founder_calls = 0

    def reset(self, company: str) -> None:
        pass

    async def find_founders(self, company: str) -> list[Leader]:
        self.founder_calls += 1
        return [f.model_copy() for f in self.founders]

    async def find_linkedin(self, name: str, company: str) -> str | None:
        return None


FOUNDER = Leader(name="Sam Lee", role="FOUNDER", linkedin_url="https://www.linkedin.com/in/sam",
                 found_via="search", linkedin_via="search",
                 source_url="https://www.linkedin.com/in/sam")


def make_deps(fetcher: FakeFetcher, llm: FakeLLM, search: FakeSearch | None = None) -> Deps:
    return Deps(fetcher=fetcher, llm=llm, search=search, rules=[], settings=Settings())


def a_site() -> dict[str, str]:
    return {
        "https://a.co/": page(link("/about", "About"), link("/team", "Team"),
                              link("/contact", "Contact"), "info@a.co"),
        "https://a.co/about": page("About us"),
        "https://a.co/team": page("Our team"),
        "https://a.co/contact": page("Contact us"),
    }
