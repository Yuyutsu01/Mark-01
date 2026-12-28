"""Tavily lookup for founders and LinkedIn URLs. Results are marked "search"."""
import re
from typing import Any
from urllib.parse import urlsplit

from enricher.models import Leader

ROLE = re.compile(r"co-?founder|founder|\bceo\b|\bcto\b", re.IGNORECASE)


def _profile(url: str) -> str | None:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    match = re.match(r"/in/([^/]+)", parts.path)
    if match and (host == "linkedin.com" or host.endswith(".linkedin.com")):
        return f"https://www.linkedin.com/in/{match.group(1)}"
    return None


def _mentions(text: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)", text.lower()) is not None


def _header(result: dict[str, Any]) -> tuple[str, str]:
    """(name, headline + current role) of a profile. Tavily often gives the bare URL
    as the title and puts these at the top of the text."""
    title, content = result.get("title", ""), result.get("content", "")
    found = re.match(r"\s*#\s*(.+?)\s+Headline:\s*(.*?)(?:\s+Seniority:|\s+Location:|$)",
                     content, re.DOTALL)
    if title.startswith("http") or not title:
        if not found:
            return "", ""
        return found.group(1).strip(), " ".join(found.group(2).split())
    name = re.split(r"\s+[-–—|]\s+", title)[0].strip()
    return name, title[len(name):]


FORMER = re.compile(r"\bformer\b|\bex[- ]|\bpreviously\b", re.IGNORECASE)


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _company_leaders(result: dict[str, Any], company: str) -> list[Leader]:
    """The "Leadership" list of this company's own LinkedIn page, as the search shows it.
    Both the page's address and its heading have to be the company's."""
    url, content = result.get("url", ""), result.get("content", "")
    slug = re.match(r"https?://(?:[\w-]+\.)?linkedin\.com/company/([^/?#]+)", url)
    heading = re.match(r"\s*#\s+(.+)", content)
    section = re.search(r"## Leadership\s+(.*?)(?=\n\s*#|\s##\s|\Z)", content, re.DOTALL)
    name = _squash(company)
    if not (slug and heading and section):
        return []
    if _squash(slug.group(1)) not in {name + end for end in ("", "ai", "io", "com", "hq")}:
        return []
    if _squash(heading.group(1).split(" ## ")[0]) != name:
        return []
    people = []
    for item in re.split(r"(?:^|\s)-\s+", section.group(1)):
        person, _, role = " ".join(item.split()).partition(", ")
        if len(person.split()) >= 2 and ROLE.search(role):
            people.append(Leader(name=person, role=role, found_via="search", source_url=url))
    return people


class FounderSearch:
    def __init__(self, client: Any, max_searches: int = 5) -> None:
        self.client = client
        self.max_searches = max_searches
        self._used: dict[str, int] = {}
        self.errors: list[str] = []

    def reset(self, company: str) -> None:
        self._used.pop(company.lower(), None)
        self.errors = []

    async def _search(self, query: str, company: str) -> list[dict[str, Any]]:
        key = company.lower()
        if self._used.get(key, 0) >= self.max_searches:
            return []
        self._used[key] = self._used.get(key, 0) + 1
        try:
            response = await self.client.search(query, search_depth="basic", max_results=5,
                                                include_domains=["linkedin.com"])
            return list(response.get("results", []))
        except Exception as exc:  # search is optional: never fail the run
            self.errors.append(f"search failed: {type(exc).__name__}")
            return []

    async def find_linkedin(self, name: str, company: str) -> str | None:
        for result in await self._search(f'"{name}" {company} LinkedIn', company):
            url = _profile(result.get("url", ""))
            owner, _ = _header(result)
            text = f"{result.get('title', '')} {result.get('content', '')}"
            if url and _mentions(owner, name) and _mentions(text, company):
                return url
        return None

    async def find_founders(self, company: str) -> list[Leader]:
        leaders: dict[str, Leader] = {}
        for result in await self._search(f"{company} founder CEO CTO LinkedIn", company):
            for person in _company_leaders(result, company):
                leaders.setdefault(person.name.lower(), person)
            url = _profile(result.get("url", ""))
            name, about = _header(result)
            roles = list({r.lower(): r for r in ROLE.findall(about)}.values())
            if (not url or not roles or not _mentions(about, company) or FORMER.search(about)
                    or len(name.split()) < 2):
                continue
            role = ", ".join(r.upper() if len(r) == 3 else r for r in roles)
            leaders.setdefault(name.lower(), Leader(
                name=name, role=role, linkedin_url=url, found_via="search",
                linkedin_via="search", source_url=url))
        return list(leaders.values())
