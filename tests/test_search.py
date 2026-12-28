from typing import Any

from enricher.search import FounderSearch

JANE_URL = "https://www.linkedin.com/in/jane-doe"


class FakeTavily:
    def __init__(self, *results: dict[str, str]) -> None:
        self.results = list(results)
        self.error: Exception | None = None
        self.queries: list[str] = []

    async def search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        self.queries.append(query)
        if self.error:
            raise self.error
        return {"results": self.results}


def hit(title: str, url: str = JANE_URL, content: str = "") -> dict[str, str]:
    return {"title": title, "url": url, "content": content}


async def test_matching_profile_is_returned() -> None:
    search = FounderSearch(FakeTavily(hit("Jane Doe - CEO - Acme | LinkedIn")))
    assert await search.find_linkedin("Jane Doe", "Acme") == JANE_URL


async def test_namesake_at_another_company_is_rejected() -> None:
    search = FounderSearch(FakeTavily(hit("Jane Doe - Nurse - City Hospital | LinkedIn")))
    assert await search.find_linkedin("Jane Doe", "Acme") is None


async def test_non_profile_url_is_rejected() -> None:
    search = FounderSearch(FakeTavily(hit("Jane Doe - Acme", "https://www.linkedin.com/company/acme")))
    assert await search.find_linkedin("Jane Doe", "Acme") is None


async def test_founders_need_a_title_and_the_company() -> None:
    search = FounderSearch(FakeTavily(
        hit("Jane Doe - Co-Founder & CEO - Acme | LinkedIn"),
        hit("Sam Lee - Engineer - Acme | LinkedIn", "https://www.linkedin.com/in/sam"),
        hit("Bo Kim - Founder - Other | LinkedIn", "https://www.linkedin.com/in/bo", "likes Acme"),
    ))
    leaders = await search.find_founders("Acme")
    assert [(p.name, p.found_via, p.linkedin_via) for p in leaders] == [("Jane Doe", "search", "search")]
    assert leaders[0].role == "Co-Founder, CEO"


async def test_search_failure_returns_nothing() -> None:
    fake = FakeTavily()
    fake.error = TimeoutError()
    assert await FounderSearch(fake).find_founders("Acme") == []


async def test_at_most_five_searches_per_company() -> None:
    fake = FakeTavily()
    search = FounderSearch(fake)
    for i in range(8):
        await search.find_linkedin(f"P{i}", "Acme")
    assert len(fake.queries) == 5
    search.reset("Acme")
    await search.find_linkedin("Q", "Acme")
    assert len(fake.queries) == 6


def profile(slug: str, name: str, headline: str, current: str) -> dict[str, str]:
    """The shape Tavily really returns: the URL as title, details in the text."""
    url = f"https://www.linkedin.com/in/{slug}"
    return hit(url, url, f"# {name}\nHeadline: {headline}\nCurrent role: {current}\n"
                         "Seniority: C-Level\nExperience: 10 years")


async def test_founder_is_read_from_the_profile_header() -> None:
    fake = FakeTavily(
        profile("paul", "Paul C", "CEO @ acme.com", "CEO & Co-Founder"),
        profile("jo", "Jo Day", "Co-Founder @ Other", "Founder, CEO"),
        profile("ex", "Ex Person", "Former CTO, Acme", "Founder"),
    )
    leaders = await FounderSearch(fake).find_founders("Acme")
    assert [(p.name, p.role) for p in leaders] == [("Paul C", "CEO, Co-Founder")]


async def test_profile_header_counts_for_linkedin_lookup() -> None:
    fake = FakeTavily(profile("jane-doe", "Jane Doe", "Design at Acme", "Lead"))
    assert await FounderSearch(fake).find_linkedin("Jane Doe", "Acme") == JANE_URL


class OneAnswer:
    def __init__(self, results: list[dict[str, str]]) -> None:
        self.results = results

    async def search(self, query: str, **options: object) -> dict[str, object]:
        return {"results": self.results}


def company_page(slug: str, heading: str) -> dict[str, str]:
    url = f"https://www.linkedin.com/company/{slug}"
    content = (f"# {heading}\n## Leadership\n- Jordan D., Founder, CEO\n- Nikhil Gupta, Founder, CTO\n"
               "- Pat Lee, Head of Sales\n## Employees on LinkedIn\n- Sam Roe, Founder")
    return {"url": url, "title": url, "content": content}


async def test_founders_come_from_the_company_page_leadership_list() -> None:
    search = FounderSearch(OneAnswer([company_page("vapi-ai", "Vapi")]))
    found = await search.find_founders("Vapi")
    assert [(p.name, p.role, p.linkedin_url) for p in found] == [
        ("Jordan D.", "Founder, CEO", None), ("Nikhil Gupta", "Founder, CTO", None)]
    assert all(p.found_via == "search" and p.source_url.endswith("/vapi-ai") for p in found)


async def test_another_companys_leadership_list_is_ignored() -> None:
    other = [company_page("vapi-textiles", "Vapi Textiles"), company_page("acme", "Vapi")]
    assert await FounderSearch(OneAnswer(other)).find_founders("Vapi") == []
