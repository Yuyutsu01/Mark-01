"""Check the LLM's people against the page text. Code is the judge."""
import re

from enricher.models import Leader, LinkedInLink, LLMPerson

MAX_PEOPLE = 15
ROLE_WINDOW = 200


# Models write typographic dashes and quotes that the page does not use.
PLAIN = str.maketrans({**dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
                       **dict.fromkeys("\u2018\u2019", "'"), **dict.fromkeys("\u201c\u201d", '"'),
                       **dict.fromkeys("\u00ad\u200b"), "\u00a0": " ", "\u202f": " "})


def normalize(text: str) -> str:
    # Emphasis marks vanish ("**Jane Doe**," -> "jane doe,"); structural marks become spaces.
    text = re.sub(r"[*_`]", "", text.translate(PLAIN).lower())
    text = re.sub(r"[#>|\[\]\\]", " ", text)
    return " ".join(text.split())


def _signs_testimonial(name: re.Pattern, pages: list[str], company: str) -> bool:
    """True if every mention of the name sits right under a quotation and nothing
    beside it names this company. Guards against a mislabelled customer."""
    mentions = [(text, m) for text in pages for m in name.finditer(text)]
    return bool(company and mentions) and all(
        re.search(r'["”]\s*[-,]?\s*$', text[: m.start()])
        and company.lower() not in text[m.end(): m.end() + 80]
        for text, m in mentions)


def _find_page(person: LLMPerson, pages: dict[str, str],
               company: str = "") -> tuple[str | None, str]:
    """Return (url, "") for a page backing this person, else (None, reason)."""
    if person.affiliation != "company":
        return None, f"affiliation is {person.affiliation}, not company staff"
    name = normalize(person.name)
    if not name:
        return None, "name is empty"
    pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")
    urls = sorted(pages, key=lambda url: url != person.source_url)  # claimed source first
    named = [url for url in urls if pattern.search(normalize(pages[url]))]
    if not named:
        return None, "name not found on the page"
    if _signs_testimonial(pattern, [normalize(pages[url]) for url in named], company):
        return None, "quoted in a testimonial, not company staff"
    evidence = normalize(person.evidence)
    for url in named:
        if evidence and evidence in normalize(pages[url]):
            return url, ""
    return None, "evidence phrase not found on the page"


def _checked_role(person: LLMPerson, page: str) -> str | None:
    """Keep a role only if it is written near the person's name."""
    if not person.role:
        return None
    text, name, role = normalize(page), normalize(person.name), normalize(person.role)
    for match in re.finditer(re.escape(name), text):
        if role in text[max(0, match.start() - ROLE_WINDOW): match.end() + ROLE_WINDOW]:
            return person.role.translate(PLAIN).strip()
    return None


def match_linkedin(name: str, links: list[LinkedInLink]) -> str | None:
    tokens = re.findall(r"[^\W\d_]+", name.lower())
    if len(tokens) < 2:
        return None
    by_slug = [l.url for l in links
               if all(t in l.url.rsplit("/", 1)[-1].lower() for t in (tokens[0], tokens[-1]))]
    by_context = [l.url for l in links if normalize(name) in normalize(l.context)]
    for matches in (by_slug, by_context):
        if len(matches) == 1:
            return matches[0]
    return None


def verify_people(people: list[LLMPerson], pages: dict[str, str],
                  links: list[LinkedInLink], company: str = "") -> list[Leader]:
    leaders: dict[str, Leader] = {}
    for person in people:
        url, _ = _find_page(person, pages, company)
        if url is None:
            continue
        key = normalize(person.name)
        role = _checked_role(person, pages[url])
        if key in leaders:
            if role and not leaders[key].role:
                leaders[key].role, leaders[key].source_url = role, url
            continue
        linkedin = match_linkedin(person.name, links)
        leaders[key] = Leader(name=person.name.strip(), role=role, linkedin_url=linkedin,
                              found_via="website", linkedin_via="website" if linkedin else None,
                              source_url=url)
    return list(leaders.values())[:MAX_PEOPLE]


def explain_rejections(people: list[LLMPerson], pages: dict[str, str],
                       company: str = "") -> list[str]:
    reasons = ((p.name, _find_page(p, pages, company)) for p in people)
    return [f"{name}: {reason}" for name, (url, reason) in reasons if url is None]


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text.strip()) if s]


def trim_to_two_sentences(text: str) -> str:
    return " ".join(split_sentences(text)[:2])
