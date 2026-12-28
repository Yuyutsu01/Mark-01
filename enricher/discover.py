"""Find and rank the subpages worth reading."""
import re
from urllib.parse import urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup

from enricher.harvest import host_matches
from enricher.models import Link

SCORES: list[tuple[int, set[str]]] = [
    (10, {"team", "leadership", "people", "founders"}),
    (9, {"about", "company"}),
    (7, {"contact"}),
    (6, {"pricing"}),
    (2, {"careers", "customers"}),
]
NEXT_PAGE_SCORE = 8
FOLDER_ONLY_SCORE = 3  # e.g. /company/press: the folder matches, the page does not
ARTICLE_SCORE = 1
ARTICLE_HOSTS = ("docs.", "blog.", "help.")
ARTICLE_FOLDERS = ("/docs/", "/blog/", "/customers/", "/library/",
                   "/customer-stories/")
SKIP_WORDS = {"login", "signin", "signup", "register"}
SKIP_PHRASES = ("log-in", "log in", "sign-in", "sign in", "sign-up", "sign up")
GUESSES: dict[str, set[str]] = {
    "about": {"about"},
    "team": {"team", "leadership", "people", "founders"},
    "company": {"company"},
    "contact": {"contact"},
    "pricing": {"pricing"},
}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def normalize_url(url: str) -> str:
    parts = urlsplit(url)
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme, parts.netloc.lower(), path, parts.query, ""))


def _match(words: set[str]) -> int:
    return max((value for value, keys in SCORES if words & keys), default=0)


def _score(host: str, path: str, text: str) -> int:
    """The page's own name and link text decide; parent folders count for little."""
    last = path.rstrip("/").rsplit("/", 1)[-1]
    score = _match(_words(f"{last} {text}"))
    if not score and _match(_words(path)):
        score = FOLDER_ONLY_SCORE
    article = host.startswith(ARTICLE_HOSTS) or path.startswith(ARTICLE_FOLDERS)
    # A bare nav label ("Contact") still counts, even when it points into the docs.
    if score and article and not (len(_words(text)) == 1 and _match(_words(text))):
        return ARTICLE_SCORE
    return score


def rank_links(html: str, base_url: str, domains: set[str], limit: int = 15) -> list[Link]:
    found: dict[str, Link] = {}
    for anchor in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        url = normalize_url(urljoin(base_url, str(anchor["href"]).strip()))
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not host_matches(parts.hostname or "", domains):
            continue
        if url == normalize_url(base_url) or parts.path.lower().endswith(".pdf"):
            continue
        text = anchor.get_text(" ", strip=True) or str(anchor.get("aria-label", ""))
        haystack = f"{parts.path} {text}".lower()
        words = _words(haystack)
        if words & SKIP_WORDS or any(phrase in haystack for phrase in SKIP_PHRASES):
            continue
        score = _score(parts.hostname or "", parts.path.lower(), text)
        if "next" in (anchor.get("rel") or []):
            score = max(score, NEXT_PAGE_SCORE)
        if score and (url not in found or score > found[url].score):
            found[url] = Link(url=url, text=text[:80], score=score)
    # Shorter paths first among equals: /about beats /blog/about-our-team.
    ranked = sorted(found.values(), key=lambda l: (-l.score, urlsplit(l.url).path.count("/"), len(l.url)))
    return ranked[:limit]


def guess_urls(domain: str, found: list[Link]) -> list[str]:
    """Common paths, only for page types no link was found for."""
    words: set[str] = set()
    for link in found:
        words |= _words(f"{urlsplit(link.url).path} {link.text}")
    return [f"https://{domain}/{path}" for path, keys in GUESSES.items() if not words & keys]
