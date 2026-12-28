"""HTML to short markdown, within a token budget. Raw HTML never reaches the LLM."""
import math
import re

from bs4 import BeautifulSoup, Comment
from markdownify import markdownify

CHARS_PER_TOKEN = 3.5
REMOVE = ["script", "style", "svg", "nav", "noscript", "template", "iframe", "head", "form",
          "button", "select"]


def html_to_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(REMOVE):
        tag.decompose()
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    text = markdownify(str(soup), heading_style="ATX", strip=["a", "img"])
    lines = (re.sub(r"[ \t\xa0]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _unseen_lines(pages: dict[str, str]) -> dict[str, str]:
    seen: set[str] = set()
    result: dict[str, str] = {}
    for url, text in pages.items():
        kept = [line for line in text.splitlines() if line not in seen]
        seen.update(kept)
        result[url] = "\n".join(kept)
    return result


def build_context(pages: dict[str, str], max_tokens: int = 4500) -> str:
    """Share the budget evenly; pages shorter than their share pass the rest on."""
    if not pages:
        return ""
    bodies = _unseen_lines(pages)
    headers = {url: f"SOURCE: {url}\n" for url in bodies}
    remaining = int(max_tokens * CHARS_PER_TOKEN) - sum(len(h) + 2 for h in headers.values())
    limits: dict[str, int] = {}
    for left, url in zip(range(len(bodies), 0, -1), sorted(bodies, key=lambda u: len(bodies[u]))):
        limits[url] = min(len(bodies[url]), max(remaining, 0) // left)
        remaining -= limits[url]
    return "\n\n".join(headers[url] + bodies[url][:limits[url]] for url in bodies)
