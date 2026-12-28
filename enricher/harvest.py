"""Emails and personal LinkedIn links, found by code and never by the LLM.
Runs on the full HTML, because footers often hold the contact email."""
import re
from html import unescape
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup, Tag

from enricher.models import LinkedInLink

EMAIL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CFEMAIL = re.compile(r'(?:data-cfemail="|/cdn-cgi/l/email-protection#)([0-9a-fA-F]{4,})')
MAX_CONTEXT = 200


def host_matches(host: str, domains: set[str]) -> bool:
    host = host.lower()
    return any(host == d or host.endswith("." + d) for d in domains)


def _decode_cloudflare(encoded: str) -> str:
    try:
        key, *rest = bytes.fromhex(encoded)
        return bytes(b ^ key for b in rest).decode()
    except (ValueError, UnicodeDecodeError):
        return ""


def harvest_emails(html: str, domains: set[str]) -> list[str]:
    # Scripts hold escaped markup such as \u003e, which would glue onto an address.
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), html)
    text = unquote(unescape(text))
    candidates = EMAIL.findall(text) + [_decode_cloudflare(m) for m in CFEMAIL.findall(html)]
    found: list[str] = []
    for candidate in candidates:
        email = candidate.lower().rstrip(".")
        if "@" in email and host_matches(email.rsplit("@", 1)[1], domains) and email not in found:
            found.append(email)
    return found


def _profile_url(href: str) -> str | None:
    parts = urlsplit(href.strip())
    if not host_matches(parts.hostname or "", {"linkedin.com"}):
        return None
    match = re.match(r"/in/([^/]+)", parts.path)
    return f"https://www.linkedin.com/in/{match.group(1)}" if match else None


def _context(anchor: Tag) -> str:
    """The link's own labels, plus the largest surrounding block that holds only
    this one profile (usually a person's card)."""
    own = [anchor.get_text(" ", strip=True), str(anchor.get("aria-label", "")),
           str(anchor.get("title", ""))]
    own += [str(img.get("alt", "")) for img in anchor.find_all("img")]
    card = ""
    for parent in anchor.parents:
        profiles = {_profile_url(str(a.get("href", ""))) for a in parent.find_all("a")} - {None}
        text = parent.get_text(" ", strip=True)
        if len(profiles) > 1 or len(text) > MAX_CONTEXT:
            break
        card = text
    return " | ".join(part for part in [*own, card] if part)


def harvest_linkedin(html: str) -> list[LinkedInLink]:
    found: dict[str, LinkedInLink] = {}
    for anchor in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        url = _profile_url(str(anchor["href"]))
        if url and url not in found:
            found[url] = LinkedInLink(url=url, context=_context(anchor))
    return list(found.values())
