import asyncio
import threading
import time
from collections.abc import AsyncIterator, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from enricher.fetch import Fetcher, classify

FILLER = "<p>" + "real company text " * 30 + "</p>"
HITS: dict[str, int] = {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        HITS[self.path] = HITS.get(self.path, 0) + 1
        status, body = 200, f"<title>Home</title>{FILLER}"
        if self.path == "/robots.txt":
            body = "User-agent: *\nDisallow: /private\n"
        elif self.path == "/js":
            body += "<script>document.body.insertAdjacentHTML('beforeend','<b>added by ' + 'script</b>')</script>"
        elif self.path == "/slow":
            time.sleep(3)
        elif self.path == "/busy":
            status = 503
        elif self.path == "/forbidden":
            status = 403
        data = body.encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "text/plain" if self.path == "/robots.txt" else "text/html")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass


@pytest.fixture
def server() -> Iterator[SimpleNamespace]:
    HITS.clear()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    yield SimpleNamespace(
        js_page=f"{base}/js",
        slow_page=f"{base}/slow",
        busy_page=f"{base}/busy",
        forbidden_page=f"{base}/forbidden",
        private_page=f"{base}/private/x",
    )
    httpd.shutdown()


@pytest.fixture
async def fetcher() -> AsyncIterator[Fetcher]:
    async with Fetcher(timeout=1.5, retries=2, backoff=0.01) as instance:
        yield instance


@pytest.mark.parametrize("code,title,expected", [
    (200, "Postman", "ok"),
    (404, "Not found", "not_found"),
    (403, "Access denied", "blocked"),
    (200, "Just a moment...", "blocked"),
    (500, "Server error", "error"),
    (429, "Too many requests", "error"),
])
def test_classify(code: int, title: str, expected: str) -> None:
    assert classify(code, title, "x" * 500) == expected


def test_empty_shell_is_an_error() -> None:
    assert classify(200, "App", "Loading") == "error"


async def test_javascript_content_is_rendered(server: SimpleNamespace, fetcher: Fetcher) -> None:
    assert "added by script" in (await fetcher.fetch(server.js_page)).html


async def test_slow_page_returns_timeout(server: SimpleNamespace, fetcher: Fetcher) -> None:
    assert (await fetcher.fetch(server.slow_page)).status == "timeout"


async def test_5xx_is_retried_twice_and_403_is_not(server: SimpleNamespace, fetcher: Fetcher) -> None:
    assert (await fetcher.fetch(server.busy_page)).status == "error"
    assert (await fetcher.fetch(server.forbidden_page)).status == "blocked"
    assert HITS["/busy"] == 3 and HITS["/forbidden"] == 1


async def test_robots_disallowed_page_is_not_requested(server: SimpleNamespace, fetcher: Fetcher) -> None:
    result = await fetcher.fetch(server.private_page)
    assert result.status == "blocked" and "robots" in (result.error or "")
    assert "/private/x" not in HITS


async def test_fetch_never_raises(fetcher: Fetcher) -> None:
    assert (await fetcher.fetch("http://no-such-site.invalid/")).status == "error"
