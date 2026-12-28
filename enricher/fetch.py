"""Playwright page loading with retries, robots.txt and block detection.
Blocked pages are recorded, never bypassed."""
from types import TracebackType
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from playwright.async_api import Browser, BrowserContext, Playwright, async_playwright
from playwright.async_api import TimeoutError as PlaywrightTimeout
from tenacity import AsyncRetrying, retry_if_result, stop_after_attempt, wait_exponential

from enricher.models import FetchResult

BLOCK_TITLES = ("just a moment", "access denied", "attention required", "verify you are human",
                "are you a robot")
MIN_TEXT = 200
NEVER_FETCH = ("linkedin.com",)


def classify(http_status: int | None, title: str, text: str) -> str:
    lowered = title.lower()
    if http_status in (401, 403) or any(marker in lowered for marker in BLOCK_TITLES):
        return "blocked"
    if http_status in (404, 410):
        return "not_found"
    if http_status is None or http_status >= 400:
        return "error"
    if len(text.strip()) < MIN_TEXT:
        return "error"  # empty JavaScript shell or loading screen
    return "ok"


def _retryable(result: FetchResult) -> bool:
    if result.status == "timeout":
        return True
    code = result.http_status
    return result.status == "error" and code is not None and (code == 429 or code >= 500)


class Fetcher:
    def __init__(self, timeout: float = 20.0, retries: int = 2, backoff: float = 1.0) -> None:
        self.timeout_ms = timeout * 1000
        self.retries = retries
        self.backoff = backoff
        self._robots: dict[str, RobotFileParser] = {}
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None

    async def __aenter__(self) -> "Fetcher":
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch()
        self._context = await self._browser.new_context()
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                        traceback: TracebackType | None) -> None:
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()

    async def fetch(self, url: str) -> FetchResult:
        """Load one page. Never raises."""
        try:
            host = (urlsplit(url).hostname or "").lower()
            if any(host == d or host.endswith("." + d) for d in NEVER_FETCH):
                return FetchResult(url=url, final_url=url, status="blocked", error="never fetched")
            if not await self._allowed(url):
                return FetchResult(url=url, final_url=url, status="blocked",
                                   error="disallowed by robots.txt")
            retrying = AsyncRetrying(
                stop=stop_after_attempt(self.retries + 1),
                wait=wait_exponential(multiplier=self.backoff, max=10),
                retry=retry_if_result(_retryable),
                retry_error_callback=lambda state: state.outcome.result(),
            )
            return await retrying(self._load, url)
        except Exception as exc:
            return FetchResult(url=url, final_url=url, status="error", error=str(exc)[:300])

    async def _load(self, url: str) -> FetchResult:
        assert self._context is not None, "use Fetcher as an async context manager"
        page = await self._context.new_page()
        try:
            response = await page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)
            try:
                await page.wait_for_load_state("networkidle", timeout=5000)
            except PlaywrightTimeout:
                pass  # busy pages never settle; use what has rendered
            code = response.status if response else None
            text = await page.locator("body").inner_text(timeout=self.timeout_ms)
            status = classify(code, await page.title(), text)
            return FetchResult(url=url, final_url=page.url, status=status, http_status=code,
                               html=await page.content() if status == "ok" else "",
                               error=None if status == "ok" else f"HTTP {code}: {status}")
        except PlaywrightTimeout:
            return FetchResult(url=url, final_url=url, status="timeout", error="page timed out")
        except Exception as exc:
            return FetchResult(url=url, final_url=url, status="error",
                               error=str(exc).splitlines()[0][:300])
        finally:
            await page.close()

    async def _allowed(self, url: str) -> bool:
        assert self._context is not None, "use Fetcher as an async context manager"
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        parser = self._robots.get(origin)
        if parser is None:
            parser = RobotFileParser()
            lines: list[str] = []
            try:
                response = await self._context.request.get(f"{origin}/robots.txt",
                                                            timeout=self.timeout_ms)
                if response.ok:
                    lines = (await response.text()).splitlines()
            except Exception:
                pass  # unreachable robots.txt: the page load will report the real problem
            parser.parse(lines)
            self._robots[origin] = parser
        return parser.can_fetch("*", url)
