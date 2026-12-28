import json
from types import SimpleNamespace
from typing import Any

import groq
import httpx
import pytest

from enricher.llm import LLMClient, LLMError, choose_action, cost_usd, extract
from enricher.models import Action, Link, LLMExtraction

EXTRACTION = {"overview": "One. Two.", "target_audience": "devs", "people": []}


def reply(content: dict[str, Any], headers: dict[str, str] | None = None) -> SimpleNamespace:
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(content)))],
        usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100),
    )
    return SimpleNamespace(headers=headers or {}, parse=lambda: completion)


def rate_limited(retry_after: int) -> groq.RateLimitError:
    response = httpx.Response(429, headers={"retry-after": str(retry_after)},
                              request=httpx.Request("POST", "https://api.groq.com"))
    return groq.RateLimitError("rate limited", response=response, body=None)


class FakeGroq:
    def __init__(self) -> None:
        self.replies: list[Any] = []
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(with_raw_response=self))

    async def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@pytest.fixture
def fake_groq() -> FakeGroq:
    return FakeGroq()


@pytest.fixture
def fake_sleep() -> FakeSleep:
    return FakeSleep()


@pytest.fixture
def client(fake_groq: FakeGroq, fake_sleep: FakeSleep) -> LLMClient:
    return LLMClient(client=fake_groq, sleep=fake_sleep)


def test_cost_uses_model_prices() -> None:
    assert cost_usd(10_000, 1_000, "openai/gpt-oss-120b") == pytest.approx(0.0021)


async def test_request_is_strict_and_rules_end_the_system_prompt(client: LLMClient, fake_groq: FakeGroq) -> None:
    fake_groq.replies = [reply(EXTRACTION)]
    result, usage = await extract(client, "a.co", "text", rules=["Keep titles exact."])
    sent = fake_groq.requests[0]
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["temperature"] == 0 and sent["reasoning_effort"] == "low"
    assert sent["messages"][0]["content"].rstrip().endswith("Keep titles exact.")
    assert result == LLMExtraction(**EXTRACTION) and usage.input_tokens == 1000


async def test_short_rate_limit_waits_then_succeeds(client, fake_groq, fake_sleep) -> None:
    fake_groq.replies = [rate_limited(retry_after=7), reply(EXTRACTION)]
    await extract(client, "a.co", "text")
    assert fake_sleep.calls == [7]


async def test_daily_limit_fails_fast(client, fake_groq, fake_sleep) -> None:
    fake_groq.replies = [rate_limited(retry_after=3600)]
    with pytest.raises(LLMError):
        await extract(client, "a.co", "text")
    assert fake_sleep.calls == []


async def test_waits_when_the_minute_budget_is_too_small(client, fake_groq, fake_sleep) -> None:
    low = {"x-ratelimit-remaining-tokens": "100", "x-ratelimit-reset-tokens": "1m2.5s"}
    fake_groq.replies = [reply(EXTRACTION, low), reply(EXTRACTION)]
    await extract(client, "a.co", "text")
    await extract(client, "a.co", "text")
    assert fake_sleep.calls == [62.5]


async def test_invalid_reply_raises_llm_error(client, fake_groq) -> None:
    fake_groq.replies = [reply({"nope": 1})]
    with pytest.raises(LLMError):
        await extract(client, "a.co", "text")


async def test_oversized_request_is_not_sent(client, fake_groq) -> None:
    with pytest.raises(LLMError):
        await extract(client, "a.co", "x" * 40_000)
    assert fake_groq.requests == []


async def test_chooser_returns_action(client, fake_groq) -> None:
    fake_groq.replies = [reply({"kind": "open_page", "link_index": 0, "reason": "team"})]
    action, _ = await choose_action(client, "a.co", ["leaders"],
                                    [Link(url="https://a.co/team", text="Team", score=10)], [])
    assert action == Action(kind="open_page", link_index=0, reason="team")
    assert "https://a.co/team" in fake_groq.requests[0]["messages"][1]["content"]
