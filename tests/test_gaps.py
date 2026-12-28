import pytest

from enricher.gaps import find_gaps, should_stop
from enricher.models import CompanyRecord, Leader, RunStats, Usage


def test_gaps_list_only_missing_fields() -> None:
    record = CompanyRecord(
        domain="a.co", status="partial", overview="One. Two.", target_audience="devs",
        leaders=[Leader(name="J D", role=None, linkedin_url="https://www.linkedin.com/in/j",
                        found_via="website", source_url="https://a.co/")])
    assert find_gaps(record) == ["emails"]


@pytest.mark.parametrize("gaps,stats,idle,expected", [
    ([], RunStats(rounds=1), 0, "complete"),
    (["emails"], RunStats(rounds=3), 0, "round_limit"),
    (["emails"], RunStats(llm_requests=8), 0, "budget"),
    (["emails"], RunStats(rounds=2), 2, "no_progress"),
    (["emails"], RunStats(rounds=1), 1, None),
])
def test_stop_rules(gaps: list[str], stats: RunStats, idle: int, expected: str | None) -> None:
    assert should_stop(gaps, stats, Usage(), idle) == expected


def test_token_budget_stops() -> None:
    assert should_stop(["emails"], RunStats(), Usage(input_tokens=30_000), 0) == "budget"
