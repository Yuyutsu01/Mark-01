from pathlib import Path

import pytest

from enricher.metrics import (GoldPerson, append_jsonl, build_report, score_emails, score_linkedin,
                              score_people)
from enricher.models import Leader


def leader(name: str, linkedin: str | None = None) -> Leader:
    return Leader(name=name, role="CEO", linkedin_url=linkedin, found_via="website",
                  source_url="https://a.co/")


def test_people_scores() -> None:
    predicted = [leader("Jane Doe"), leader("Sam  lee"), leader("Wrong One")]
    gold = [GoldPerson(name=n, role="CEO") for n in ["Jane Doe", "Sam Lee", "Ann Poe", "Bo Kim"]]
    s = score_people(predicted, gold)
    assert s.precision == pytest.approx(0.667, abs=0.001)
    assert s.recall == 0.5
    assert s.f1 == pytest.approx(0.571, abs=0.001)


def test_no_leaders_expected_and_none_found_is_perfect() -> None:
    assert score_people([], []).f1 == 1.0


def test_email_and_linkedin_scores() -> None:
    assert score_emails(["A@a.co"], ["a@a.co"]).f1 == 1.0
    gold = [GoldPerson(name="Jane Doe", linkedin_url="https://www.linkedin.com/in/jane/")]
    assert score_linkedin([leader("Jane Doe", "https://www.linkedin.com/in/jane")], gold).precision == 1.0


def test_log_keeps_earlier_rows(tmp_path: Path) -> None:
    append_jsonl(tmp_path / "runs.jsonl", {"a": 1})
    append_jsonl(tmp_path / "runs.jsonl", {"a": 2})
    assert len((tmp_path / "runs.jsonl").read_text().splitlines()) == 2


def test_report_charts_each_version(tmp_path: Path) -> None:
    append_jsonl(tmp_path / "evals.jsonl", {"agent_version": "v001", "f1": 0.5, "precision": 0.9})
    append_jsonl(tmp_path / "runs.jsonl",
                 {"agent_version": "v001", "cost_usd": 0.002, "facts_added_by_loop": 2})
    build_report(tmp_path / "runs.jsonl", tmp_path / "evals.jsonl", tmp_path / "report.html")
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert all(word in html for word in ["F1", "Precision", "Cost", "Loop gain", "v001"])
