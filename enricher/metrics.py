"""Metric formulas, JSONL logs and the HTML report."""
import json
import subprocess
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from pydantic import BaseModel

from enricher.models import CompanyRecord, Leader
from enricher.verify import normalize


class GoldPerson(BaseModel):
    name: str
    role: str | None = None
    linkedin_url: str | None = None


class Scores(BaseModel):
    precision: float
    recall: float
    f1: float


def scores(correct: int, predicted: int, expected: int) -> Scores:
    precision = correct / predicted if predicted else float(not expected)
    recall = correct / expected if expected else float(not predicted)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Scores(precision=precision, recall=recall, f1=f1)


def _sets(predicted: set[str], gold: set[str]) -> Scores:
    return scores(len(predicted & gold), len(predicted), len(gold))


def score_people(predicted: list[Leader], gold: list[GoldPerson]) -> Scores:
    return _sets({normalize(p.name) for p in predicted}, {normalize(g.name) for g in gold})


def score_emails(predicted: list[str], gold: list[str]) -> Scores:
    return _sets({e.lower() for e in predicted}, {e.lower() for e in gold})


def score_linkedin(predicted: list[Leader], gold: list[GoldPerson]) -> Scores:
    def pairs(people: list) -> set[str]:
        return {f"{normalize(p.name)} {p.linkedin_url.rstrip('/').lower()}"
                for p in people if p.linkedin_url}

    return _sets(pairs(predicted), pairs(gold))


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5, cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def stamp(row: dict, model: str) -> dict:
    """Every logged row says what produced it."""
    return {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "commit": git_commit(), "model": model, **row}


def run_row(record: CompanyRecord) -> dict:
    stats, pages = record.stats, list(record.pages.values())
    filled = [record.overview, record.target_audience, record.emails, record.leaders,
              any(p.linkedin_url for p in record.leaders)]
    return {
        "domain": record.domain, "agent_version": stats.agent_version, "status": record.status,
        "confidence": record.confidence,
        "verified_share": (stats.people_verified / stats.people_proposed
                           if stats.people_proposed else None),
        "fields_filled": sum(bool(value) for value in filled),
        "facts_added_by_loop": stats.facts_added_by_loop,
        "page_success_rate": pages.count("ok") / len(pages) if pages else 0.0,
        "rounds": stats.rounds, "stop_reason": stats.stop_reason,
        "llm_requests": stats.llm_requests,
        "tokens": record.usage.input_tokens + record.usage.output_tokens,
        "cost_usd": record.usage.cost_usd, "seconds": stats.seconds,
    }


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _by_version(rows: list[dict], key: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        if row.get(key) is not None:
            grouped.setdefault(row.get("agent_version", "?"), []).append(row[key])
    return {version: sum(v) / len(v) for version, v in sorted(grouped.items())}


def _chart(title: str, values: dict[str, float]) -> str:
    top = max(values.values(), default=0) or 1
    bars = "".join(
        f'<div class="row"><span>{escape(version)}</span>'
        f'<i style="width:{value / top * 300:.0f}px"></i><b>{value:.4g}</b></div>'
        for version, value in values.items())
    return f"<h2>{title}</h2>{bars or '<p>No data yet.</p>'}"


def build_report(runs: Path, evals: Path, out: Path) -> None:
    run_rows, eval_rows = read_jsonl(runs), read_jsonl(evals)
    practice = [r for r in eval_rows if r.get("split", "practice") == "practice"]
    charts = (_chart("F1 (practice)", _by_version(practice, "f1"))
              + _chart("Precision (practice)", _by_version(practice, "precision"))
              + _chart("Cost per company, USD", _by_version(run_rows, "cost_usd"))
              + _chart("Loop gain, facts per company", _by_version(run_rows, "facts_added_by_loop")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "<!DOCTYPE html><meta charset='utf-8'><title>Enricher metrics</title>"
        "<style>body{font:14px sans-serif;margin:2rem}.row{display:flex;gap:8px;margin:4px 0}"
        ".row span{width:4rem}.row i{background:#3b72d9;height:16px}</style>"
        f"<h1>Metrics by agent version</h1>{charts}", encoding="utf-8")
