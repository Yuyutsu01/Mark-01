import json
from pathlib import Path

from enricher import cli
from enricher.config import Settings
from enricher.models import CompanyRecord
from tests.fakes import FakeFetcher, FakeLLM, a_site, extraction, jane, make_deps


def test_domains_are_cleaned_and_deduplicated() -> None:
    raw = ["https://www.Postman.com/pricing", "postman.com", "not a domain"]
    assert cli.parse_domains(raw) == ["postman.com"]


async def test_one_crash_does_not_stop_the_run(tmp_path: Path, monkeypatch) -> None:
    async def fake_enrich(domain: str, deps: object, record: CompanyRecord) -> CompanyRecord:
        if domain == "boom.co":
            raise RuntimeError("kaboom")
        record.status = "ok"
        return record

    monkeypatch.setattr(cli, "enrich_domain", fake_enrich)
    deps = make_deps(FakeFetcher({}), FakeLLM())
    records = await cli.run(["a.co", "boom.co", "c.co"], tmp_path / "output.json", deps)
    assert [r.status for r in records] == ["ok", "failed", "ok"]
    assert len(json.loads((tmp_path / "output.json").read_text(encoding="utf-8"))) == 3
    assert "kaboom" in records[1].errors[0]


async def test_timeout_keeps_what_was_found(tmp_path: Path, monkeypatch) -> None:
    async def slow(domain: str, deps: object, record: CompanyRecord) -> CompanyRecord:
        record.emails.append("info@a.co")
        record.pages["https://a.co/"] = "ok"
        await asyncio.sleep(1)
        return record

    import asyncio
    monkeypatch.setattr(cli, "enrich_domain", slow)
    deps = make_deps(FakeFetcher({}), FakeLLM())
    deps.settings = Settings(domain_timeout=0.05)
    [record] = await cli.run(["a.co"], tmp_path / "o.json", deps)
    assert record.emails == ["info@a.co"] and record.status == "partial"


async def test_each_company_adds_one_metrics_row(tmp_path: Path) -> None:
    deps = make_deps(FakeFetcher(a_site()), FakeLLM({"a.co": extraction(jane("https://a.co/"))}))
    deps.settings = Settings(metrics_dir=tmp_path)
    await cli.run(["a.co"], tmp_path / "o.json", deps)
    [row] = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert row["domain"] == "a.co" and row["model"] and "commit" in row
    assert row["agent_version"] == "v001" and row["page_success_rate"] == 1.0


def test_missing_key_stops_with_a_message(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert cli.main(["a.co"]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err


async def test_progress_is_logged_step_by_step(tmp_path: Path, caplog) -> None:
    caplog.set_level("INFO", logger="enricher")
    deps = make_deps(FakeFetcher(a_site()), FakeLLM({"a.co": extraction(jane("https://a.co/"))}))
    await cli.run(["a.co"], tmp_path / "o.json", deps)
    text = caplog.text
    assert all(word in text for word in ["fetch https://a.co/ -> ok", "extract:", "verify:", "stop:"])
