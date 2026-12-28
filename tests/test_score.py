from enricher.models import CompanyRecord, Leader
from enricher.score import calculate_confidence, derive_status


def make(**kw) -> CompanyRecord:
    return CompanyRecord(domain="a.co", status="partial", **kw)


def test_score_adds_fixed_weights() -> None:
    record = make(
        overview="One. Two.",
        target_audience="developers",
        emails=["info@a.co"],
        leaders=[Leader(name="Jane Doe", role="CEO", found_via="website", source_url="https://a.co/")],
        pages={f"https://a.co/{i}": "ok" for i in range(4)} | {"https://a.co/x": "error"},
    )
    assert calculate_confidence(record) == 0.87
    assert derive_status(record) == "ok"


def test_no_page_loaded_scores_zero() -> None:
    record = make(pages={"https://a.co/": "timeout"})
    assert calculate_confidence(record) == 0.0
    assert derive_status(record) == "failed"


def test_missing_audience_is_partial() -> None:
    record = make(overview="One. Two.", emails=["info@a.co"], pages={"https://a.co/": "ok"})
    assert derive_status(record) == "partial"
