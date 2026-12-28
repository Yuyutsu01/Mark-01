"""Confidence score and status, both computed from what is in the record."""
from enricher.models import CompanyRecord


def calculate_confidence(record: CompanyRecord) -> float:
    loaded = sum(status == "ok" for status in record.pages.values())
    if not loaded:
        return 0.0
    score = 0.0
    score += 0.20 if record.overview else 0.0
    score += 0.20 if record.target_audience else 0.0
    score += 0.20 if record.emails else 0.0
    score += 0.15 if any(p.role for p in record.leaders) else 0.0
    score += 0.10 if any(p.linkedin_url for p in record.leaders) else 0.0
    score += 0.15 * loaded / len(record.pages)
    return round(min(score, 1.0), 2)


def derive_status(record: CompanyRecord) -> str:
    if "ok" not in record.pages.values():
        return "failed"
    if record.overview and record.target_audience and (record.emails or record.leaders):
        return "ok"
    return "partial"
