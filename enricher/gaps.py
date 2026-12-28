"""Which required fields are missing, and when to stop looking."""
from enricher.config import Settings
from enricher.models import CompanyRecord, RunStats, Usage


def find_gaps(record: CompanyRecord) -> list[str]:
    present = {
        "overview": record.overview,
        "target_audience": record.target_audience,
        "emails": record.emails,
        "leaders": record.leaders,
        "leader_linkedin": any(p.linkedin_url for p in record.leaders),
    }
    return [name for name, value in present.items() if not value]


def should_stop(gaps: list[str], stats: RunStats, usage: Usage, idle_rounds: int,
                settings: Settings = Settings()) -> str | None:
    if not gaps:
        return "complete"
    if (stats.llm_requests >= settings.max_llm_requests
            or usage.input_tokens + usage.output_tokens >= settings.max_tokens):
        return "budget"
    if stats.rounds >= settings.max_rounds:
        return "round_limit"
    if idle_rounds >= 2:
        return "no_progress"
    return None
