"""Settings from .env, per-domain limits and model prices."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

MODEL = "openai/gpt-oss-120b"
# USD per million (input, output) tokens. Taken from a third-party page dated
# October 2026: confirm in the Groq console before quoting costs.
PRICES: dict[str, tuple[float, float]] = {MODEL: (0.15, 0.60)}


@dataclass
class Settings:
    groq_api_key: str = ""
    tavily_api_key: str = ""
    model: str = MODEL
    max_pages: int = 6
    first_pages: int = 3
    max_rounds: int = 3
    max_llm_requests: int = 8
    max_tokens: int = 30_000
    max_request_tokens: int = 7_000
    context_tokens: int = 4_500
    output_tokens: int = 1_500
    page_timeout: float = 20.0
    retries: int = 2
    max_searches: int = 5
    domain_timeout: float = 300.0
    metrics_dir: Path | None = None


def load_settings() -> Settings:
    load_dotenv(Path.cwd() / ".env")
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        metrics_dir=Path("metrics"),
    )
