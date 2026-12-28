"""All Pydantic models. LLMPerson, LLMExtraction, Action, Reflection and
RuleChange are filled in by the LLM; everything else is built by code."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FetchResult(BaseModel):
    url: str
    final_url: str
    status: Literal["ok", "not_found", "blocked", "timeout", "error"]
    http_status: int | None = None
    html: str = ""
    error: str | None = None


class StrictModel(BaseModel):
    """Groq strict mode: no extra keys and no defaults."""

    model_config = ConfigDict(extra="forbid")


class LLMPerson(StrictModel):
    name: str
    role: str | None
    affiliation: Literal["company", "investor", "customer", "other"]
    evidence: str
    source_url: str


class LLMExtraction(StrictModel):
    overview: str | None
    target_audience: str | None
    people: list[LLMPerson]


class Action(StrictModel):
    kind: Literal["open_page", "search_people", "retry_extract", "stop"]
    link_index: int | None
    reason: str


class Reflection(StrictModel):
    cause: str


class RuleChange(StrictModel):
    action: Literal["add", "edit", "remove"]
    index: int | None
    rule: str | None


class Link(BaseModel):
    url: str
    text: str
    score: int


class LinkedInLink(BaseModel):
    url: str
    context: str


class Leader(BaseModel):
    name: str
    role: str | None
    linkedin_url: str | None = None
    found_via: Literal["website", "search"]
    linkedin_via: Literal["website", "search"] | None = None
    source_url: str


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd


class RunStats(BaseModel):
    agent_version: str = "v001"
    rounds: int = 0
    llm_requests: int = 0
    people_proposed: int = 0
    people_verified: int = 0
    facts_added_by_loop: int = 0  # verified after round 0
    seconds: float = 0.0
    stop_reason: str = ""


class CompanyRecord(BaseModel):
    domain: str
    status: Literal["ok", "partial", "failed"]
    overview: str | None = None
    target_audience: str | None = None
    emails: list[str] = []
    leaders: list[Leader] = []
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    pages: dict[str, str] = {}  # url -> fetch status
    usage: Usage = Usage()
    stats: RunStats = RunStats()
    errors: list[str] = []
