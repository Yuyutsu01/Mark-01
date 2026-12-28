"""Versioned rulebooks in prompts/. current.json names the version in use."""
import json
from pathlib import Path

from pydantic import BaseModel

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


class Rulebook(BaseModel):
    version: str
    parent: str | None = None
    rules: list[str] = []


def load_version(version: str, root: Path = PROMPTS) -> Rulebook:
    return Rulebook.model_validate_json((root / f"{version}.json").read_text(encoding="utf-8"))


def current_version(root: Path = PROMPTS) -> str:
    return json.loads((root / "current.json").read_text(encoding="utf-8"))["version"]


def save_version(book: Rulebook, root: Path = PROMPTS) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{book.version}.json").write_text(book.model_dump_json(indent=2) + "\n",
                                               encoding="utf-8")


def set_current(version: str, root: Path = PROMPTS) -> None:
    (root / "current.json").write_text(json.dumps({"version": version}) + "\n", encoding="utf-8")
