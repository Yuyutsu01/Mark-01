from pathlib import Path
from typing import Any

from enricher.improve import check_rule, improve, is_better
from enricher.models import Reflection, RuleChange, Usage
from enricher.rules import Rulebook, current_version, load_version, save_version, set_current


def test_rule_naming_a_labelled_company_is_rejected() -> None:
    assert not check_rule("Acme's CEO is Jane Doe", {"Acme", "Jane Doe"})
    assert check_rule("Keep job titles exactly as written.", {"Acme"})


def test_small_gain_is_not_enough() -> None:
    assert not is_better({"f1": 0.80, "precision": 0.9}, {"f1": 0.83, "precision": 0.9}, "practice")
    assert is_better({"f1": 0.80, "precision": 0.9}, {"f1": 0.85, "precision": 0.9}, "practice")


def test_hidden_precision_drop_blocks_promotion() -> None:
    assert not is_better({"f1": 0.80, "precision": 0.95}, {"f1": 0.86, "precision": 0.90}, "hidden")


class Proposer:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def complete(self, schema: type, system: str, user: str, max_output_tokens: int) -> Any:
        self.prompts.append(user)
        if schema is Reflection:
            return Reflection(cause="testimonials read as staff"), Usage()
        return RuleChange(action="add", index=None,
                          rule=f"Rule number {len(self.prompts)}."), Usage()


def setup(tmp_path: Path) -> Path:
    save_version(Rulebook(version="v001"), tmp_path)
    set_current("v001", tmp_path)
    return tmp_path


def scorer(gain_per_version: float):
    async def evaluate(version: str, split: str) -> tuple[dict[str, float], list[str]]:
        f1 = 0.5 + gain_per_version * (int(version[1:]) - 1)
        return {"f1": f1, "precision": 0.9}, [f"{split}-failure"]
    return evaluate


async def test_rejected_version_leaves_current_unchanged(tmp_path: Path) -> None:
    root = setup(tmp_path)
    result = await improve(rounds=1, llm=Proposer(), evaluate=scorer(0.0), root=root, banned=set())
    assert result == "v001" and current_version(root) == "v001"
    assert load_version("v002", root).parent == "v001"  # kept, not promoted


async def test_winner_becomes_parent_of_the_next_version(tmp_path: Path) -> None:
    root = setup(tmp_path)
    await improve(rounds=2, llm=Proposer(), evaluate=scorer(0.1), root=root, banned=set())
    assert load_version("v003", root).parent == "v002"
    assert current_version(root) == "v003"


async def test_hidden_results_never_enter_a_prompt(tmp_path: Path) -> None:
    llm = Proposer()
    await improve(rounds=2, llm=llm, evaluate=scorer(0.1), root=setup(tmp_path), banned=set())
    assert llm.prompts and not any("hidden-failure" in p for p in llm.prompts)


async def test_stops_after_two_rejections(tmp_path: Path) -> None:
    llm = Proposer()
    await improve(rounds=5, llm=llm, evaluate=scorer(0.0), root=setup(tmp_path), banned=set())
    assert len(llm.prompts) == 4  # two rounds of reflect + propose
