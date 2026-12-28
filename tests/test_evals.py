import json
from pathlib import Path

import pytest

from enricher.config import Settings
from enricher.evals import EvalError, SavedPages, evaluate, slim
from enricher.rules import Rulebook, save_version
from tests.fakes import FakeLLM, extraction, jane, page


def gold(tmp_path: Path) -> Path:
    (tmp_path / "pages").mkdir()
    (tmp_path / "labels.json").write_text(json.dumps([
        {"domain": "a.co", "split": "practice", "emails": ["info@a.co"],
         "people": [{"name": "Jane Doe", "role": "CEO"}]}]))
    (tmp_path / "pages" / "a.co.json").write_text(json.dumps(
        {"https://a.co/": page("<p>Jane Doe, CEO</p> info@a.co")}))
    save_version(Rulebook(version="v001"), tmp_path / "prompts")
    return tmp_path


@pytest.mark.parametrize("mode", ["extract", "pipeline", "loop"])
async def test_each_mode_scores_saved_pages(tmp_path: Path, mode: str) -> None:
    root = gold(tmp_path)
    llm = FakeLLM({"a.co": extraction(jane("https://a.co/"))})
    scores = await evaluate("v001", "practice", mode, gold=root, prompts=root / "prompts",
                            llm=llm, settings=Settings())
    assert scores["f1"] == 1.0 and scores["email_recall"] == 1.0 and scores["role_accuracy"] == 1.0


async def test_no_labels_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(EvalError, match="labels.json"):
        await evaluate("v001", "practice", "extract", gold=tmp_path, llm=FakeLLM(),
                       settings=Settings())


async def test_saved_pages_answer_with_or_without_www() -> None:
    pages = SavedPages({"https://www.a.co/about": "<p>x</p>"})
    assert (await pages.fetch("https://a.co/about/")).status == "ok"


def test_saved_pages_drop_weight_but_keep_contacts_and_links() -> None:
    html = ('<style>a{}</style><svg><path/></svg><script>var big = 1;</script>'
            '<footer><a href="mailto:hi@a.co">mail</a><span data-cfemail="42"></span></footer>')
    small = slim(html)
    assert "big" not in small and "<svg" not in small and "a{}" not in small
    assert "mailto:hi@a.co" in small and "data-cfemail" in small
