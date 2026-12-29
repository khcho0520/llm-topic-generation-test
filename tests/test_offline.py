"""Offline checks (no Ollama, no corpus): prompts, answer parsing, and the released results."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import topicgpt_test as tg  # noqa: E402

TOPICS = [{"id": 1, "name": "가", "desc": "설명 가"}, {"id": 2, "name": "나", "desc": "설명 나"}]


def test_generation_parsing():
    assert tg.parse_gen("[2] 나", TOPICS) == (2, None) and tg.parse_gen("[9] 다", TOPICS) == (None, None)
    assert tg.parse_gen("[새] 다: 설명 다", TOPICS) == (None, ("다", "설명 다"))


def test_assignment_prompt_and_parsing():
    p = tg.assign_prompt(TOPICS, "제목"); assert "[2] 나: 설명 나" in p and "헤드라인: 제목" in p
    assert tg.parse_assign("[2]", {1, 2}) == (2, "ok") and tg.parse_assign("0", {1, 2}) == (0, "none") and tg.parse_assign("7", {1, 2})[1] == "invalid"


def test_released_results_match_the_tables():
    D = json.loads((ROOT / "results/per_seed.json").read_text())
    mean = lambda rows, k: round(float(np.mean([r[k] for r in rows])), 3)
    assert [mean(D["whole_corpus"][c].values(), "purity") for c in ("K-means", "K-means, described", "9B, 20 topics", "35B, 20 topics")] == [0.727, 0.599, 0.550, 0.523]
    s = D["samples"]["Typical, 9B, 20 topics"].values()
    assert [mean([r[m] for r in s], "purity") for m in ("llm", "kmeans_same_documents", "kmeans_most_certain")] == [0.806, 0.825, 0.801]
