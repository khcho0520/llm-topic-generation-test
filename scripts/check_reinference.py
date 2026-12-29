"""재추론 점검: 시드 42, 20개 토픽 목록의 배정 프롬프트 앞 N건을 캐시 없이 다시 보내 저장된 답과 비교한다.
실행: python scripts/check_reinference.py <hash> [N=120]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import topicgpt_test as tg  # noqa: E402
from core.data.corpus_store import load_corpus  # noqa: E402

N = int(sys.argv[2]) if len(sys.argv) > 2 else 120
R = ROOT / "runs/topicgpt/42"
corpus = load_corpus(sys.argv[1]); rec = json.loads((R / "assign_k20_llm_sub5000.json").read_text()); topics = json.loads((R / "topics_k20.json").read_text())["topics"]
llm = tg._llm(); valid = {t["id"] for t in topics}; same = []
for i in rec["eval_idx"][:N]:
    out = llm.chat_text(tg.ASSIGN_MODEL, [{"role": "user", "content": tg.assign_prompt(topics, corpus.texts[i])}], temperature=0.0, max_tokens=8, use_cache=False)
    v, _ = tg.parse_assign(out, valid); same.append((v if v > 0 else -1) == rec["assignments"][i])
print({"n_prompts": len(same), "same_answer_share": float(np.mean(same))})
