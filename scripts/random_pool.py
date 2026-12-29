"""생성 표본을 층화 풀(층 중심 최근접 1,000건) 대신 시드별 단순무작위 1,000건으로 바꿔 재실행.
topicgpt_test.py의 절차·프롬프트·정제·배정은 그대로 두고, 생성 풀과 결과 폴더만 바꾼다.
  생성 풀: np.random.default_rng(seed).choice(60363, 1000, replace=False) — 표본과 제시 순서가 모두 시드마다 다름
  결과: runs/topicgpt_randpool/{seed}/ (9B), runs/topicgpt_randpool/model_qwen4_35b_a3b/{seed}/ (35B)
  --assign-subset 2000 + --subset-mode random: 기존 무작위 5,000건(RANDOM_SUBSET_SEED) 안에서 2,000건을 다시 고른 부분집합
    (기존 층화 풀 결과의 rand5000 배정과 같은 문서에서 비교하기 위함)
사용: python scripts/random_pool.py <topicgpt_test.py 인자들>
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import topicgpt_test as T  # noqa: E402


def _pool_random(emb, seed):
    return [int(i) for i in np.random.default_rng(seed).choice(len(emb), T.POOL_SIZE, replace=False)]


_orig_subset = T._subset


def _subset_nested(emb, n, seed):
    if T.SUBSET_MODE == "random" and n < 5000:
        base = sorted(int(i) for i in np.random.default_rng(T.RANDOM_SUBSET_SEED).choice(len(emb), 5000, replace=False))
        return sorted(int(i) for i in np.random.default_rng(T.RANDOM_SUBSET_SEED + 1).choice(base, n, replace=False))
    return _orig_subset(emb, n, seed)


T._pool = _pool_random
T._subset = _subset_nested
T.OUT = T.RUNS_DIR / "topicgpt_randpool"; T.OUT.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    T.main()
