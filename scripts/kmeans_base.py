"""K-means 기준 배정: UMAP 5차원 + K-means(K=20). 시드별 배정·중심 여유(margin)와 토픽 설명을 저장한다.
결과: runs/kmeans/candidates_s<seed>.json, runs/kmeans/material_s<seed>.json
실행: python scripts/kmeans_base.py <hash>
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from config import RUNS_DIR  # noqa: E402

K = 20
SEEDS = [42, 43, 44, 45, 46]


def _normalize(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def _umap_space(emb, seed, cfg):
    from umap import UMAP
    n = len(emb)
    reducer = UMAP(n_neighbors=min(cfg.umap_n_neighbors, max(2, n - 1)),
                   n_components=min(cfg.umap_n_components, max(2, n - 2)),
                   min_dist=0.0, metric="cosine", random_state=seed)
    return np.asarray(reducer.fit_transform(emb), dtype=np.float32)


def _kmeans(space, seed, k=K):
    from sklearn.cluster import KMeans
    kk = max(2, min(int(k), len(space) - 1))
    km = KMeans(n_clusters=kk, random_state=seed, n_init=10).fit(space)
    return km.labels_.astype(int), km.cluster_centers_.astype(np.float32)


def margins_and_candidates(space, centers, n_cand=3):
    """배정 공간에서 각 문서의 중심 거리 순위. 반환: margin(n,), cand(n, n_cand) — cand[:,0]은 현재 토픽."""
    d = np.sqrt(((space[:, None, :] - centers[None, :, :]) ** 2).sum(-1))  # (n, K)
    order = np.argsort(d, axis=1)
    d1 = d[np.arange(len(d)), order[:, 0]]
    d2 = d[np.arange(len(d)), order[:, 1]]
    margin = (d2 - d1) / np.maximum(d2, 1e-9)
    return margin, order[:, :n_cand]


def topic_material(corpus, emb, emb_norm, assignments, seed):
    """앵커 키프레이즈 + 코어 c-TF-IDF 키워드 + LLM 한 문장 설명 + 대표 헤드라인 2건."""
    from core.models import katr_model as km
    from core.models.qualit import labeling
    from topic_material import _build_anchors_mode, _katr_finish

    cfg = km.KATRConfig(n_topics=K, keyword_core_fraction=0.5)
    model = km.KATRModel(cfg)
    anchors, anchor_kps, n_llm, stats = _build_anchors_mode(model, corpus, emb, emb_norm, assignments, cfg, "nearest", seed)
    keywords, labels = _katr_finish(model, corpus, emb, emb_norm, assignments, anchor_kps, cfg, core_fraction=0.5)
    examples = {}
    for tid in sorted(set(int(a) for a in assignments)):
        member = np.where(assignments == tid)[0]
        c = _normalize(emb[member].mean(axis=0, keepdims=True))
        sims = (emb_norm[member] @ c.T).ravel()
        examples[tid] = [corpus.texts[int(member[i])] for i in np.argsort(-sims)[:2]]
    return {"anchors": anchors, "anchor_kps": anchor_kps, "keywords": keywords, "labels": labels,
            "examples": examples, "n_llm_docs": int(n_llm), "filter_stats": stats}


def main():
    from core.data.corpus_store import load_corpus
    from core.data.prepare import get_corpus_embeddings
    from core.models import katr_model as km
    corpus = load_corpus(sys.argv[1]); emb = np.asarray(get_corpus_embeddings(corpus), dtype=np.float32)
    out = RUNS_DIR / "kmeans"; out.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        space = _umap_space(emb, seed, km.KATRConfig(n_topics=K)); base, centers = _kmeans(space, seed); margin, _ = margins_and_candidates(space, centers)
        (out / f"candidates_s{seed}.json").write_text(json.dumps({"seed": seed, "assignments": [int(a) for a in base], "margin": [float(m) for m in margin]}))
        mat = topic_material(corpus, emb, _normalize(emb), base, seed)
        (out / f"material_s{seed}.json").write_text(json.dumps({"seed": seed, "labels": {str(t): v for t, v in mat["labels"].items()}}, ensure_ascii=False, indent=1))
        print(f"seed {seed}: written", flush=True)


if __name__ == "__main__":
    main()
