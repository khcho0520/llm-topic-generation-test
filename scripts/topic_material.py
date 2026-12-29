"""토픽 설명 재료: 토픽별 대표 문서에서 키프레이즈를 뽑고(앵커) 한 문장 설명을 만든다 (KATR 논문의 코드와 같은 함수)."""
from __future__ import annotations

import numpy as np


def _normalize(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def _build_anchors_mode(model, corpus, emb, emb_norm, assignments, cfg, mode="nearest", seed=0):
    """katr_model._build_anchors 와 동일하되 대표 문서 선택 방식(mode)을 바꾼다.
    nearest: 중심점 최근접 15건(원 방식) / uniform: 풀 소속 멤버 중 무작위 15건 / boundary: 중심점에서 가장 먼 15건."""
    from core.models.qualit import hallucination, labeling
    from core.models.qualit.candidates import select_candidate_indices
    from core.models.qualit.keyphrase import extract_keyphrases

    rng = np.random.default_rng(seed)
    texts = corpus.texts
    pool = select_candidate_indices(emb, cfg.anchor_pool_size)
    pool_set = set(pool)
    topic_ids = sorted(set(int(a) for a in assignments if a >= 0))
    anchor_doc_indices, docs_by_topic = [], {}
    for tid in topic_ids:
        member = np.where(assignments == tid)[0]
        member_in_pool = [i for i in member if i in pool_set]
        if not member_in_pool:
            member_in_pool = member.tolist()[: cfg.anchor_docs_per_topic]
        centroid = _normalize(emb[member].mean(axis=0, keepdims=True))
        sims = (emb_norm[member_in_pool] @ centroid.T).ravel()
        if mode == "nearest":
            ranked = [member_in_pool[i] for i in np.argsort(-sims)]
        elif mode == "boundary":
            ranked = [member_in_pool[i] for i in np.argsort(sims)]
        elif mode == "uniform":
            ranked = list(rng.permutation(member_in_pool))
        else:
            raise ValueError(mode)
        chosen = [int(i) for i in ranked[: cfg.anchor_docs_per_topic]]
        docs_by_topic[tid] = chosen
        anchor_doc_indices.extend(chosen)
    anchor_doc_indices = sorted(set(anchor_doc_indices))
    kps_all = extract_keyphrases(texts, model.llm, cfg.keyphrase_model, max_per_doc=cfg.keyphrases_per_doc,
                                 candidate_indices=anchor_doc_indices)
    unique = sorted({kp for kps in kps_all for kp in kps})
    kp_matrix = model.embedder.embed_texts(unique) if unique else np.zeros((0, emb.shape[1]), dtype=np.float32)
    lookup = {kp: kp_matrix[i] for i, kp in enumerate(unique)}
    stats = {}
    if cfg.hallucination_filter != "none":
        kps_all, stats = hallucination.filter_keyphrases(cfg.hallucination_filter, kps_all, emb, lookup,
                                                         threshold=cfg.hallucination_threshold)
    anchors, anchor_kps = {}, {}
    for tid in topic_ids:
        vecs, kps = [], []
        for di in docs_by_topic[tid]:
            for kp in kps_all[di]:
                v = lookup.get(kp)
                if v is not None:
                    vecs.append(v); kps.append(kp)
        a = np.mean(np.stack(vecs), axis=0) if vecs else emb[assignments == tid].mean(axis=0)
        anchors[tid] = a / max(float(np.linalg.norm(a)), 1e-9)
        anchor_kps[tid] = labeling.keyphrase_keywords(kps, top_k=15)
    return anchors, anchor_kps, len(anchor_doc_indices), {k: float(v) for k, v in stats.items()}


def _katr_finish(model, corpus, emb, emb_norm, assignments, anchor_kps, cfg, core_fraction=1.0):
    """4단계: c-TF-IDF 키워드(+코어 문서) 와 LLM 주제문."""
    from core.models.qualit import labeling
    topic_ids = sorted(set(int(a) for a in assignments if a >= 0))
    topic_token_docs = {}
    for tid in topic_ids:
        member = np.where(assignments == tid)[0]
        if core_fraction < 1.0 and len(member) > 3:
            centroid = _normalize(emb[member].mean(axis=0, keepdims=True))
            sims = (emb_norm[member] @ centroid.T).ravel()
            n_core = max(3, int(np.ceil(len(member) * core_fraction)))
            member = member[np.argsort(-sims)[:n_core]]
        topic_token_docs[tid] = [corpus.tokenized[i] for i in member]
    keywords = labeling.ctfidf_keywords(topic_token_docs)
    labels = model._build_labels(corpus, assignments, topic_ids, keywords, anchor_kps, cfg)
    return keywords, labels
