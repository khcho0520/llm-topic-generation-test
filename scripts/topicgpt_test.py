"""LLM이 토픽을 직접 생성하고 배정하는 방식(TopicGPT류)의 통제 검증.

TopicGPT(Pham et al., NAACL 2024)의 세 단계를 로컬 LLM으로 재현하고, 앞선 두 연구와 같은 코퍼스·시드·지표로 비교한다.
  1. 생성(generation): 문서 표본을 순서대로 보여주며 토픽 목록을 만든다 (기존 토픽 선택 또는 새 토픽 제안).
     표본 = KATR·QualIT과 같은 1,000건 층화 풀 (LLM 예산 동일), 제시 순서는 시드로 섞는다.
  2. 정제(refinement): 토픽 설명 임베딩(BGE-M3)으로 유사 토픽을 병합하고 저빈도 토픽을 제거한다.
       free  : 코사인 ≥ merge_threshold 인 쌍을 병합, 생성 표본에서 min_count 미만인 토픽 제거 (K는 LLM이 정함)
       k20   : 병합 클러스터링(평균 연결)으로 20개로 맞춤 (KATR 표와 직접 비교용)
  3. 배정(assignment): 문서마다 토픽 목록 전체를 주고 LLM이 번호 하나를 고른다(0 = 없음).
       llm   : LLM 배정 (전수 또는 --assign-subset N 층화 부분집합)
       embed : 문서 임베딩과 토픽 설명 임베딩의 코사인 최근접 (배정 단계의 LLM 기여를 분리하는 대조군, 전수)
  평가: evaluate()(NMI·ARI·purity·coverage·NPMI 등) + 40세부분류 purity + '없음' 비율 + 무효 응답 비율
        + 시드 간 안정성(배정 ARI, 토픽 집합 유사도) + 문서당 시간.

--gen-variant seeded: 시드 토픽 2개(교통·운송, 문화·예술)와 분야 수준 지시를 넣은 생성 (원 TopicGPT 설계); 결과는 runs/topicgpt_seeded/
결과: runs/topicgpt/{seed}/topics_{variant}.json, assign_{variant}_{mode}[_subN].json ; results/topicgpt_summary.md

실행 순서와 명령은 scripts/run_all.sh 참고 (Ollama 실행 중이어야 한다).
"""
from __future__ import annotations

import argparse
import os
import itertools
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DEFAULT_LLM_MODEL, RUNS_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("topicgpt")

OUT = RUNS_DIR / "topicgpt"
OUT.mkdir(parents=True, exist_ok=True)
GEN_MODEL = DEFAULT_LLM_MODEL
ASSIGN_MODEL = DEFAULT_LLM_MODEL
PROMPT_TAG = "topicgpt_v1"
POOL_SIZE = 1000
K_TARGET = 20
MERGE_THRESHOLD = 0.90     # free 변형: 설명 임베딩 코사인이 이 값 이상이면 같은 토픽으로 병합
MIN_COUNT = 5              # free 변형: 생성 표본에서 이 수 미만으로 선택된 토픽은 제거
VARIANTS = ["free", "k20"]
SUBSET_MODE = "strata"     # strata: 층 중심 최근접(전형 문서) | random: 단순무작위(모든 시드·변형 동일 문서)
RANDOM_SUBSET_SEED = 20261207
TOPIC_ORDER_SEED = 0       # >0: LLM 배정 프롬프트의 토픽 목록 순서를 이 시드로 섞는다 (순서 효과 실험)
WORKERS = 1                # LLM 배정 동시 요청 수 (--workers, 환경변수 TOPICGPT_WORKERS, 또는 runs/topicgpt_workers.txt)
GEN_VARIANT = "plain"      # plain: 시드 토픽 없음 | seeded: 일반성 수준을 잡아 주는 시드 토픽 2개 + 분야 수준 지시 (TopicGPT 원 설계)
SEED_TOPICS = [            # 코퍼스의 4대 분류(정치·경제·사회·국제)와 BigKinds 분류명이 아닌, 일반성 수준의 예시
    {"id": 1, "name": "교통·운송", "desc": "도로, 철도, 항공, 해운 등 이동과 물류에 관한 뉴스", "count": 0, "first_doc": -1, "seed": True},
    {"id": 2, "name": "문화·예술", "desc": "공연, 전시, 출판, 대중문화 등 문화 활동에 관한 뉴스", "count": 0, "first_doc": -1, "seed": True},
]


# ====================================================================== helpers
def _normalize(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def _ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    a = np.asarray(a); b = np.asarray(b); m = (a >= 0) & (b >= 0)
    return float(adjusted_rand_score(a[m], b[m])) if m.sum() > 1 else float("nan")


def _labels(corpus):
    from core.metrics.external import extract_major_category
    l1, l2 = [], []
    for d in corpus.docs:
        raw = str(d.meta.get("category") or "")
        first = raw.split("|")[0].strip()
        l1.append(extract_major_category(raw) or None)
        l2.append(first or None)
    return l1, l2


def _purity(assignments, labels, idx=None):
    from collections import Counter
    a = np.asarray(assignments); lab = np.asarray(labels, dtype=object)
    ok = np.array([l is not None for l in lab]) & (a >= 0)
    if idx is not None:
        ok &= np.isin(np.arange(len(a)), idx)
    if not ok.any():
        return float("nan")
    maj = {t: Counter(lab[ok & (a == t)]).most_common(1)[0][0] for t in set(int(x) for x in a[ok])}
    return float(np.mean([maj[int(t)] == l for t, l in zip(a[ok], lab[ok])]))


def _pool(emb, seed):
    """KATR·QualIT과 같은 1,000건 층화 풀(시드 무관), 제시 순서만 시드로 섞는다."""
    from core.models.qualit.candidates import select_candidate_indices
    pool = list(select_candidate_indices(emb, POOL_SIZE))
    rng = np.random.default_rng(seed)
    return [int(i) for i in rng.permutation(pool)]


def _subset(emb, n, seed):
    """LLM 배정용 부분집합 (시드 무관). strata: 층 중심 최근접(전형 문서), random: 단순무작위 고정 표본."""
    if SUBSET_MODE == "random":
        rng = np.random.default_rng(RANDOM_SUBSET_SEED)
        return sorted(int(i) for i in rng.choice(len(emb), n, replace=False))
    from core.models.qualit.candidates import select_candidate_indices
    return sorted(int(i) for i in select_candidate_indices(emb, n))


def _llm():
    from core.llm.ollama_client import get_default_client
    return get_default_client()


def _embedder():
    from core.llm.embeddings import get_default_embedder
    return get_default_embedder()


# ====================================================================== stage 1: generation
GEN_SYSTEM = ("당신은 뉴스 헤드라인을 주제별로 분류하는 분석가입니다. 지금까지 만든 주제 목록을 보고, "
              "새 헤드라인이 기존 주제 중 하나에 속하면 그 주제를 그대로 쓰고, 어디에도 속하지 않으면 새 주제를 하나 제안합니다.")


def gen_prompt(topics: List[dict], headline: str) -> str:
    lines = [GEN_SYSTEM, "", "지금까지의 주제 목록:"]
    if topics:
        for t in topics:
            lines.append(f"[{t['id']}] {t['name']}: {t['desc']}")
    else:
        lines.append("(아직 없음)")
    lines += ["", f"헤드라인: {headline}", "",
              "출력 형식 (한 줄만):",
              "  기존 주제이면  → [번호] 주제명",
              "  새 주제이면    → [새] 주제명: 한 문장 설명",
              "주제명은 10자 이내의 명사구, 설명은 40자 이내로 쓰세요. 다른 말은 쓰지 마세요."]
    if GEN_VARIANT == "seeded":
        lines.insert(-4, "주제는 목록의 처음 두 주제와 같은 수준의 일반적인 분야여야 합니다. 개별 사건, 인물, 기업, 지역 이름을 주제로 만들지 말고, "
                         "그 사건이 속하는 분야를 주제로 하세요. 헤드라인이 기존 분야에 속하면 새 주제를 만들지 마세요.")
    return "\n".join(lines)


GEN_RE = re.compile(r"\[\s*(\d+|새|new|NEW|신규)\s*\]\s*([^:：\n]+?)(?:\s*[:：]\s*(.+))?\s*$")


def parse_gen(text: str, topics: List[dict]) -> Tuple[Optional[int], Optional[Tuple[str, str]]]:
    """반환: (기존 토픽 id, None) 또는 (None, (name, desc)) 또는 (None, None)=무효."""
    for line in (text or "").strip().splitlines():
        m = GEN_RE.match(line.strip())
        if not m:
            continue
        tag, name, desc = m.group(1), m.group(2).strip(), (m.group(3) or "").strip()
        if tag.isdigit():
            tid = int(tag)
            if any(t["id"] == tid for t in topics):
                return tid, None
            return None, None
        return None, (name[:30], desc[:80] or name)
    return None, None


def run_generation(corpus, emb, seed, temperature=0.0):
    path = OUT / str(seed) / "generation.json"
    if path.exists():
        log.info("generation s%d exists — skip", seed); return json.loads(path.read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    llm = _llm(); order = _pool(emb, seed); texts = corpus.texts
    if GEN_VARIANT == "batch":
        return run_generation_batch(corpus, emb, seed, order, path, temperature)
    topics: List[dict] = [dict(t) for t in SEED_TOPICS] if GEN_VARIANT == "seeded" else []
    choices = []; invalid = 0; t0 = time.perf_counter()
    order = [int(i) for i in order]
    for j, i in enumerate(order):
        prompt = gen_prompt(topics, texts[i])
        try:
            out = llm.chat_text(GEN_MODEL, [{"role": "user", "content": prompt}], temperature=temperature,
                                max_tokens=60, use_cache=True, cache_tag=PROMPT_TAG + ":gen")
        except Exception as e:
            log.warning("gen call failed doc %d: %s", i, e); out = ""
        tid, new = parse_gen(out, topics)
        if tid is not None:
            choices.append((i, tid)); next(t for t in topics if t["id"] == tid)["count"] += 1
        elif new is not None:
            tid = len(topics) + 1
            topics.append({"id": tid, "name": new[0], "desc": new[1], "count": 1, "first_doc": i})
            choices.append((i, tid))
        else:
            invalid += 1; choices.append((i, -1))
        if j % 100 == 0 and j:
            log.info("  gen s%d: %d/%d docs, %d topics (%.1f min)", seed, j, len(order), len(topics), (time.perf_counter() - t0) / 60)
    rec = {"seed": seed, "model": GEN_MODEL, "gen_variant": GEN_VARIANT, "n_docs": len(order), "n_topics_raw": len(topics), "invalid": invalid,
           "minutes": (time.perf_counter() - t0) / 60, "topics": topics, "choices": choices, "order": order}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    log.info("generation s%d: %d topics from %d docs, %d invalid, %.1f min", seed, len(topics), len(order), invalid, rec["minutes"])
    return rec


BATCH_RE = re.compile(r"^\s*\[?\s*(\d+)\s*[\].)]?\s*([^:：\n]+?)\s*[:：]\s*(.+?)\s*$")


def run_generation_batch(corpus, emb, seed, order, path, temperature=0.0):
    """비순차 생성: 풀 1,000건 전체를 한 프롬프트에 넣고 토픽 목록을 한 번에 만든다 (순차 생성의 순서 의존성 검증용).
    풀 문서의 토픽 빈도(정제의 최소 빈도에 쓰임)는 각 문서를 가장 가까운 토픽 설명에 임베딩으로 배정해 센다."""
    llm = _llm(); texts = corpus.texts; t0 = time.perf_counter()
    order = [int(i) for i in order]
    lines = ["당신은 뉴스 헤드라인을 주제별로 분류하는 분석가입니다. 아래 헤드라인 전체를 읽고, 이 헤드라인들을 포괄하는 주제 목록을 만드세요.", "",
             "헤드라인:"]
    lines += [f"{k + 1}. {texts[i]}" for k, i in enumerate(order)]
    lines += ["", "출력 형식 (주제마다 한 줄):", "  [번호] 주제명: 한 문장 설명",
              "주제명은 10자 이내의 명사구, 설명은 40자 이내로 쓰세요. 주제 목록 외의 다른 말은 쓰지 마세요."]
    out = llm.chat_text(GEN_MODEL, [{"role": "user", "content": "\n".join(lines)}], temperature=temperature,
                        max_tokens=6000, num_ctx=65536, use_cache=True, cache_tag=PROMPT_TAG + ":genbatch")
    topics = []
    for ln in (out or "").splitlines():
        m = BATCH_RE.match(ln)
        if m:
            topics.append({"id": len(topics) + 1, "name": m.group(2).strip()[:30], "desc": m.group(3).strip()[:80], "count": 0, "first_doc": -1})
    choices = []
    if topics:
        V = topic_vectors(topics, _embedder()); E = _normalize(np.asarray(emb, dtype=np.float32)[order])
        best = np.argmax(E @ V.T, axis=1)
        for i, b in zip(order, best):
            topics[int(b)]["count"] += 1; choices.append((i, topics[int(b)]["id"]))
    rec = {"seed": seed, "model": GEN_MODEL, "gen_variant": GEN_VARIANT, "n_docs": len(order), "n_topics_raw": len(topics), "invalid": 0,
           "minutes": (time.perf_counter() - t0) / 60, "topics": topics, "choices": choices, "order": order, "raw_output_chars": len(out or "")}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    log.info("generation(batch) s%d: %d topics from %d docs, %.1f min", seed, len(topics), len(order), rec["minutes"])
    return rec


# ====================================================================== stage 2: refinement
def topic_vectors(topics, embedder):
    texts = [f"{t['name']}: {t['desc']}" for t in topics]
    return _normalize(embedder.embed_texts(texts)) if texts else np.zeros((0, 1024), dtype=np.float32)


def refine(gen: dict, variant: str, embedder) -> dict:
    """토픽 병합·정리. 반환: {"topics": [...], "map": {raw_id: new_id}}"""
    raw = gen["topics"]
    if not raw:
        return {"topics": [], "map": {}}
    V = topic_vectors(raw, embedder)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    if len(raw) == 1:
        groups = np.array([1])
    else:
        Z = linkage(pdist(V, metric="cosine"), method="average")
        if variant == "k20":
            groups = fcluster(Z, t=min(K_TARGET, len(raw)), criterion="maxclust")
        else:
            groups = fcluster(Z, t=1 - MERGE_THRESHOLD, criterion="distance")
    merged, mapping = [], {}
    for g in sorted(set(int(x) for x in groups)):
        members = [raw[i] for i in np.where(groups == g)[0]]
        rep = max(members, key=lambda t: t["count"])           # 가장 많이 선택된 토픽의 이름·설명을 대표로
        count = sum(t["count"] for t in members)
        merged.append({"id": len(merged) + 1, "name": rep["name"], "desc": rep["desc"], "count": count,
                       "merged_from": [t["id"] for t in members]})
        for t in members:
            mapping[t["id"]] = merged[-1]["id"]
    if variant == "free":
        keep = [t for t in merged if t["count"] >= MIN_COUNT]
        dropped = [t for t in merged if t["count"] < MIN_COUNT]
        for t in dropped:
            for r in t["merged_from"]:
                mapping[r] = -1
        renum = {t["id"]: k + 1 for k, t in enumerate(keep)}
        for t in keep:
            t["id"] = renum[t["id"]]
        mapping = {r: (renum[m] if m in renum else -1) for r, m in mapping.items()}
        merged = keep
    return {"topics": merged, "map": mapping, "n_raw": len(raw)}


def run_refinement(seed, gen, variant, embedder):
    path = OUT / str(seed) / f"topics_{variant}.json"
    if path.exists():
        return json.loads(path.read_text())
    rec = refine(gen, variant, embedder)
    rec.update({"seed": seed, "variant": variant})
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    log.info("refine s%d %s: %d raw → %d topics", seed, variant, rec["n_raw"], len(rec["topics"]))
    return rec


# ====================================================================== stage 3: assignment
def assign_prompt(topics: List[dict], headline: str) -> str:
    lines = ["다음 뉴스 헤드라인을 아래 주제 목록 가운데 가장 잘 맞는 하나에 배정하세요. 맞는 주제가 없으면 0을 출력하세요.", "",
             "주제 목록:"]
    for t in topics:
        lines.append(f"[{t['id']}] {t['name']}: {t['desc']}")
    lines += ["", f"헤드라인: {headline}", "", "출력: 주제 번호 하나만 (숫자만). 다른 말은 쓰지 마세요."]
    return "\n".join(lines)


NUM_RE = re.compile(r"\[?\s*(\d+)\s*\]?")


def parse_assign(text: str, valid_ids: set) -> Tuple[int, str]:
    """반환: (토픽 id | 0=없음 | -2=무효, 상태)."""
    m = NUM_RE.search((text or "").strip())
    if not m:
        return -2, "invalid"
    v = int(m.group(1))
    if v == 0:
        return 0, "none"
    if v in valid_ids:
        return v, "ok"
    return -2, "invalid"


def run_assignment(corpus, emb, seed, variant, mode, subset_n=0, temperature=0.0):
    tag = f"assign_{variant}_{mode}" + ((f"_rand{subset_n}" if SUBSET_MODE == "random" else f"_sub{subset_n}") if subset_n else "") + (f"_ord{TOPIC_ORDER_SEED}" if (TOPIC_ORDER_SEED and mode == "llm") else "")
    path = OUT / str(seed) / f"{tag}.json"
    if path.exists():
        log.info("%s s%d exists — skip", tag, seed); return json.loads(path.read_text())
    topics = json.loads((OUT / str(seed) / f"topics_{variant}.json").read_text())["topics"]
    if not topics:
        log.warning("no topics for s%d %s", seed, variant); return None
    n = len(corpus); emb = np.asarray(emb, dtype=np.float32)
    idx = _subset(emb, subset_n, seed) if subset_n else list(range(n))
    assign = np.full(n, -1, dtype=int)         # -1 = 평가 대상 아님(부분집합 밖) 또는 없음/무효
    status = {"ok": 0, "none": 0, "invalid": 0}
    t0 = time.perf_counter()
    if mode == "embed":
        V = topic_vectors(topics, _embedder()); E = _normalize(emb[idx])
        best = np.argmax(E @ V.T, axis=1)
        for k, i in enumerate(idx):
            assign[i] = topics[int(best[k])]["id"]
        status["ok"] = len(idx)
    else:
        llm = _llm(); texts = corpus.texts
        shown = topics; back = None
        if TOPIC_ORDER_SEED:
            perm = np.random.default_rng(TOPIC_ORDER_SEED).permutation(len(topics))
            shown = [{"id": k + 1, "name": topics[p]["name"], "desc": topics[p]["desc"]} for k, p in enumerate(perm)]
            back = {k + 1: topics[p]["id"] for k, p in enumerate(perm)}
        valid = {t["id"] for t in shown}

        def _call(i):
            try:
                return llm.chat_text(ASSIGN_MODEL, [{"role": "user", "content": assign_prompt(shown, texts[i])}],
                                     temperature=temperature, max_tokens=8, use_cache=True, cache_tag=PROMPT_TAG + ":assign")
            except Exception as e:
                log.warning("assign call failed doc %d: %s", i, e); return ""

        if WORKERS > 1:
            from concurrent.futures import ThreadPoolExecutor
            log.info("  %s s%d: %d docs with %d parallel requests", tag, seed, len(idx), WORKERS)
            ex = ThreadPoolExecutor(max_workers=WORKERS); outs = ex.map(_call, idx)
        else:
            ex = None; outs = map(_call, idx)
        for k, (i, out) in enumerate(zip(idx, outs)):
            v, st = parse_assign(out, valid); status[st] += 1
            if back is not None and v > 0:
                v = back[v]
            assign[i] = v if v > 0 else -1
            if k % 500 == 0 and k:
                log.info("  %s s%d: %d/%d docs (%.1f min)", tag, seed, k, len(idx), (time.perf_counter() - t0) / 60)
        if ex is not None:
            ex.shutdown()
    minutes = (time.perf_counter() - t0) / 60
    rec = evaluate_assignment(corpus, emb, seed, tag, topics, assign, idx, status, minutes)
    rec["workers"] = WORKERS
    path.write_text(json.dumps(rec, ensure_ascii=False))
    m = rec["metrics"]
    log.info("%-28s s%d: K=%d nmi=%.3f ari=%.3f pur=%.3f pur_l2=%.3f coverage=%.3f none=%.1f%% invalid=%.1f%% (%.1f min, %.2f s/doc)",
             tag, seed, len(topics), m["nmi"], m["ari"], m["purity"], m["purity_l2"], m["coverage_eval"],
             rec["none_pct"], rec["invalid_pct"], minutes, minutes * 60 / max(1, len(idx)))
    return rec


def assign_prompt_forced(topics: List[dict], headline: str) -> str:
    """두 번째 배정(원 TopicGPT의 재배정 단계): '없음' 선택지 없이 가장 가까운 주제 하나를 고르게 한다."""
    lines = ["다음 뉴스 헤드라인을 아래 주제 목록 가운데 가장 가까운 하나에 배정하세요. 완전히 맞지 않더라도 반드시 하나를 고르세요.", "",
             "주제 목록:"]
    for t in topics:
        lines.append(f"[{t['id']}] {t['name']}: {t['desc']}")
    lines += ["", f"헤드라인: {headline}", "", "출력: 주제 번호 하나만 (숫자만). 다른 말은 쓰지 마세요."]
    return "\n".join(lines)


def run_second_pass(corpus, emb, seed, variant, tag_in, temperature=0.0):
    """tag_in 결과에서 미배정(답 0·무효) 문서만 강제 선택 프롬프트로 다시 배정해 전수 배정을 만든다."""
    path_in = OUT / str(seed) / f"{tag_in}.json"
    tag = tag_in + "_pass2"; path = OUT / str(seed) / f"{tag}.json"
    if path.exists():
        log.info("%s s%d exists — skip", tag, seed); return json.loads(path.read_text())
    rec0 = json.loads(path_in.read_text())
    topics = json.loads((OUT / str(seed) / f"topics_{variant}.json").read_text())["topics"]
    valid = {t["id"] for t in topics}; texts = corpus.texts; llm = _llm()
    idx = rec0["eval_idx"] or list(range(len(corpus)))
    assign = np.array(rec0["assignments"], dtype=int)
    todo = [i for i in idx if assign[i] < 0]
    status = {"ok": 0, "none": 0, "invalid": 0}; t0 = time.perf_counter()

    def _call(i):
        try:
            return llm.chat_text(ASSIGN_MODEL, [{"role": "user", "content": assign_prompt_forced(topics, texts[i])}],
                                 temperature=temperature, max_tokens=8, use_cache=True, cache_tag=PROMPT_TAG + ":assign_forced")
        except Exception as e:
            log.warning("forced call failed doc %d: %s", i, e); return ""
    log.info("  %s s%d: second pass on %d unassigned docs", tag, seed, len(todo))
    for k, i in enumerate(todo):
        v, st = parse_assign(_call(i), valid); status[st] += 1
        assign[i] = v if v > 0 else -1
        if k % 500 == 0 and k:
            log.info("  %s s%d: %d/%d docs (%.1f min)", tag, seed, k, len(todo), (time.perf_counter() - t0) / 60)
    minutes = (time.perf_counter() - t0) / 60
    rec = evaluate_assignment(corpus, emb, seed, tag, topics, assign, idx, status, minutes)
    rec["n_second_pass"] = len(todo)
    path.write_text(json.dumps(rec, ensure_ascii=False))
    m = rec["metrics"]
    log.info("%-28s s%d: nmi=%.3f ari=%.3f pur=%.3f pur_l2=%.3f coverage=%.3f (second pass %d docs, %.1f min)",
             tag, seed, m["nmi"], m["ari"], m["purity"], m["purity_l2"], m["coverage_eval"], len(todo), minutes)
    return rec


def evaluate_assignment(corpus, emb, seed, tag, topics, assign, idx, status, minutes):
    """평가 대상(idx) 안에서만 지표를 계산한다. evaluate()는 -1을 미배정으로 다루므로 부분집합 밖은 -1로 둔다."""
    from core.metrics.suite import evaluate
    from core.types import TopicResult
    l1, l2 = _labels(corpus)
    sub = np.asarray(idx)
    a_sub = assign[sub]
    # evaluate()용 결과: 부분집합만 잘라 새 코퍼스처럼 다루기보다, 전체 배열에 -1을 두고 평가 (coverage는 따로 계산)
    keywords = {t["id"]: [w for w in re.split(r"[\s,·/]+", t["name"] + " " + t["desc"]) if w][:10] for t in topics}
    labels = {t["id"]: t["name"] for t in topics}
    res = TopicResult(model_name=tag, config_hash=tag, seed=seed, assignments=assign, topic_keywords=keywords, topic_labels=labels)
    rep = evaluate(res, corpus, emb)
    m = {k: float(v) for k, v in rep.scalars.items()}
    m["coverage_eval"] = float(np.mean(a_sub >= 0))                 # 평가 대상 안에서 배정된 비율
    m["purity_l2"] = _purity(assign, l2, sub)
    m["purity_l1_eval"] = _purity(assign, l1, sub)
    sizes = {int(t): int(np.sum(a_sub == t)) for t in set(int(x) for x in a_sub if x >= 0)}
    n_eval = len(idx)
    return {"name": tag, "seed": seed, "variant": tag.split("_")[1], "mode": tag.split("_")[2], "n_eval": n_eval,
            "n_topics": len(topics), "metrics": m, "status": status,
            "none_pct": status["none"] / n_eval * 100, "invalid_pct": status["invalid"] / n_eval * 100,
            "largest_topic_share": (max(sizes.values()) / n_eval * 100) if sizes else 0.0,
            "minutes": minutes, "eval_idx": [int(i) for i in idx] if n_eval < len(assign) else None,
            "assignments": [int(a) for a in assign]}


# ====================================================================== summary
def summarize(corpus_hash=None):
    import pandas as pd
    recs = []
    for f in sorted(OUT.glob("*/assign_*.json")):
        r = json.loads(f.read_text()); recs.append(r)
    lines = ["# TopicGPT-style generation/assignment — summary", ""]
    gens = [json.loads(f.read_text()) for f in sorted(OUT.glob("*/generation.json"))]
    if gens:
        lines += ["## Generation (1,000-doc pool, per seed)", ""]
        for g in gens:
            lines.append(f"- seed {g['seed']}: {g['n_topics_raw']} raw topics, {g['invalid']} invalid outputs, {g['minutes']:.1f} min")
        for v in VARIANTS:
            ks = [len(json.loads(f.read_text())["topics"]) for f in sorted(OUT.glob(f"*/topics_{v}.json"))]
            if ks:
                lines.append(f"- {v}: topics after refinement = {ks}")
        lines.append("")
    if recs:
        df = pd.DataFrame([{"name": r["name"], "seed": r["seed"], "K": r["n_topics"], "n_eval": r["n_eval"],
                            "nmi": r["metrics"]["nmi"], "ari": r["metrics"]["ari"], "purity": r["metrics"]["purity_l1_eval"],
                            "purity_l2": r["metrics"]["purity_l2"], "coverage": r["metrics"]["coverage_eval"],
                            "npmi": r["metrics"].get("npmi"), "cohesion": r["metrics"].get("coherence_emb"),
                            "none_pct": r["none_pct"], "invalid_pct": r["invalid_pct"], "largest_pct": r["largest_topic_share"],
                            "sec_per_doc": r["minutes"] * 60 / max(1, r["n_eval"])} for r in recs])
        lines += ["## Assignment (means over seeds; SD in parentheses where n > 1)", "",
                  df.groupby("name").agg(["mean", "std", "count"]).round(3).to_markdown(), ""]
        lines.append("## Stability across seeds (ARI of assignments on the common evaluated documents)")
        for name, grp in df.groupby("name"):
            rs = [r for r in recs if r["name"] == name]
            if len(rs) > 1:
                vals = [_ari(np.array(a["assignments"]), np.array(b["assignments"])) for a, b in itertools.combinations(rs, 2)]
                lines.append(f"- {name}: {np.nanmean(vals):.3f} (SD {np.nanstd(vals, ddof=1) if len(vals) > 1 else 0:.3f}, {len(vals)} pairs)")
        lines.append("")
    # topic-set stability: best-match cosine of topic descriptions between seeds
    try:
        embedder = _embedder()
        for v in VARIANTS:
            files = sorted(OUT.glob(f"*/topics_{v}.json"))
            if len(files) > 1:
                vecs = [topic_vectors(json.loads(f.read_text())["topics"], embedder) for f in files]
                sims = []
                for A, B in itertools.combinations(vecs, 2):
                    if len(A) and len(B):
                        S = A @ B.T; sims.append(float((S.max(axis=1).mean() + S.max(axis=0).mean()) / 2))
                lines.append(f"- topic-set stability ({v}): mean best-match cosine between seeds = {np.mean(sims):.3f} (SD {np.std(sims, ddof=1) if len(sims) > 1 else 0:.3f})")
    except Exception as e:
        lines.append(f"- topic-set stability: not computed ({e})")
    out = ROOT / "results" / ("topicgpt_summary.md" if GEN_VARIANT == "plain" else f"topicgpt_{GEN_VARIANT}_summary.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines)); print(f"\nwritten → {out}")


# ====================================================================== check
def setup_check(corpus_hash):
    ok = True
    llm = _llm()
    try:
        ver = llm.ping(); models = llm.list_models()
        print(f"[1] Ollama: {'OK ' + str(ver) if ver else 'FAIL'}; models: {len(models)}")
        for need in {GEN_MODEL, ASSIGN_MODEL}:
            if need not in models and not any(m.startswith(need) for m in models):
                print(f"    !! 모델 {need} 이 없습니다"); ok = False
    except Exception as e:
        print(f"[1] Ollama FAIL: {e}"); ok = False
    try:
        from core.data.corpus_store import load_corpus
        from core.data.prepare import get_corpus_embeddings
        corpus = load_corpus(corpus_hash); emb = get_corpus_embeddings(corpus)
        print(f"[2] corpus {corpus.name}: {len(corpus)} docs, emb {tuple(emb.shape)}; pool {len(_pool(emb, 42))} docs")
    except Exception as e:
        print(f"[2] corpus FAIL: {e}"); ok = False; corpus = None
    try:
        import scipy, sklearn, pandas  # noqa: F401
        V = topic_vectors([{"name": "반도체 수출", "desc": "반도체 수출과 산업 정책"}], _embedder()); print(f"[3] embedder OK {V.shape}")
    except Exception as e:
        print(f"[3] embedder/scipy FAIL: {e}"); ok = False
    if corpus is not None:
        try:
            t0 = time.perf_counter()
            out = llm.chat_text(GEN_MODEL, [{"role": "user", "content": gen_prompt([], "SK하이닉스, HBM 수출 역대 최대")}], temperature=0.0, max_tokens=60, use_cache=False)
            print(f"[4] generation call: {out!r} → parsed {parse_gen(out, [])} ({time.perf_counter() - t0:.1f}s)")
            topics = [{"id": 1, "name": "반도체 수출", "desc": "반도체 수출과 산업 정책"}, {"id": 2, "name": "프로야구", "desc": "프로야구 경기 결과"}]
            t0 = time.perf_counter()
            out = llm.chat_text(ASSIGN_MODEL, [{"role": "user", "content": assign_prompt(topics, "SK하이닉스, HBM 수출 역대 최대")}], temperature=0.0, max_tokens=8, use_cache=False)
            print(f"[5] assignment call: {out!r} → parsed {parse_assign(out, {1, 2})} ({time.perf_counter() - t0:.1f}s; 기대값 1)")
        except Exception as e:
            print(f"[4/5] LLM FAIL: {e}"); ok = False
    print("SETUP OK" if ok else "SETUP 문제 있음")


# ====================================================================== main
def main():
    global GEN_MODEL, ASSIGN_MODEL, OUT, GEN_VARIANT, PROMPT_TAG, WORKERS, SUBSET_MODE, TOPIC_ORDER_SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-hash", required=True)
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--stage", default="all", help="gen | assign | all")
    ap.add_argument("--variants", default="free,k20")
    ap.add_argument("--assign-mode", default="embed,llm", help="embed | llm | embed,llm")
    ap.add_argument("--assign-subset", type=int, default=0, help="LLM 배정 문서 수 (0 = 전수)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--model", default=DEFAULT_LLM_MODEL, help="생성·배정 LLM (결과는 모델별 폴더)")
    ap.add_argument("--gen-variant", default="plain", choices=["plain", "seeded", "batch"], help="seeded: 시드 토픽 + 분야 수준 지시 (결과는 runs/topicgpt_seeded/)")
    ap.add_argument("--workers", type=int, default=0, help="LLM 배정 동시 요청 수 (0 = 환경변수 TOPICGPT_WORKERS 또는 runs/topicgpt_workers.txt, 없으면 1)")
    ap.add_argument("--subset-mode", default="strata", choices=["strata", "random"], help="LLM 배정 부분집합: strata(층 중심 최근접) | random(단순무작위 고정)")
    ap.add_argument("--topic-order-seed", type=int, default=0, help=">0이면 LLM 배정 프롬프트의 토픽 목록 순서를 섞는다 (순서 효과 실험)")
    ap.add_argument("--second-pass", action="store_true", help="LLM 배정 결과의 미배정 문서를 강제 선택으로 재배정 (원 TopicGPT 재배정 단계)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    GEN_MODEL = ASSIGN_MODEL = args.model
    GEN_VARIANT = args.gen_variant
    SUBSET_MODE = args.subset_mode
    TOPIC_ORDER_SEED = args.topic_order_seed
    WORKERS = args.workers or int(os.environ.get("TOPICGPT_WORKERS", "0") or 0)
    if WORKERS <= 0:
        wf = RUNS_DIR / "topicgpt_workers.txt"
        try:
            WORKERS = int(wf.read_text().strip()) if wf.exists() else 1
        except ValueError:
            WORKERS = 1
    WORKERS = max(1, WORKERS)
    if GEN_VARIANT != "plain":
        OUT = RUNS_DIR / f"topicgpt_{GEN_VARIANT}"; OUT.mkdir(parents=True, exist_ok=True); PROMPT_TAG = f"topicgpt_{GEN_VARIANT}_v1"
    if args.model != DEFAULT_LLM_MODEL:
        OUT = OUT / ("model_" + re.sub(r"[^A-Za-z0-9.]+", "_", args.model)); OUT.mkdir(parents=True, exist_ok=True)
    if args.check:
        setup_check(args.corpus_hash); return
    if args.summarize:
        summarize(args.corpus_hash); return
    from core.data.corpus_store import load_corpus
    from core.data.prepare import get_corpus_embeddings
    corpus = load_corpus(args.corpus_hash); emb = get_corpus_embeddings(corpus)
    seeds = [int(s) for s in args.seeds.split(",")]; variants = args.variants.split(","); modes = args.assign_mode.split(",")
    log.info("corpus %s: %d docs; seeds %s; stage %s; variants %s; modes %s; subset %d; model %s; gen %s; workers %d → %s",
             corpus.name, len(corpus), seeds, args.stage, variants, modes, args.assign_subset, GEN_MODEL, GEN_VARIANT, WORKERS, OUT)
    t_all = time.perf_counter()
    embedder = _embedder()
    for s in seeds:
        try:
            if args.stage in ("gen", "all"):
                gen = run_generation(corpus, emb, s, args.temperature)
                for v in variants:
                    run_refinement(s, gen, v, embedder)
            if args.stage in ("assign", "all"):
                for v in variants:
                    for mode in modes:
                        run_assignment(corpus, emb, s, v, mode, subset_n=(args.assign_subset if mode == "llm" else 0), temperature=args.temperature)
                        if args.second_pass and mode == "llm":
                            sub = args.assign_subset
                            tag_in = f"assign_{v}_llm" + ((f"_rand{sub}" if SUBSET_MODE == "random" else f"_sub{sub}") if sub else "")
                            run_second_pass(corpus, emb, s, v, tag_in, temperature=args.temperature)
        except Exception:
            log.exception("seed %d failed — continuing", s)
    log.info("all done in %.1f h", (time.perf_counter() - t_all) / 3600)
    summarize(args.corpus_hash)


if __name__ == "__main__":
    main()
