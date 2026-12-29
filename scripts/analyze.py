"""Compute every number of the paper from the local run records.

Input  (not redistributed): runs/topicgpt*/ (scripts/topicgpt_test.py, random_pool.py), runs/controls/ (scripts/controls.py),
  runs/kmeans/candidates_s<seed>.json (scripts/kmeans_base.py: K-means on all documents and centroid margins),
  runs/labels.json {"l1": [...], "l2": [...]}
Output (aggregated values only, no document-level data): results/per_seed.json, results/checks.json

Agreement is computed on the assigned documents. Purity is the majority-category share over topics.
Run: python scripts/analyze.py [--runs runs]
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 43, 44, 45, 46]
Q4 = "model_qwen4_35b_a3b"


def load(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default=str(ROOT / "runs")); args = ap.parse_args(); RUNS = Path(args.runs)
    lab = load(RUNS / "labels.json"); L1 = np.array(lab["l1"], dtype=object).astype(str); L2 = np.array(lab["l2"], dtype=object).astype(str); N = len(L1); ALL = np.arange(N)

    def purity(t, l): return sum(Counter(l[t == k].tolist()).most_common(1)[0][1] for k in np.unique(t)) / len(t)

    def met(a, idx):
        t = a[idx]; m = t >= 0; d, t = idx[m], t[m]
        return {"n_evaluated": int(len(idx)), "n_assigned": int(len(d)), "share_assigned_pct": float(m.mean() * 100), "n_topics_used": int(len(np.unique(t))),
                "largest_topic_pct": float(max(Counter(t.tolist()).values()) / len(idx) * 100),
                "nmi": float(normalized_mutual_info_score(L1[d], t)), "ari": float(adjusted_rand_score(L1[d], t)), "purity": purity(t, L1[d]), "purity_40": purity(t, L2[d])}

    def arr(p, key="assignments"): return np.array(load(p)[key])

    def stability(A, idx=ALL): return {f"{a}-{b}": float(adjusted_rand_score(A[a][idx], A[b][idx])) for a, b in itertools.combinations(A, 2)}

    km = {s: arr(RUNS / f"kmeans/candidates_s{s}.json") for s in SEEDS}; margin = {s: arr(RUNS / f"kmeans/candidates_s{s}.json", "margin") for s in SEEDS}
    T9, T35 = RUNS / "topicgpt", RUNS / "topicgpt" / Q4

    # ---- whole corpus: topic lists (Table 1)
    corpus, stab = {}, {}
    def add(name, get, seeds=SEEDS):
        A = {s: get(s) for s in seeds}; corpus[name] = {str(s): met(A[s], ALL) for s in seeds}; stab[name] = stability(A)
    add("K-means", lambda s: km[s])
    add("K-means, described", lambda s: arr(RUNS / f"controls/kmeans_described_s{s}.json"))
    add("K-means on 1,000", lambda s: arr(RUNS / f"controls/kmeans_on_pool_strata_s{s}.json", "assign_umap"))
    add("K-means on 1,000 random", lambda s: arr(RUNS / f"controls/kmeans_on_pool_random_s{s}.json", "assign_umap"))
    for nm, d in (("9B", T9), ("35B", T35), ("9B, seed topics", RUNS / "topicgpt_seeded"), ("35B, batch", RUNS / "topicgpt_batch" / Q4),
                  ("9B, random pool", RUNS / "topicgpt_randpool"), ("35B, random pool", RUNS / "topicgpt_randpool" / Q4)):
        for v, vn in (("free", "free"), ("k20", "20 topics")): add(f"{nm}, {vn}", lambda s, d=d, v=v: arr(d / str(s) / f"assign_{v}_embed.json"))
    for tag, nm in (("lr", "35B, logistic regression"), ("roberta", "35B, KLUE-RoBERTa")): add(nm, lambda s, tag=tag: arr(RUNS / f"controls/distill_{tag}_s{s}.json"))

    # ---- samples: assignment by the LLM (Tables 2 and 3)
    samples = {}
    def sample(name, d, v, sub, seeds):
        out = {}
        for s in seeds:
            f = d / str(s) / f"assign_{v}_llm_{sub}.json"; r = load(f); A = np.array(r["assignments"]); idx = np.array(r["eval_idx"]); asg = idx[A[idx] >= 0]
            certain = idx[np.argsort(-margin[s][idx])][: len(asg)]
            o = {"status": r["status"], "seconds_per_document": r["minutes"] * 60 / r["n_eval"], "llm": met(A, idx), "kmeans_all": met(km[s], idx), "kmeans_same_documents": met(km[s], asg),
                 "kmeans_most_certain": met(km[s], certain), "description_all": met(arr(d / str(s) / f"assign_{v}_embed.json"), idx)}
            p2 = d / str(s) / f"assign_{v}_llm_{sub}_pass2.json"
            if p2.exists():
                r2 = load(p2); A2 = np.array(r2["assignments"]); o["llm_second_pass"] = met(A2, idx); forced = idx[A[idx] < 0]; got = A2[forced]; got = got[got >= 0]
                o["second_pass_largest_topic_pct"] = float(max(Counter(got.tolist()).values()) / len(forced) * 100)
            out[str(s)] = o
        samples[name] = out
    for v, vn in (("k20", "20 topics"), ("free", "free")):
        sample(f"Typical, 9B, {vn}", T9, v, "sub5000", SEEDS)
        for nm, d in (("9B", T9), ("35B", T35)): sample(f"Random, {nm}, {vn}", d, v, "rand5000", SEEDS if v == "k20" else [42, 43])
    sample("Random, 35B, random pool, 20 topics", RUNS / "topicgpt_randpool" / Q4, "k20", "rand5000", SEEDS)
    sample("Random (2,000), 9B, random pool, 20 topics", RUNS / "topicgpt_randpool", "k20", "rand2000", SEEDS)
    sample("Random, 35B, batch, 20 topics", RUNS / "topicgpt_batch" / Q4, "k20", "rand5000", [42])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/per_seed.json").write_text(json.dumps({"n_documents": N, "whole_corpus": corpus, "stability_ari": stab, "samples": samples}, indent=1, ensure_ascii=False))

    # ---- checks
    C = {}
    full = load(T9 / "42/assign_k20_llm.json"); A = np.array(full["assignments"]); asg = ALL[A >= 0]
    C["whole_corpus_llm_seed42"] = {"hours": full["minutes"] / 60, "none_pct": full["none_pct"], "llm": met(A, ALL), "kmeans_same_documents": met(km[42], asg)}
    # number of topics and generation time
    gen = {}
    for nm, d in (("9B", T9), ("35B", T35), ("9B, seed topics", RUNS / "topicgpt_seeded"), ("35B, batch", RUNS / "topicgpt_batch" / Q4), ("9B, random pool", RUNS / "topicgpt_randpool"), ("35B, random pool", RUNS / "topicgpt_randpool" / Q4)):
        gen[nm] = {}
        for s in SEEDS:
            g = load(d / str(s) / "generation.json"); gen[nm][str(s)] = {"raw_topics": g["n_topics_raw"], "invalid": g["invalid"], "minutes": g["minutes"], **{v: len(load(d / str(s) / f"topics_{v}.json")["topics"]) for v in ("free", "k20")}}
    C["generation"] = gen
    # stability of the LLM assignment on the typical documents common to all runs
    st = {}
    for v in ("free", "k20"):
        R = {s: load(T9 / str(s) / f"assign_{v}_llm_sub5000.json") for s in SEEDS}; common = np.array(sorted(set.intersection(*[set(r["eval_idx"]) for r in R.values()])))
        X = {s: np.array(r["assignments"]) for s, r in R.items()}; o = {"n_common": int(len(common)), "llm_none_as_cluster": [], "llm_assigned_in_both": [], "kmeans_all": [], "kmeans_assigned_in_both": []}
        for a, b in itertools.combinations(SEEDS, 2):
            both = common[(X[a][common] >= 0) & (X[b][common] >= 0)]
            o["llm_none_as_cluster"].append(float(adjusted_rand_score(X[a][common], X[b][common]))); o["llm_assigned_in_both"].append(float(adjusted_rand_score(X[a][both], X[b][both])))
            o["kmeans_all"].append(float(adjusted_rand_score(km[a][common], km[b][common]))); o["kmeans_assigned_in_both"].append(float(adjusted_rand_score(km[a][both], km[b][both])))
        st[v] = o
    C["llm_assignment_stability"] = st
    # order of the topic list in the prompt (seed 42, 2,000 random documents, six orders)
    O = [load(T9 / "42" / f"assign_k20_llm_rand2000{x}.json") for x in ("", *[f"_ord{i}" for i in range(1, 6)])]; idx = np.array(O[0]["eval_idx"]); M = np.array([np.array(r["assignments"])[idx] for r in O]); n_as = (M >= 0).sum(0)
    ag = [((M[a] == M[b]) & (M[a] >= 0) & (M[b] >= 0)).sum() / ((M[a] >= 0) & (M[b] >= 0)).sum() for a, b in itertools.combinations(range(6), 2)]
    C["topic_list_order"] = {"declined_pct": [float((m < 0).mean() * 100) for m in M], "assigned_in_any_order_pct": float((n_as > 0).mean() * 100), "assigned_in_all_orders_pct_of_those": float((n_as == 6).sum() / (n_as > 0).sum() * 100), "same_topic_when_both_assign_pct": float(np.mean(ag) * 100)}
    (ROOT / "results/checks.json").write_text(json.dumps(C, indent=1, ensure_ascii=False)); print("written results/per_seed.json, checks.json")


if __name__ == "__main__":
    main()
