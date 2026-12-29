"""Print Tables 1-3 and the numbers quoted in the text. Reads only results/*.json, so it runs without the corpus.

Run: python scripts/tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

R = Path(__file__).resolve().parents[1] / "results"
D = json.loads((R / "per_seed.json").read_text()); C = json.loads((R / "checks.json").read_text()); W, S = D["whole_corpus"], D["samples"]
ms = lambda x: f"{np.mean(x):.3f} ({np.std(x, ddof=1):.3f})" if len(x) > 1 else f"{x[0]:.3f}"
w = lambda n, k: np.array([r[k] for r in W[n].values()], dtype=float)
v = lambda n, m, k: np.array([r[m][k] for r in S[n].values()], dtype=float)


def test(x, y):
    d = x - y; n = len(d); se = d.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1)
    return dict(mean=d.mean(), lo=d.mean() - t * se, hi=d.mean() + t * se, p=2 * stats.t.sf(abs(d.mean() / se), n - 1), p02=stats.t.cdf((d.mean() - .02) / se, n - 1), p01=stats.t.cdf((d.mean() - .01) / se, n - 1), below=int((d < 0).sum()))


def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0.
    for k, i in enumerate(o): run = max(run, min(1., (len(ps) - k) * ps[i])); out[i] = run
    return out


print("Table 1. Topic lists and agreement with the categories on the whole corpus")
for n in W: print(f"  {n:30s} topics {w(n, 'n_topics_used').mean():5.1f}  NMI {ms(w(n, 'nmi'))}  ARI {w(n, 'ari').mean():.3f}  purity {ms(w(n, 'purity'))}  purity(40) {w(n, 'purity_40').mean():.3f}  stability {np.mean(list(D['stability_ari'][n].values())):.3f}")

print("\nTable 2. Tests of the LLM assignment on the typical subset (9B, 20 topics)")
n = "Typical, 9B, 20 topics"; T = [(f"LLM - {o} {k}", test(v(n, "llm", k), v(n, m, k))) for o, m in (("K-means (all)", "kmeans_all"), ("Description", "description_all"), ("K-means (same)", "kmeans_same_documents")) for k in ("nmi", "purity")]
ph = list(holm([t["p"] for _, t in T[:4]])) + [None, None]
for (nm, t), h in zip(T, ph): print(f"  {nm:26s} {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] p {t['p']:.4f} " + (f"pHolm {h:.4f}" if h is not None else f"p(d>=.02) {t['p02']:.3f} p(d>=.01) {t['p01']:.4f}"))

print("\nTable 3. Assignment by the LLM and by K-means on the same documents")
for n in S:
    print(f"  {n} (seeds {', '.join(S[n])})")
    for m in ("llm", "kmeans_same_documents", "kmeans_most_certain", "llm_second_pass", "kmeans_all", "description_all"):
        if m not in next(iter(S[n].values())): continue
        sh = v(n, m, "share_assigned_pct"); print(f"    {m:22s} NMI {ms(v(n, m, 'nmi'))}  ARI {v(n, m, 'ari').mean():.3f}  purity {ms(v(n, m, 'purity'))}" + (f"  share {sh.mean():.1f} ({sh.min():.1f}-{sh.max():.1f})" if m.startswith("llm") else ""))
    if len(S[n]) == 5:
        for a, b in (("llm", "kmeans_same_documents"), ("llm_second_pass", "kmeans_all")):
            if a in next(iter(S[n].values())): print(f"    seeds in which {a} purity is below {b}: {test(v(n, a, 'purity'), v(n, b, 'purity'))['below']}")
    if "second_pass_largest_topic_pct" in next(iter(S[n].values())): print("    largest topic among the forced documents (%):", [round(r["second_pass_largest_topic_pct"], 1) for r in S[n].values()])
    print("    seconds per document:", [round(r["seconds_per_document"], 2) for r in S[n].values()])

print("\nNumbers in the text")
for n in ("9B, 20 topics", "35B, 20 topics", "35B, logistic regression", "35B, KLUE-RoBERTa"):
    b = "K-means, described" if "20 topics" in n else "K-means"; t = test(w(b, "purity"), w(n, "purity")); print(f"  purity, {b} - {n}: {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}], higher in {5 - t['below']} of 5 seeds")
for n, g in C["generation"].items(): print(f"  {n:18s} raw topics {[x['raw_topics'] for x in g.values()]}  free {[x['free'] for x in g.values()]}  minutes {[round(x['minutes'], 1) for x in g.values()]}")
print("  largest topic, 9B seed topics (% of the corpus):", {v_: round(w(f"9B, seed topics, {v_}", "largest_topic_pct").mean(), 1) for v_ in ("free", "20 topics")})
f = C["whole_corpus_llm_seed42"]; print(f"  whole corpus, seed 42: {f['hours']:.1f} h, declined {100 - f['llm']['share_assigned_pct']:.1f}%, assigned {f['llm']['n_assigned']}, purity {f['llm']['purity']:.3f}, K-means on the same documents {f['kmeans_same_documents']['purity']:.3f}")
for k, o in C["llm_assignment_stability"].items(): print(f"  stability on {o['n_common']} common documents, {k}:", {m: round(float(np.mean(x)), 3) for m, x in o.items() if isinstance(x, list)})
print("  order of the topic list:", C["topic_list_order"])
