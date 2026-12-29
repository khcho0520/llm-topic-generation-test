"""LLM 배정과 비교하는 대조군. 결과: runs/controls/
  described  K-means 토픽의 한 문장 설명을 임베딩해 전체 문서를 최근접 설명에 배정
  pool       K-means를 LLM이 읽은 1,000건(층화 풀)과 시드별 무작위 1,000건에만 학습
  lr, roberta  35B LLM 배정 결과로 분류기를 학습해 전체 문서에 적용
실행: python scripts/controls.py <hash> [described,pool,lr,roberta]
"""
from __future__ import annotations
import json, logging, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import RUNS_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("controls")
OUT = RUNS_DIR / "controls"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 43, 44, 45, 46]
RB = RUNS_DIR / "kmeans"


def norm(m):
    m = np.asarray(m, dtype=np.float32); return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False)); log.info("saved %s", name)


def random_pool(n, seed, size=1000):
    return [int(i) for i in np.random.default_rng(seed).choice(n, size, replace=False)]


def kmeans_description_assign(emb):
    from core.llm.embeddings import get_default_embedder
    E = norm(emb); embd = get_default_embedder()
    for s in SEEDS:
        if (OUT / f"kmeans_described_s{s}.json").exists(): continue
        mat = json.loads((RB / f"material_s{s}.json").read_text())
        tids = sorted(int(t) for t in mat["labels"]); texts = [mat["labels"][str(t)] for t in tids]
        V = norm(embd.embed_texts(texts)); best = np.argmax(E @ V.T, axis=1)
        save(f"kmeans_described_s{s}.json", {"seed": s, "topic_ids": tids, "texts": texts,
                                       "assignments": [int(tids[b]) for b in best]})


def kmeans_on_pool(emb):
    from sklearn.cluster import KMeans
    from umap import UMAP
    from core.models.qualit.candidates import select_candidate_indices
    E = norm(emb); n = len(E)
    strata = sorted(int(i) for i in select_candidate_indices(np.asarray(emb, dtype=np.float32), 1000))
    for s in SEEDS:
        for pname, pool in (("strata", strata), ("random", sorted(random_pool(n, s)))):
            f = OUT / f"kmeans_on_pool_{pname}_s{s}.json"
            if f.exists(): continue
            t0 = time.perf_counter(); P = E[pool]
            red = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=s).fit(P)
            km = KMeans(n_clusters=20, random_state=s, n_init=10).fit(red.embedding_)
            a_umap = km.predict(np.asarray(red.transform(E), dtype=np.float32))
            km2 = KMeans(n_clusters=20, random_state=s, n_init=10).fit(P)          # 원 임베딩 공간(정규화) 비교용
            a_emb = km2.predict(E)
            save(f.name, {"seed": s, "pool": pname, "pool_idx": pool, "assign_umap": [int(x) for x in a_umap],
                          "assign_emb": [int(x) for x in a_emb], "minutes": (time.perf_counter() - t0) / 60})


def train_lr(Xtr, ytr, Xte, seed):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed).fit(Xtr, ytr)
    return clf, clf.predict_log_proba(Xte)


def train_roberta(texts_tr, ytr, texts_te, n_labels, seed, epochs=2, bs=32, lr=3e-5, max_len=64):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    name = "klue/roberta-base"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=n_labels).to(dev)
    enc = tok(list(texts_tr), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    y = torch.tensor(np.asarray(ytr), dtype=torch.long)
    n = len(y); steps = epochs * ((n + bs - 1) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    g = torch.Generator().manual_seed(seed); model.train(); t0 = time.perf_counter(); k = 0
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for b in range(0, n, bs):
            ix = perm[b:b + bs]
            out = model(input_ids=enc["input_ids"][ix].to(dev), attention_mask=enc["attention_mask"][ix].to(dev), labels=y[ix].to(dev))
            out.loss.backward(); opt.step(); sch.step(); opt.zero_grad(); k += 1
            if k % 200 == 0:
                log.info("    roberta step %d/%d loss %.3f (%.1f min)", k, steps, float(out.loss), (time.perf_counter() - t0) / 60)
    model.eval(); te = tok(list(texts_te), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    logits = []
    with torch.no_grad():
        for b in range(0, len(texts_te), 256):
            o = model(input_ids=te["input_ids"][b:b + 256].to(dev), attention_mask=te["attention_mask"][b:b + 256].to(dev))
            logits.append(torch.log_softmax(o.logits.float(), -1).cpu().numpy())
    return np.concatenate(logits), (time.perf_counter() - t0) / 60


def c_distill(corpus, emb, which):
    E = norm(emb); texts = corpus.texts; n = len(texts)
    src = RUNS_DIR / "topicgpt" / "model_qwen4_35b_a3b"
    for s in SEEDS:
        f = OUT / f"distill_{which}_s{s}.json"
        if f.exists(): continue
        r = json.loads((src / str(s) / "assign_k20_llm_rand5000.json").read_text())
        a = np.asarray(r["assignments"], dtype=int); idx = np.asarray(r["eval_idx"], dtype=int)
        lab = idx[a[idx] >= 0]; ids = sorted(set(int(x) for x in a[lab])); enc = {t: k for k, t in enumerate(ids)}
        y = np.array([enc[int(a[i])] for i in lab]); t0 = time.perf_counter()
        if which == "lr":
            _, lp = train_lr(E[lab], y, E, s); minutes = (time.perf_counter() - t0) / 60
        else:
            lp, minutes = train_roberta([texts[i] for i in lab], y, list(texts), len(ids), s, epochs=3)
        pred = [int(ids[k]) for k in np.argmax(lp, 1)]
        save(f.name, {"seed": s, "clf": which, "n_train": int(len(lab)), "n_topics": len(ids), "minutes": minutes,
                      "assignments": pred})
        log.info("C distill %s s%d: %d training docs, %.1f min", which, s, len(lab), minutes)


def main():
    from core.data.corpus_store import load_corpus
    from core.data.prepare import get_corpus_embeddings
    corpus = load_corpus(sys.argv[1]); emb = np.asarray(get_corpus_embeddings(corpus), dtype=np.float32)
    steps = {"described": lambda: kmeans_description_assign(emb), "pool": lambda: kmeans_on_pool(emb),
             "lr": lambda: c_distill(corpus, emb, "lr"), "roberta": lambda: c_distill(corpus, emb, "roberta")}
    for st in (sys.argv[2].split(",") if len(sys.argv) > 2 else list(steps)):
        t0 = time.perf_counter(); log.info("=== step %s", st); steps[st](); log.info("=== step %s done (%.1f min)", st, (time.perf_counter() - t0) / 60)


if __name__ == "__main__":
    main()
