"""Build the corpus from your own BigKinds export (Excel or CSV) and write the category labels.

Tokenizes the headlines with Kiwi, computes BGE-M3 embeddings through Ollama, and stores both under cache/.
Duplicate headlines are kept, as in the paper.
Run: python scripts/prepare_corpus.py my_bigkinds_export.xlsx     (prints the corpus hash used by the other scripts)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import RUNS_DIR  # noqa: E402
from core.data.bigkinds import load_bigkinds  # noqa: E402
from core.data.prepare import prepare_corpus  # noqa: E402
from core.metrics.external import extract_major_category  # noqa: E402

corpus = load_bigkinds(sys.argv[1], filename=Path(sys.argv[1]).name, dedup=False)
corpus, emb = prepare_corpus(corpus)
raw = [str(d.meta.get("category") or "") for d in corpus.docs]
labels = {"l1": [extract_major_category(r) or None for r in raw], "l2": [r.split("|")[0].strip() or None for r in raw]}
(RUNS_DIR / "labels.json").write_text(json.dumps(labels, ensure_ascii=False))
print(f"{len(corpus)} documents, embeddings {emb.shape}, corpus hash: {corpus.content_hash}")
