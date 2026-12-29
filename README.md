# LLM-generated topics and embedding clusters on short texts

Code, prompts, and result files for a controlled test of prompt-based topic modeling on Korean news headlines. The paper is not published yet; the citation will be added here.

In prompt-based topic modeling, such as TopicGPT, an LLM reads a sample of documents, writes a list of topics, and then assigns every document to one of them. This experiment runs that procedure with two local models (Qwen3.5-9B and Qwen4-35B-A3B) on five seeds and compares it with K-means clustering of document embeddings, also on exactly the documents that the LLM chose to assign.

This is a reimplementation for local models and Korean headlines, not the original TopicGPT code. The topics are merged with embeddings and not with an LLM.

## Contents

| Path | Content |
|---|---|
| `PROMPTS.md` | The generation and assignment prompts |
| `scripts/run_all.sh` | All commands of the experiment, in order |
| `scripts/kmeans_base.py` | K-means base, centroid margins, and cluster descriptions |
| `scripts/topicgpt_test.py` | Topic generation, merging, assignment, and second pass |
| `scripts/random_pool.py` | The same procedure with a random generation pool for each seed |
| `scripts/controls.py` | Described K-means, K-means on 1,000 documents, classifiers trained on the LLM assignment |
| `scripts/check_reinference.py` | Sends 120 stored prompts again and compares the answers |
| `scripts/analyze.py` | Local run records to `results/` |
| `scripts/tables.py` | `results/` to Tables 1-3 and the numbers in the text |
| `core/` | Embedding, tokenization, Ollama client, keyphrase and description modules, metrics |

## Results

To print the tables of the paper from the released files, without the corpus or an LLM:

```bash
python scripts/tables.py
```

- `results/per_seed.json`: NMI, ARI, purity (4 and 40 categories), and coverage for every topic list on the whole corpus and for every LLM assignment on the samples, with K-means on the same documents; ARI between seed pairs.
- `results/checks.json`: number of topics and generation time, whole-corpus run of seed 42, stability of the LLM assignment, order of the topic list.
- `results/topics/`: the merged topic lists. `9b` and `35b` are the two models; `free` lists were merged by similarity and `k20` lists into 20 topics.
- `results/reinference_check.json`: result of the repeated prompts.

Names in the files: `Typical` is the subset of 5,000 typical documents and `Random` the simple random sample of 5,000. `kmeans_same_documents` is K-means on the documents that the LLM assigned, and `kmeans_most_certain` is K-means on an equal number of documents with the largest centroid margin. The unmerged topic lists are not included because many of their entries repeat a headline; their sizes are in `checks.json`.

## Data

The corpus is 60,363 headlines from five national daily newspapers, January 1 to March 31, 2026, in four top-level categories (politics, society, economy, international). The headlines come from BigKinds (Korea Press Foundation, https://www.bigkinds.or.kr) and are not redistributed here. The repository holds no headline texts, no document-level assignments, and no document-level category labels. Some topic names and keyphrases written by the models repeat a headline or a part of it; any text that shares ten or more consecutive characters with a headline of the corpus is replaced by `[withheld: overlaps a headline]`.

To run the experiment on your own BigKinds export (Excel or CSV with the title and `통합 분류1` columns), use `scripts/prepare_corpus.py`. `data/samples/sample_bigkinds.csv` is a synthetic file with made-up headlines that only shows the expected columns.

## Setup

Tested on macOS (Apple M4 Pro, 64 GB) with Python 3.11. All models run locally.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull bge-m3:latest
ollama pull qwen3.5:9b
ollama pull qwen4:35b-a3b
```

## Running the experiment

```bash
python scripts/prepare_corpus.py my_bigkinds_export.xlsx    # prints the corpus hash
bash scripts/run_all.sh <corpus hash>
python -m pytest tests -q                                   # offline tests
```

The random sample needs a corpus of at least 5,000 documents.

## Notes

- Code comments and log messages are in Korean.
- Answers of the models are stored in `cache/llm_cache.sqlite`, so a prompt is not sent twice. Times per document are therefore too low in runs that repeat stored prompts (for example the 9B random sample of seed 42 and the free lists of seed 45).
- UMAP can give another projection on another machine, and quantized local models can give other answers. The files in `results/` are the values used in the paper.

## Related repository

The earlier study on the same corpus is at https://github.com/khcho0520/katr-topic. The modules in `core/` come from that repository.

## License

MIT License. See `LICENSE`.
