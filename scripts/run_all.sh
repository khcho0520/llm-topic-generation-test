#!/bin/bash
# Full experiment, in the order used for the paper. Finished steps are skipped, so the script can be restarted.
# Usage: bash scripts/run_all.sh <corpus hash>     (Ollama must be running; several days on a Mac mini M4 Pro)
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; H=${1:?corpus hash}; Q4=qwen4:35b-a3b; S=42,43,44,45,46
T="$PY scripts/topicgpt_test.py --corpus-hash $H"; RP="$PY scripts/random_pool.py --corpus-hash $H"
R5="--assign-mode llm --assign-subset 5000 --subset-mode random --second-pass"

# K-means base, centroid margins, and one-sentence cluster descriptions
$PY scripts/kmeans_base.py $H
# 9B: generation, nearest-description assignment, LLM assignment on the typical subset and (seed 42) on the whole corpus
$T --stage gen --seeds $S
$T --stage assign --seeds $S --assign-mode embed
$T --stage assign --seeds $S --assign-mode llm --assign-subset 5000
$T --stage assign --seeds 42 --variants k20 --assign-mode llm --workers 2
# 9B with two seed topics
$T --gen-variant seeded --stage gen --seeds $S
$T --gen-variant seeded --stage assign --seeds $S --assign-mode embed
# 9B on the simple random sample, with the second pass
$T --stage assign --seeds $S --variants k20 $R5
$T --stage assign --seeds 42,43 --variants free $R5
# 35B: generation, assignment on the random sample
$T --model $Q4 --stage gen --seeds $S
$T --model $Q4 --stage assign --seeds $S --assign-mode embed
$T --model $Q4 --stage assign --seeds $S --variants k20 $R5
$T --model $Q4 --stage assign --seeds 42,43 --variants free $R5
# 35B, batch generation
$T --model $Q4 --gen-variant batch --stage gen --seeds $S
$T --model $Q4 --gen-variant batch --stage assign --seeds $S --assign-mode embed
$T --model $Q4 --gen-variant batch --stage assign --seeds 42 --variants k20 --assign-mode llm --assign-subset 5000 --subset-mode random
# order of the topic list in the prompt (seed 42; 0 = original order)
for o in 0 1 2 3 4 5; do
  $T --stage assign --seeds 42 --variants k20 --assign-mode llm --assign-subset 2000 --subset-mode random --topic-order-seed $o
done
# generation from a random pool instead of the stratified pool
$RP --model $Q4 --stage all --assign-mode embed
$RP --model $Q4 --stage assign --variants k20 $R5
$RP --stage all --assign-mode embed
$RP --stage assign --variants k20 --assign-mode llm --assign-subset 2000 --subset-mode random
# controls
$PY scripts/controls.py $H described,pool,lr,roberta

$PY scripts/analyze.py
$PY scripts/tables.py
