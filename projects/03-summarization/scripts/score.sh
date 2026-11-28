#!/usr/bin/env bash
# score every generated run (rouge, bertscore, novelty, nli faithfulness) on the colab gpu. the json is
# pushed after every run and runs that are already complete are skipped, so it can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
runs=manasrpandya/cnndm-summ-runs
hf download $runs --repo-type dataset --local-dir runs >/dev/null
if [ -f runs/results/metrics.json ]; then cp runs/results/metrics.json results/metrics.json; fi
for n in lead3 textrank3 distilbart-cnn pegasus-cnndm bart-large-cnn ours-medium-b4 ours-medium-greedy \
  ours-short-b4 ours-long-b4 kd8k-medium-b4 gold8k-medium-b4 \
  xsum-lead1 xsum-lead3 xsum-textrank1 xsum-ours xsum-bart-large; do
  if python -c "import json,sys; sys.exit('bertscore' not in json.load(open('results/metrics.json')).get('$n', {}))"
  then echo "skip $n"; continue; fi
  python -m summ.score $n --res results/metrics.json
  hf upload $runs results/metrics.json results/metrics.json --repo-type dataset >/dev/null
done
echo scored
