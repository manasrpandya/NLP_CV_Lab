#!/usr/bin/env bash
# run from a colab runtime with hugging face authentication and uv available
set -euo pipefail
cd "$(dirname "$0")/.."

runs_repo=${HAR_RUNS_REPO:-manasrpandya/har-runs}
uv venv --allow-existing
uv pip install --torch-backend=cu128 -e .
py=.venv/bin/python
hf=.venv/bin/hf

"$py" - "$runs_repo" <<'PY'
import sys

from huggingface_hub import HfApi

HfApi().create_repo(sys.argv[1], repo_type="dataset", private=True, exist_ok=True)
PY

"$hf" download "$runs_repo" --repo-type dataset --local-dir runs \
  --include 'features/*' 'trained/*' 'references/*' 'onnx/*'

push() {
  "$hf" upload "$runs_repo" "runs/$1" "$1" --repo-type dataset
}

if [[ ! -f runs/features/encoder.json ]]; then
  "$py" -m har.data
  "$py" -m har.extract
  push features
fi

if [[ ! -f runs/trained/summary.json ]]; then
  "$py" -m har.train
  push trained
fi

for key in clip videomae; do
  if [[ ! -f "runs/references/$key.json" ]]; then
    [[ -f data/manifest.json ]] || "$py" -m har.data
    "$py" -m har.references "$key"
    push "references/$key.json"
  fi
done

if [[ ! -f runs/onnx/parity.json ]]; then
  "$py" -m har.export
  push onnx
fi

"$py" -m har.results
