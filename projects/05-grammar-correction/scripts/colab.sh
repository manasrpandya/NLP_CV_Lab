#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
python -m gec.data

run() {
  local task="$1" epochs="$2" n="$3" batch="$4" repo="$5"
  local out="runs/$task"
  mkdir -p "$out"
  if [ ! -f "$out/train.json" ]; then
    hf download "manasrpandya/$repo" --local-dir "$out" -q >/dev/null 2>&1 || true
  fi
  if ! python -c 'import json, sys; from pathlib import Path
p = Path(sys.argv[1]); f = p / "train.json"
assert (p / "model.safetensors").exists() and f.exists()
assert len(json.loads(f.read_text())["epochs"]) == int(sys.argv[2])' "$out" "$epochs" 2>/dev/null; then
    python -m gec.train "$task" --epochs "$epochs" --n "$n" --bs "$batch"
  fi
  python -m gec.export "$task" --upload-only torch
}

run detect 3 18000 24 gec-detector
run correct 2 24000 20 gec-corrector

for method in detector rules pretrained tuned score; do
  python -m gec.evaluate "$method"
done
for task in detect correct; do
  python -m gec.export "$task" --push
done
