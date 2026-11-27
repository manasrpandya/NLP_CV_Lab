#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export hf_repo=manasrpandya/flickr-caption-runs
python -m cap.data

run() {
  local kind="$1"
  shift
  mkdir -p "runs/$kind"
  hf download "$hf_repo" --repo-type model --local-dir runs --include "$kind/*" -q || true
  python -m cap.train "$kind" --out "runs/$kind" "$@"
  hf upload "$hf_repo" "runs/$kind" "$kind" --commit-message "save $kind captioner"
}

run vit --epochs 8 --batch-size 64
run cnn --epochs 10 --batch-size 64
