#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo=manasrpandya/flickr-caption-runs

run() {
  local kind="$1" epochs="$2" dst="full/$1"
  hf download "$repo" --repo-type model --local-dir runs --include "$dst/*" -q || true
  if python -c 'import json,sys; assert len(json.load(open(sys.argv[1]))["epochs"]) == int(sys.argv[2])' \
      "runs/$dst/train.json" "$epochs" 2>/dev/null; then
    return
  fi
  python -m cap.data
  python -m cap.train "$kind" --out "runs/$dst" --epochs "$epochs" --batch-size 96
  hf upload "$repo" "runs/$dst" "$dst" --commit-message "save full $kind run"
}

run vit 14
run cnn 12
