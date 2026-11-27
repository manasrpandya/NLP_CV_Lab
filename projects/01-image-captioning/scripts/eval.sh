#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
data="${1:-data/flickr8k}"
limit="${2:-0}"
mkdir -p results runs/details
run() {
  local name="$1"
  shift
  python -m cap.evaluate "$@" --data "$data" --limit "$limit" --clip --out "results/$name.json" \
    --details "runs/details/$name.json"
}
run cnn cnn --model runs/cnn
run vit vit --model runs/vit --maps
run vit_beam vit --model runs/vit --mode beam
run vit_nucleus vit --model runs/vit --mode nucleus
run blip blip
run git git
run vitgpt2 vitgpt2
