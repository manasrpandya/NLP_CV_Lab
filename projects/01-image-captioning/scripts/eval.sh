#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
data="${1:-data/flickr8k}"
limit="${2:-0}"
prefix=""
extra=()
vit_args=(--maps)
if [[ "$(basename "$data")" == flickr30k* ]]; then
  prefix="transfer_"
  extra=(--exclude-flickr8k)
  vit_args=()
fi
mkdir -p results runs/details
run() {
  local name="$prefix$1"
  shift
  python -m cap.evaluate "$@" --data "$data" --limit "$limit" --clip "${extra[@]}" \
    --out "results/$name.json" --details "runs/details/$name.json"
}
run cnn cnn --model runs/cnn
run vit vit --model runs/vit "${vit_args[@]}"
if [[ -z "$prefix" ]]; then
  run vit_beam vit --model runs/vit --mode beam
  run vit_nucleus vit --model runs/vit --mode nucleus
fi
run blip blip
run git git
run vitgpt2 vitgpt2
