#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=4
runs_repo=${VQA_RUNS_REPO:-manasrpandya/vqa-runs}
mkdir -p runs

python -m pip install -q "transformers==4.57.6" "huggingface-hub>=0.30,<1" pyarrow onnx onnxruntime
python -m pip install -q --no-deps -e ../../packages/labcore -e .
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'

saved() {
  local incl=()
  for pattern in "$@"; do incl+=(--include "$pattern"); done
  hf download "$runs_repo" --repo-type dataset --local-dir runs "${incl[@]}" -q >/dev/null 2>&1 || true
}

save() {
  local incl=()
  for pattern in "$@"; do incl+=(--include "$pattern"); done
  hf upload "$runs_repo" runs . --repo-type dataset "${incl[@]}" --commit-message "save vqa run"
}

if [ ! -f data/test.json ] || [ ! -f data/rephrased.json ]; then
  python -m vqa.data --split eval --workers 16
fi
if [ ! -f data/vizwiz.json ]; then
  python -m vqa.data --split viz
fi
saved head.pt labels.json train.json
if [ ! -s runs/head.pt ] || [ ! -s runs/labels.json ] || [ ! -s runs/train.json ]; then
  if [ ! -f data/train.json ] || [ ! -f data/dev.json ]; then
    python -m vqa.data --split train --workers 16
  fi
  python -m vqa.train --features --splits train dev test --bs 32
  python -m vqa.train --fit
  save head.pt labels.json train.json
fi
python -m vqa.export
save onnx/export.json

for m in prior clip vilt blip smol; do
  saved "$m.json" "$m-preds.json"
  if [ "$m" = prior ] && [ ! -f data/train.json ]; then
    python -m vqa.data --split train --workers 16
  fi
  bs=8
  [ "$m" != smol ] || bs=4
  for split in test vizwiz rephrased; do
    python -m vqa.evaluate "$m" --bs "$bs" --splits "$split"
    save "$m.json" "$m-preds.json"
  done
done

saved q8/head.pt q8/labels.json q8/train.json
if [ ! -s runs/q8/head.pt ] || [ ! -s runs/q8/labels.json ] || [ ! -s runs/q8/train.json ]; then
  CUDA_VISIBLE_DEVICES="" python -m vqa.train --out runs/q8 --encoder q8 --bs 16 --splits train dev
  save q8/head.pt q8/labels.json q8/train.json
fi
python -m vqa.export --run runs/q8 --encoder q8 --dest runs/q8/onnx --upload
saved quantized-transfer.json quantized.json
if [ ! -s runs/quantized-transfer.json ]; then
  CUDA_VISIBLE_DEVICES="" python -m vqa.quantized
  mv runs/quantized.json runs/quantized-transfer.json
  save quantized-transfer.json
fi
CUDA_VISIBLE_DEVICES="" python -m vqa.quantized --exported runs/q8/onnx
save quantized.json q8/onnx/export.json
