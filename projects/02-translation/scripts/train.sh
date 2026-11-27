#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
export HF_HUB_DISABLE_XET=1
py="${mt_python:-python}"
if [[ ! -f data/shared.model ]]; then
  "$py" -m mt.data --n "${mt_n:-60000}" --vocab "${mt_vocab:-6000}"
fi
"$py" -m mt.train tuned --n "${mt_tune_n:-6000}" --epochs "${mt_tune_epochs:-2}" --batch 16
for kind in transformer gru; do
  "$py" -m mt.train "$kind" --epochs "${mt_scratch_epochs:-8}" --width "${mt_width:-128}"
done
