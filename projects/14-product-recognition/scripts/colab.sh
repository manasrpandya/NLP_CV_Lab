#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} != --locked ]]; then
  lock=${PRODUCT_COLAB_LOCK:-/home/pandya/Downloads/nlp_cv_lab_orch/locks/colab.lock}
  exec flock -w 7200 "$lock" "$0" --locked
fi

cd "$(dirname "$0")/../../.."
project=projects/14-product-recognition
session=product14
hub=${PRODUCT_RUNS_REPO:-manasrpandya/product-runs}
tmp=$(mktemp -d)
mkdir -p "$project/runs"
trap 'rm -rf "$tmp"' EXIT
tar -czf "$tmp/src.tgz" packages/labcore/src "$project/src"
colab new -s "$session" --gpu T4
trap 'colab stop -s "$session"; rm -rf "$tmp"' EXIT
colab upload -s "$session" "$tmp/src.tgz" /tmp/product14-src.tgz

colab exec -s "$session" --timeout 300 <<'PY'
import subprocess
import tarfile
from pathlib import Path

base = Path("/content/product14")
(base / "runs").mkdir(parents=True, exist_ok=True)
with tarfile.open("/tmp/product14-src.tgz") as tar:
    tar.extractall(base, filter="data")
subprocess.run([
    "python", "-m", "pip", "install", "-q",
    "transformers==4.57.6", "huggingface-hub==0.36.2", "sacrebleu", "pyarrow",
], check=True)
PY

for stage in clip probe mobile title reference; do
  path="$project/runs/$stage.pt"
  if [[ ! -s "$path" ]]; then
    hf download "$hub" "$stage.pt" --repo-type dataset --local-dir "$project/runs" -q >/dev/null || true
  fi
  if [[ -s "$path" ]]; then
    colab upload -s "$session" "$path" "/content/product14/runs/$stage.pt"
    continue
  fi

  mod=recognise
  if [[ $stage == title || $stage == reference ]]; then mod=language; fi
  colab exec -s "$session" <<PY
import os
import subprocess
from pathlib import Path

base = Path("/content/product14")
env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
           PYTHONPATH=f"{base}/$project/src:{base}/packages/labcore/src")
with (base / "$stage.log").open("w") as log:
    subprocess.Popen(["bash", "-c", "python -m prod.$mod $stage; echo \$? > $stage.exit"],
                     cwd=base, env=env, stdout=log, stderr=log)
PY

  trap 'colab stop -s "$session"; rm -rf "$tmp"' EXIT
  for ((check=0; check<240; check++)); do
    state=$(colab exec -s "$session" <<PY
from pathlib import Path
p = Path("/content/product14/$stage.exit")
print(p.read_text().strip() if p.exists() else "running")
PY
)
    [[ $state != running ]] && break
    sleep 15
  done
  if [[ $state != 0 ]]; then
    colab download -s "$session" "/content/product14/$stage.log" "$tmp/$stage.log" || true
    tail -40 "$tmp/$stage.log" >&2 || true
    exit 1
  fi
  colab download -s "$session" "/content/product14/runs/$stage.pt" "$path.tmp"
  mv "$path.tmp" "$path"
  hf upload "$hub" "$path" "$stage.pt" --repo-type dataset
done
