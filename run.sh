#!/usr/bin/env bash
# Sync this repo to the GPU box and run a kernel (or all of them) there.
#
# The GPU box is reached through the `torre` ssh alias. We rsync the source up,
# run on the remote GPU, then rsync results/ back down so the JSON + charts are
# committed from the local checkout. No credentials live in this script — it
# relies on the local ssh config alias.
set -euo pipefail

REMOTE=torre
REMOTE_DIR='~/learning-triton'
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

target="${1:-all}"

# preflight: is the GPU box reachable?
if ! ssh -o ConnectTimeout=5 -o BatchMode=yes "$REMOTE" 'true' 2>/dev/null; then
  echo "ERROR: cannot reach '$REMOTE' over ssh."
  echo "       Make sure the GPU box is awake and its WSL2 ssh daemon is running."
  exit 1
fi

echo ">> syncing source to $REMOTE:$REMOTE_DIR"
rsync -az --delete \
  --exclude '.git' --exclude '__pycache__' --exclude 'results/charts' \
  "$HERE/" "$REMOTE:$REMOTE_DIR/"

run_remote() { ssh "$REMOTE" "cd $REMOTE_DIR && python $1"; }

if [[ "$target" == "all" ]]; then
  run_remote common/env_report.py
  for k in kernels/01_vector_add.py kernels/02_fused_softmax.py \
           kernels/03_matmul.py kernels/04_fused_attention.py; do
    echo ">> running $k"
    run_remote "$k"
  done
  echo ">> generating charts"
  run_remote scripts/make_charts.py
else
  # accept a bare name (01_vector_add) or a full path
  [[ "$target" == kernels/* ]] || target="kernels/${target}.py"
  echo ">> running $target"
  run_remote "$target"
fi

echo ">> pulling results back"
rsync -az "$REMOTE:$REMOTE_DIR/results/" "$HERE/results/"
echo ">> done. results in $HERE/results/"
