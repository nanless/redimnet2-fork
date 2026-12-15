#!/bin/bash
set -euo pipefail

if [ -d /shared/group-shared ] && [ ! -e /root/group-shared ]; then
  ln -s /shared/group-shared /root/group-shared
fi

REPO="/root/code/github_repos/redimnet2-fork"
PYTHON="/root/miniforge3/envs/redimnet2/bin/python"
S2_DIR="/root/group-shared/voiceprint/experiments/redimnet2/varlen_v3_p1_stage2"
S3_DIR="/root/group-shared/voiceprint/experiments/redimnet2/varlen_v3_p1_stage3"
OUT_DIR="${OUT_DIR:-/root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v3_p1}"
LEDGER="${LEDGER:-/root/group-shared/voiceprint/artifacts/redimnet2/varlen_eval_ledger.jsonl}"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$REPO"

CKPT_ARGS=()
if [ "$#" -gt 0 ]; then
  CKPT_ARGS=("$@")
else
  # Auto-discover available V3 P1 checkpoints + V2 champion reference
  CKPT_ARGS=(--ckpts "v2_soup50=/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e4_candidates/soup_50_e1_e4.pt")
  for ep in 1 2 3 4; do
    if [ -f "$S2_DIR/model_ep${ep}.pt" ]; then
      CKPT_ARGS+=("v3_p1_s2_ep${ep}=$S2_DIR/model_ep${ep}.pt")
    fi
  done
  for ep in 1 2; do
    if [ -f "$S3_DIR/model_ep${ep}.pt" ]; then
      CKPT_ARGS+=("v3_p1_s3_ep${ep}=$S3_DIR/model_ep${ep}.pt")
    fi
  done
fi

NNODES="${MLP_WORKER_NUM:-${WORLD_SIZE:-1}}"
NODE_RANK="${MLP_ROLE_INDEX:-${RANK:-0}}"
NPROC="${MLP_WORKER_GPU:-8}"
MASTER_ADDR="${MLP_WORKER_0_HOST:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${MLP_WORKER_0_PORT:-${MASTER_PORT:-29537}}"

cd "$REPO"
EXTRA_ARGS=()
if [ -n "${CALIBRATOR:-}" ]; then
  EXTRA_ARGS+=(--calibrator "$CALIBRATOR")
fi

exec "$PYTHON" -m torch.distributed.run \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --nproc_per_node="$NPROC" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  "$REPO/tools/varlen_eval/run_e0_four_tier_eval.py" \
  --out-dir "$OUT_DIR" \
  --ledger-path "$LEDGER" \
  "${EXTRA_ARGS[@]}" \
  "${CKPT_ARGS[@]}"
