#!/bin/bash
set -euo pipefail

if [ -d /shared/group-shared ] && [ ! -e /root/group-shared ]; then
  ln -s /shared/group-shared /root/group-shared
fi

REPO="/root/code/github_repos/redimnet2-fork"
PYTHON="/root/miniforge3/envs/redimnet2/bin/python"
CAND_DIR="/root/group-shared/voiceprint/experiments/redimnet2/varlen_v31_candidates"
OUT_DIR="${OUT_DIR:-/root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v31_s3_shootout}"
LEDGER="${LEDGER:-/root/group-shared/voiceprint/artifacts/redimnet2/varlen_eval_ledger.jsonl}"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$REPO"

NNODES="${MLP_WORKER_NUM:-${WORLD_SIZE:-1}}"
NODE_RANK="${MLP_ROLE_INDEX:-${RANK:-0}}"
NPROC="${MLP_WORKER_GPU:-8}"
MASTER_ADDR="${MLP_WORKER_0_HOST:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${MLP_WORKER_0_PORT:-${MASTER_PORT:-29541}}"

cd "$REPO"
exec "$PYTHON" -m torch.distributed.run \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --nproc_per_node="$NPROC" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  "$REPO/tools/varlen_eval/run_e0_four_tier_eval.py" \
  --out-dir "$OUT_DIR" \
  --ledger-path "$LEDGER" \
  --ckpts \
    "v31_s3_ep2=$CAND_DIR/v31_s3_ep2.pt" \
    "v31_s3_ep2_ema=$CAND_DIR/v31_s3_ep2_ema.pt" \
    "v31_soup_75_s3_25_e1r2=$CAND_DIR/v31_soup_75_s3_25_e1r2.pt" \
    "v31_soup_65_s3_35_e1r2=$CAND_DIR/v31_soup_65_s3_35_e1r2.pt" \
  "$@"
