#!/bin/bash
set -euo pipefail

if [ -d /shared/group-shared ] && [ ! -e /root/group-shared ]; then
  ln -s /shared/group-shared /root/group-shared
fi

REPO="/root/code/github_repos/redimnet2-fork"
PYTHON="/root/miniforge3/envs/redimnet2/bin/python"
INDEX_DIR="/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index"
INIT_CKPT="${INIT_CKPT:-/root/group-shared/voiceprint/experiments/redimnet2/varlen_v31_p1_stage3/model_ep2.pt}"
OUT_DIR="${OUT_DIR:-/root/group-shared/voiceprint/experiments/redimnet2/varlen_v32_adult_child_lm}"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$REPO"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

for req in \
  "$INDEX_DIR/varlen_index.arrow" \
  "$INDEX_DIR/excluded_dup_classes.json" \
  "$INDEX_DIR/aug_file_lists_v3.json" \
  "$INIT_CKPT"; do
  if [ ! -f "$req" ]; then
    echo "[PREFLIGHT FAIL] Missing $req" >&2
    exit 1
  fi
done

NNODES="${MLP_WORKER_NUM:-${WORLD_SIZE:-1}}"
NODE_RANK="${MLP_ROLE_INDEX:-${RANK:-0}}"
NPROC="${MLP_WORKER_GPU:-8}"
MASTER_ADDR="${MLP_WORKER_0_HOST:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${MLP_WORKER_0_PORT:-${MASTER_PORT:-29542}}"

RESUME_ARGS=()
if [ -f "$OUT_DIR/last_state.pt" ]; then
  echo "[launch_v32_adult_child_lm] Found $OUT_DIR/last_state.pt -> auto-resuming!"
  RESUME_ARGS+=(--resume "$OUT_DIR/last_state.pt")
fi

cd "$REPO"
exec "$PYTHON" -m torch.distributed.run \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --nproc_per_node="$NPROC" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  "$REPO/tools/varlen_train/train_varlen_ddp.py" \
  --mode e4_stage3 \
  --no-bn-freeze \
  --ema-decay 0.9995 \
  --kd-scale 0.0 \
  --allow-no-loo \
  --index-dir "$INDEX_DIR" \
  --aug-file-lists "$INDEX_DIR/aug_file_lists_v3.json" \
  --init-from "$INIT_CKPT" \
  --margin-base 0.35 \
  --lanbuda 0.70 \
  --init-bias -3.80 \
  --bias-no-wd \
  --epochs 3 \
  --steps-per-epoch 2000 \
  --peak-lr 0.00045 \
  --min-lr 0.00001 \
  --warmup-steps 400 \
  --head-lr-mult 2.0 \
  --spk-temp-alpha 0.75 \
  --stage3-long-weight 0.85 \
  --bucket-scale 0.85 \
  --domain-ratios 0.22,0.40,0.12,0.06,0.16,0.04 \
  --save-state-every 500 \
  --out-dir "$OUT_DIR" \
  "${RESUME_ARGS[@]}" \
  "$@"
