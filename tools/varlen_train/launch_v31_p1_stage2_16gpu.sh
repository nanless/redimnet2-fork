#!/bin/bash
set -euo pipefail

if [ -d /shared/group-shared ] && [ ! -e /root/group-shared ]; then
  ln -s /shared/group-shared /root/group-shared
fi

REPO="/root/code/github_repos/redimnet2-fork"
PYTHON="/root/miniforge3/envs/redimnet2/bin/python"
INDEX_DIR="/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index"
OUT_DIR="${OUT_DIR:-/root/group-shared/voiceprint/experiments/redimnet2/varlen_v31_p1_stage2}"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$REPO"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Strict preflight: index + newclass_centroids + excluded_dup_classes + v3 shared aug lists must exist
for req in \
  "$INDEX_DIR/varlen_index.arrow" \
  "$INDEX_DIR/newclass_centroids.pt" \
  "$INDEX_DIR/excluded_dup_classes.json" \
  "$INDEX_DIR/aug_file_lists_v3.json"; do
  if [ ! -f "$req" ]; then
    echo "[PREFLIGHT FAIL] Missing $req" >&2
    exit 1
  fi
done

NNODES="${MLP_WORKER_NUM:-${WORLD_SIZE:-1}}"
NODE_RANK="${MLP_ROLE_INDEX:-${RANK:-0}}"
NPROC="${MLP_WORKER_GPU:-8}"
MASTER_ADDR="${MLP_WORKER_0_HOST:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${MLP_WORKER_0_PORT:-${MASTER_PORT:-29537}}"

RESUME_ARGS=()
if [ -f "$OUT_DIR/last_state.pt" ]; then
  echo "[launch_v31_p1_stage2] Found $OUT_DIR/last_state.pt -> auto-resuming!"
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
  --mode e3_distill \
  --enable-ema-distill \
  --ema-decay 0.999 \
  --kd-scale 2.5 \
  --allow-no-loo \
  --index-dir "$INDEX_DIR" \
  --newclass-centroids "$INDEX_DIR/newclass_centroids.pt" \
  --aug-file-lists "$INDEX_DIR/aug_file_lists_v3.json" \
  --init-from /root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e4_candidates/soup_50_e1_e4.pt \
  --epochs 4 \
  --steps-per-epoch 4000 \
  --peak-lr 0.0005 \
  --min-lr 0.00003 \
  --warmup-steps 800 \
  --head-lr-mult 8.0 \
  --base-head-lr-mult 2.0 \
  --head-target-norm 0.355 \
  --center-gamma 0.85 \
  --new-subcenter-perturb 0.15 \
  --lanbuda 0.50 \
  --init-bias -2.50 \
  --bias-no-wd \
  --spk-temp-alpha 0.75 \
  --bucket-scale 0.85 \
  --enable-v3-augs \
  --enable-spec-aug \
  --domain-ratios 0.13,0.36,0.09,0.13,0.24,0.05 \
  --save-state-every 500 \
  --out-dir "$OUT_DIR" \
  "${RESUME_ARGS[@]}" \
  "$@"
