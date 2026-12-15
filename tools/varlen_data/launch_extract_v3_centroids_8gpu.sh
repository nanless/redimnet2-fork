#!/bin/bash
set -euo pipefail

# Safe non-overlapping vePFS symlink (Volcengine Scheme A)
if [ -d /shared/group-shared ] && [ ! -e /root/group-shared ]; then
  ln -s /shared/group-shared /root/group-shared
fi

REPO="/root/code/github_repos/redimnet2-fork"
PYTHON="/root/miniforge3/envs/redimnet2/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$REPO"

NNODES="${MLP_WORKER_NUM:-${WORLD_SIZE:-1}}"
NODE_RANK="${MLP_ROLE_INDEX:-${RANK:-0}}"
NPROC="${MLP_WORKER_GPU:-8}"
MASTER_ADDR="${MLP_WORKER_0_HOST:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${MLP_WORKER_0_PORT:-${MASTER_PORT:-29512}}"

INDEX_DIR="${V3_INDEX_DIR:-/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index}"
BACKBONE_CKPT="${V3_BACKBONE_CKPT:-/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e4_candidates/soup_50_e1_e4.pt}"
BACKBONE_CFG="${V3_BACKBONE_CFG:-/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/lm_config.yaml}"
OUT_PATH="${V3_CENTROIDS_OUT:-$INDEX_DIR/newclass_centroids.pt}"

cd "$REPO"
exec "$PYTHON" -m torch.distributed.run \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --nproc_per_node="$NPROC" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  "$REPO/tools/varlen_data/extract_v3_newclass_centroids.py" \
  --index-dir "$INDEX_DIR" \
  --backbone-ckpt "$BACKBONE_CKPT" \
  --backbone-cfg "$BACKBONE_CFG" \
  --out-path "$OUT_PATH" \
  --max-clips-per-spk 16 \
  --batch-size 64 \
  --num-workers 8 \
  "$@"
