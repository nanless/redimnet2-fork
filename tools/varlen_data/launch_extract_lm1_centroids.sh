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
MASTER_PORT="${MLP_WORKER_0_PORT:-${MASTER_PORT:-29510}}"

cd "$REPO"
exec "$PYTHON" -m torch.distributed.run \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --nproc_per_node="$NPROC" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  "$REPO/tools/varlen_data/extract_lm1_loo_centroids.py" \
  --index-dir /root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index \
  --out-dir /root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/lm1_loo_centroids \
  --max-clips-per-spk 60 \
  --batch-size 64 \
  --num-workers 8 \
  "$@"
