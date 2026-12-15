#!/bin/bash
set -euo pipefail

if [ -d /shared/group-shared ] && [ ! -e /root/group-shared ]; then
  ln -s /shared/group-shared /root/group-shared
fi

REPO="/root/code/github_repos/redimnet2-fork"
PYTHON="/root/miniforge3/envs/redimnet2/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$REPO"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

NNODES="${MLP_WORKER_NUM:-${WORLD_SIZE:-1}}"
NODE_RANK="${MLP_ROLE_INDEX:-${RANK:-0}}"
NPROC="${MLP_WORKER_GPU:-8}"
MASTER_ADDR="${MLP_WORKER_0_HOST:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${MLP_WORKER_0_PORT:-${MASTER_PORT:-29530}}"

cd "$REPO"
exec "$PYTHON" -m torch.distributed.run \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --nproc_per_node="$NPROC" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  "$REPO/tools/varlen_train/train_varlen_ddp.py" \
  --mode e4_stage3 \
  --init-from /root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e3_subc_distill/model_ep3.pt \
  --epochs 2 --steps-per-epoch 1500 --peak-lr 0.0003 --min-lr 0.00001 --warmup-steps 200 --kd-scale 2.5 --bucket-scale 0.85 \
  --out-dir /root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e4_stage3 \
  "$@"
