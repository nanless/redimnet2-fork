#!/usr/bin/env bash
# Volcengine 1x8 A800 Unified V4 Full Evaluation Launcher:
#   1. Upgraded 5-Tier VarLen Eval (with fixed physical -15dB whisper, nf_0928_clean, 50kids_clean, 3DSpk 3.5s)
#   2. Zero-Leak Elem-CrossLesson-v2 (Tracks A-G incl. Track D overlap, Track E echo-mix, Track F same-household parent/echo)
#   3. 5-Mode Calibration & Duration-Conditioned Calibration shootout
set -euo pipefail

if [ -d /shared/group-shared ] && [ ! -e /root/group-shared ]; then
  ln -s /shared/group-shared /root/group-shared
fi

REPO="/root/code/github_repos/redimnet2-fork"
PYTHON="/root/miniforge3/envs/redimnet2/bin/python"
OUT_DIR="${OUT_DIR:-/root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v4_shootout}"
LEDGER="${LEDGER:-/root/group-shared/voiceprint/artifacts/redimnet2/varlen_eval_ledger.jsonl}"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$REPO"

NNODES="${MLP_WORKER_NUM:-${WORLD_SIZE:-1}}"
NODE_RANK="${MLP_ROLE_INDEX:-${RANK:-0}}"
NPROC="${MLP_WORKER_GPU:-8}"
MASTER_ADDR="${MLP_WORKER_0_HOST:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${MLP_WORKER_0_PORT:-${MASTER_PORT:-29558}}"

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 name1=path1 [name2=path2 ...]" >&2
  exit 1
fi

cd "$REPO"
mkdir -p "$OUT_DIR"

echo "=== [1/2] Running Upgraded Full 5-Tier VarLen Eval on ${NPROC} GPUs ==="
"$PYTHON" -m torch.distributed.run   --nnodes="$NNODES"   --node_rank="$NODE_RANK"   --nproc_per_node="$NPROC"   --master_addr="$MASTER_ADDR"   --master_port="$MASTER_PORT"   "$REPO/tools/varlen_eval/run_e0_four_tier_eval.py"   --out-dir "$OUT_DIR"   --ledger-path "$LEDGER"   --ckpts "$@"

if [ "${NODE_RANK}" = "0" ]; then
  echo "=== [2/2] Running Zero-Leak Elem-CrossLesson-v2 Eval (Tracks A-G) ==="
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" "$REPO/tools/varlen_eval/build_elem_crosslesson_v2.py"     --eval-only     --eval-out "$OUT_DIR/elem_crosslesson_v2_results.json"     --eval-ckpts "$@"
fi
echo "=== V4 FULL SHOOTOUT COMPLETE -> $OUT_DIR ==="
