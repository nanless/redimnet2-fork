#!/bin/bash
set -euo pipefail

# Safe non-overlapping vePFS symlink (Volcengine Scheme A)
if [ -d /shared/group-shared ] && [ ! -e /root/group-shared ]; then
  ln -s /shared/group-shared /root/group-shared
fi

REPO="/root/code/github_repos/redimnet2-fork"
# vp-annotator is the verified Volcengine 8x/16xA800 env with torch 2.10+cu128,
# transformers 4.57, onnxruntime-gpu 1.23 (CUDAExecutionProvider), pyarrow, soundfile, scipy.
PYTHON="/root/miniforge3/envs/vp-annotator/bin/python"
OUT_DIR="/root/group-shared/voiceprint/artifacts/redimnet2/elementary_classroom_v3"
MODEL_DIR="$OUT_DIR/models"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$REPO:/root/code/github_repos/AntSpeaker-fork:/root/code/gitlab_repos/speaker_diarize_infer"

# Strict preflight: verify vePFS-local assets exist and are NOT broken symlinks (e.g. /aispeech-cfs)
for req in \
  "$PYTHON" \
  "$OUT_DIR/stage1_manifest.parquet" \
  "/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e4_candidates/soup_50_e1_e4.pt" \
  "/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/lm_config.yaml" \
  "$MODEL_DIR/mect_b2_fs84_cn.pt" \
  "$MODEL_DIR/conformer_vad_noncausal_12m.sim.onnx" \
  "$MODEL_DIR/conformer_vad_noncausal.toml" \
  "$MODEL_DIR/wav2vec2-large-robust-24-ft-age-gender/model.safetensors"; do
  if [ ! -f "$req" ]; then
    echo "[PREFLIGHT FAIL] Missing required vePFS file: $req" >&2
    exit 1
  fi
  real="$(readlink -f "$req")"
  case "$real" in
    /aispeech-cfs/*)
      echo "[PREFLIGHT FAIL] Asset resolves to unmounted /aispeech-cfs: $req -> $real" >&2
      exit 1
      ;;
  esac
done

NNODES="${MLP_WORKER_NUM:-${WORLD_SIZE:-1}}"
NODE_RANK="${MLP_ROLE_INDEX:-${RANK:-0}}"
NPROC="${MLP_WORKER_GPU:-8}"
MASTER_ADDR="${MLP_WORKER_0_HOST:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${MLP_WORKER_0_PORT:-${MASTER_PORT:-29518}}"

echo "[launch_volc_elementary_mine_8gpu] NNODES=$NNODES NODE_RANK=$NODE_RANK NPROC=$NPROC MASTER=$MASTER_ADDR:$MASTER_PORT"

cd "$REPO"
"$PYTHON" -m torch.distributed.run \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --nproc_per_node="$NPROC" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  "$REPO/tools/varlen_data/mine_elementary_classroom.py" \
  stage2_gpu_score \
  --out-dir "$OUT_DIR" \
  --ag-batch-size 16 \
  --sv-batch-size 16 \
  --log-every 1000 \
  "$@"

# Automatically build the 350-clip listening audit HTML on node 0 once stage2 finishes
if [ "$NODE_RANK" = "0" ]; then
  echo "[launch_volc_elementary_mine_8gpu] Building 350-clip listening audit demo..."
  CUDA_VISIBLE_DEVICES="" "$PYTHON" \
    "$REPO/tools/varlen_data/mine_elementary_classroom.py" \
    stage3_build_listening_demo \
    --out-dir "$OUT_DIR" \
    --n-c1 200 \
    --n-c2 100 \
    --n-drop 50
fi
