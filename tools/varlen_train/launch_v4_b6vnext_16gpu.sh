#!/bin/bash
set -euo pipefail

# Volcengine 16xA800 (2x8 DDP) Production Launcher for V4 B6-vNext
# Integrates ALL Route 2A + Route 3 V4 fixes:
#   - A-P0-1/2/3/4, A-P1-1/2/3: aug_file_lists_v4.json (60k 1:1:1 RIR + real/farfield RIR),
#     long-clip RTC-50%/overlap/AEC augs, Elem C1 purified (19,400 clips/703 kids + RTTM VAD),
#     2.70M Dom 3/4 FireRedVAD + RMS/SNR, 1,985 dup-PCM purged, 192k ASR hallucination masked,
#     unified V3.2 + soup50 154k-class acoustic dedup & 11-eval zero-leakage
#   - B-P0-1/2/3/4, B-P1-1, B-P2-2: B6-vNext (gated CMN, fixed mel grid, zero-init freq pos enc,
#     stride-adaptive local TCM), purged 218k speed-perturb ghost subcenters + K=2 LSE Soft-SubCenter,
#     Domain GRL + Domain-Mean Orthogonalization (Vox1-B), analytical equilibrium init_bias,
#     margin ramp 0.25->0.35 + v4_bucket duration margin, split grad clip (8.0/12.0), SyncBN 1D,
#     grad_accum=2, ema_v4 (0.9975 + direct BN buffer copy), all-reduced train_metrics.jsonl

if [ -d /shared/group-shared ] && [ ! -e /root/group-shared ]; then
  ln -s /shared/group-shared /root/group-shared
fi

REPO="/root/code/github_repos/redimnet2-fork"
PYTHON="/root/miniforge3/envs/redimnet2/bin/python"
INDEX_DIR="${INDEX_DIR:-/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index}"
V4_CLEAN_DIR="${V4_CLEAN_DIR:-/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v4_clean}"
V4_PREP_DIR="${V4_PREP_DIR:-/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v4_prep_8gpu_v2}"
INIT_CKPT="${INIT_CKPT:-/root/group-shared/voiceprint/experiments/redimnet2/varlen_v32_adult_child_lm/model_ep3.pt}"
OUT_DIR="${OUT_DIR:-/root/group-shared/voiceprint/experiments/redimnet2/varlen_v4_b6vnext_192d}"
EMBED_DIM="${EMBED_DIM:-192}"
SUB_K="${SUB_K:-2}"
LOSS_TYPE="${LOSS_TYPE:-sphereface2}"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$REPO"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

for req in   "$INDEX_DIR/varlen_index.arrow"   "$INDEX_DIR/excluded_dup_classes_v4.json"   "$INDEX_DIR/aug_file_lists_v4.json"   "$V4_CLEAN_DIR/elem_c1_purified_v4.parquet"   "$V4_CLEAN_DIR/dup_pcm_excluded_rows_v4.npy"   "$V4_CLEAN_DIR/asr_hallucination_rows_v4.npy"   "$V4_PREP_DIR/dom34_fireredvad_v4.parquet"   "$V4_PREP_DIR/excluded_dup_classes_v4_v32space.json"   "$INIT_CKPT"; do
  if [ ! -f "$req" ]; then
    echo "[PREFLIGHT FAIL] Missing $req" >&2
    exit 1
  fi
done

NNODES="${MLP_WORKER_NUM:-${WORLD_SIZE:-1}}"
NODE_RANK="${MLP_ROLE_INDEX:-${RANK:-0}}"
NPROC="${MLP_WORKER_GPU:-8}"
MASTER_ADDR="${MLP_WORKER_0_HOST:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${MLP_WORKER_0_PORT:-${MASTER_PORT:-29546}}"

RESUME_ARGS=()
if [ -f "$OUT_DIR/last_state.pt" ]; then
  echo "[launch_v4_b6vnext] Found $OUT_DIR/last_state.pt -> auto-resuming!"
  RESUME_ARGS+=(--resume "$OUT_DIR/last_state.pt")
fi

cd "$REPO"
exec "$PYTHON" -m torch.distributed.run   --nnodes="$NNODES"   --node_rank="$NODE_RANK"   --nproc_per_node="$NPROC"   --master_addr="$MASTER_ADDR"   --master_port="$MASTER_PORT"   "$REPO/tools/varlen_train/train_varlen_ddp.py"   --mode e4_stage3   --arch b6_vnext   --embed-dim "$EMBED_DIM"   --gated-cmn   --cmn-half-frames 40.0   --fix-mel-grid   --use-freq-pos-enc   --adaptive-tcm   --loss-type "$LOSS_TYPE"   --sub-k "$SUB_K"   --subcenter-pool lse   --subcenter-tau 0.10   --subcenter-div-weight 0.05   --purge-speed-perturb-subcenters   --auto-init-bias   --margin-start 0.25   --margin-base 0.35   --margin-ramp-frac 0.20   --duration-margin-mode v4_bucket   --domain-adv-weight 0.05   --domain-ortho-weight 1.5   --clip-backbone 8.0   --clip-head 12.0   --sync-bn 1d   --grad-accum-steps 2   --no-bn-freeze   --ema-v4   --ema-decay 0.9975   --enable-v3-augs   --enable-v4-augs   --v4-clean-dir "$V4_CLEAN_DIR"   --v4-prep-dir "$V4_PREP_DIR"   --enable-spec-aug   --kd-scale 0.0   --allow-no-loo   --index-dir "$INDEX_DIR"   --aug-file-lists "$INDEX_DIR/aug_file_lists_v4.json"   --init-from "$INIT_CKPT"   --lanbuda 0.70   --bias-no-wd   --epochs 4   --steps-per-epoch 2000   --peak-lr 0.00040   --min-lr 0.00001   --warmup-steps 400   --head-lr-mult 2.0   --spk-temp-alpha 0.75   --stage3-long-weight 0.75   --bucket-scale 0.85   --domain-ratios 0.22,0.38,0.12,0.08,0.15,0.05   --save-state-every 500   --out-dir "$OUT_DIR"   "${RESUME_ARGS[@]}"   "$@"
