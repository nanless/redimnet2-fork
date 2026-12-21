#!/usr/bin/env bash
# Volcengine 8xA800 Launcher for V4 Offline Data Prep:
#   Stage A: Offline FireRedVAD + RMS/SNR over all 2.588M Domains 3 & 4 clips (incl. >30s CN-Celeb1)
#   Stage B: Unified v32_soup_55_30_e1_15_s2 153k-class global acoustic dedup & zero-leak audit
#
# Recommended Volcengine Custom / PyTorch DDP command (1x8 A800-80GB):
#   bash /root/code/github_repos/redimnet2-fork/tools/varlen_data/launch_v4_data_prep_8gpu.sh all
set -euo pipefail

if [ -d /shared/group-shared ] && [ ! -e /root/group-shared ]; then
    ln -s /shared/group-shared /root/group-shared
fi

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="/root/code/github_repos/redimnet2-fork"

STAGE="${1:-all}"
REPO_DIR="/root/code/github_repos/redimnet2-fork"
OUT_DIR="${OUT_DIR:-/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v4_prep_8gpu_v2}"
NPROC="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29644}"

# FireRedVAD pydeps uses Python 3.10 (_kaldi_native_fbank.cpython-310); fallback to active python3 if absent
PY310_BIN="/root/miniforge3/envs/avtse-data-engine/bin/python"
PY311_BIN="/root/miniforge3/envs/redimnet2/bin/python"
if [[ -x "${PY310_BIN}" ]]; then
    PYTHON_VAD="${PY310_BIN}"
else
    PYTHON_VAD="$(command -v python3)"
fi
if [[ -x "${PY311_BIN}" ]]; then
    PYTHON_DEDUP="${PY311_BIN}"
else
    PYTHON_DEDUP="$(command -v python3)"
fi

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NCCL_DEBUG=WARN

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}/logs"

if [[ "${STAGE}" == "vad" || "${STAGE}" == "all" ]]; then
    echo "[launch_v4_data_prep] Running Stage A: 8xA800 Offline FireRedVAD on Domains 3 & 4 ..."
    "${PYTHON_VAD}" -m torch.distributed.run \
        --nproc_per_node="${NPROC}" \
        --master_port="${MASTER_PORT}" \
        tools/varlen_data/run_v4_vad_and_dedup_8gpu.py \
        --stage vad \
        --vad-backend fireredvad \
        --out-dir "${OUT_DIR}" \
        2>&1 | tee "${OUT_DIR}/logs/stage_a_vad.log"
fi

if [[ "${STAGE}" == "dedup" || "${STAGE}" == "all" ]]; then
    echo "[launch_v4_data_prep] Running Stage B: 8xA800 Unified V3.2 153k-Class Acoustic Dedup ..."
    "${PYTHON_DEDUP}" -m torch.distributed.run \
        --nproc_per_node="${NPROC}" \
        --master_port="$((MASTER_PORT + 1))" \
        tools/varlen_data/run_v4_vad_and_dedup_8gpu.py \
        --stage dedup \
        --max-clips-per-spk 16 \
        --out-dir "${OUT_DIR}" \
        2>&1 | tee "${OUT_DIR}/logs/stage_b_dedup.log"
fi

echo "[launch_v4_data_prep] ALL REQUESTED STAGES COMPLETE -> ${OUT_DIR}"
