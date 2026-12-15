#!/bin/bash
set -euo pipefail

# Pure-CPU launcher to rebuild the 232-shard base (Phase-0 uint32 + k=2..10 + min-utts=4)
# and merge tier1_public_manifest.parquet + approved elementary Tier-C1 into varlen_v3_index.
# Usage:
#   # After elementary listening audit passes:
#   bash tools/varlen_data/launch_build_v3_unified_index.sh \
#     --elementary-dir /root/group-shared/voiceprint/artifacts/redimnet2/elementary_classroom_v3
#   # Or without elementary (base + Tier-1 public only):
#   bash tools/varlen_data/launch_build_v3_unified_index.sh

if [ -d /shared/group-shared ] && [ ! -e /root/group-shared ]; then
  ln -s /shared/group-shared /root/group-shared
fi

REPO="/root/code/github_repos/redimnet2-fork"
PYTHON="/root/miniforge3/envs/redimnet2/bin/python"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO"

cd "$REPO"
exec "$PYTHON" "$REPO/tools/varlen_data/build_v3_unified_index.py" \
  --rebuild-shards-dir /root/group-shared/voiceprint/annotation_v2_20261125/prod_v13_fast_32gpu_20261209_r3/shards_out \
  --tier1-public-parquet /root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_public/tier1_public_manifest.parquet \
  --out-dir /root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index \
  --min-utts-per-spk 4 \
  --workers 24 \
  "$@"
