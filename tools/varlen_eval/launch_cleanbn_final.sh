#!/bin/bash
set -euo pipefail
REPO="/root/code/github_repos/redimnet2-fork"
EXP="/root/group-shared/voiceprint/experiments/redimnet2"
CAND="$EXP/varlen_v2_e4_candidates"

# 1. Clean real-speech multi-duration BN recalibration (1000 forward passes, ~3 min each)
/bin/bash "$REPO/tools/varlen_train/launch_bn_recal.sh" \
  --ckpt "$CAND/soup_50_e1_e4.pt" \
  --out-ckpt "$CAND/soup_50_e1_e4_cleanbn.pt" \
  --steps 500 --bucket-scale 0.85 --clean-bn

/bin/bash "$REPO/tools/varlen_train/launch_bn_recal.sh" \
  --ckpt "$EXP/varlen_v2_e4_stage3/model_ep2.pt" \
  --out-ckpt "$CAND/e4_ep2_cleanbn.pt" \
  --steps 500 --bucket-scale 0.85 --clean-bn

# 2. Full 4-tier evaluation of the 3 clean-BN champion candidates
exec /bin/bash "$REPO/tools/varlen_eval/launch_eval_ckpt.sh" \
  --out-dir /root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v2_cleanbn_champion \
  --ckpts \
    soup_50_e1_e4_raw="$CAND/soup_50_e1_e4.pt" \
    soup_50_e1_e4_cleanbn="$CAND/soup_50_e1_e4_cleanbn.pt" \
    e4_ep2_cleanbn="$CAND/e4_ep2_cleanbn.pt" \
  "$@"
