#!/bin/bash
set -euo pipefail
REPO="/root/code/github_repos/redimnet2-fork"
EXP="/root/group-shared/voiceprint/experiments/redimnet2"
CAND="$EXP/varlen_v2_e4_candidates"

# Step 1: 2000-pass multi-duration BN recalibration on both Model Soups
/bin/bash "$REPO/tools/varlen_train/launch_bn_recal.sh" \
  --ckpt "$CAND/soup_50_e1_e4.pt" \
  --out-ckpt "$CAND/soup_50_e1_e4_bnrecal.pt" \
  --steps 1000 --bucket-scale 0.85

/bin/bash "$REPO/tools/varlen_train/launch_bn_recal.sh" \
  --ckpt "$CAND/soup_35_e1_65_e4.pt" \
  --out-ckpt "$CAND/soup_35_e1_65_e4_bnrecal.pt" \
  --steps 1000 --bucket-scale 0.85

# Step 2: Full 4-tier evaluation of both recalibrated Model Soups
exec /bin/bash "$REPO/tools/varlen_eval/launch_eval_ckpt.sh" \
  --out-dir /root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v2_e4_shootout_b \
  --ckpts \
    soup_50_e1_e4_bnrecal="$CAND/soup_50_e1_e4_bnrecal.pt" \
    soup_35_e1_65_e4_bnrecal="$CAND/soup_35_e1_65_e4_bnrecal.pt" \
  "$@"
