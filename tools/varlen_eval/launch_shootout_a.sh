#!/bin/bash
set -euo pipefail
REPO="/root/code/github_repos/redimnet2-fork"
EXP="/root/group-shared/voiceprint/experiments/redimnet2"
CAND="$EXP/varlen_v2_e4_candidates"

# Step 1: 2000-pass multi-duration BN recalibration on E4 ep2
/bin/bash "$REPO/tools/varlen_train/launch_bn_recal.sh" \
  --ckpt "$EXP/varlen_v2_e4_stage3/model_ep2.pt" \
  --out-ckpt "$CAND/e4_ep2_bnrecal.pt" \
  --steps 1000 --bucket-scale 0.85

# Step 2: Full 4-tier evaluation of E4 raw, E4 EMA, and E4 BN-recal
exec /bin/bash "$REPO/tools/varlen_eval/launch_eval_ckpt.sh" \
  --out-dir /root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v2_e4_shootout_a \
  --ckpts \
    e4_ep2="$EXP/varlen_v2_e4_stage3/model_ep2.pt" \
    e4_ep2_ema="$CAND/e4_ep2_ema.pt" \
    e4_ep2_bnrecal="$CAND/e4_ep2_bnrecal.pt" \
  "$@"
