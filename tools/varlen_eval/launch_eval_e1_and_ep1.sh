#!/bin/bash
set -euo pipefail
exec /bin/bash /root/code/github_repos/redimnet2-fork/tools/varlen_eval/launch_eval_ckpt.sh \
  --out-dir /root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v2_e1_and_ep1 \
  --ckpts \
    e1_r2_ep2=/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e1_clean5s_r2/model_ep2.pt \
    e2_r2_ep1=/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e2_varlen_r2/model_ep1.pt \
    e3_ep1=/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e3_subc_distill/model_ep1.pt \
  "$@"
