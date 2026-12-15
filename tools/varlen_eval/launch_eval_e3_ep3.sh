#!/bin/bash
set -euo pipefail
exec /bin/bash /root/code/github_repos/redimnet2-fork/tools/varlen_eval/launch_eval_ckpt.sh \
  --out-dir /root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v2_e3_ep3 \
  --ckpts \
    e3_ep3=/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e3_subc_distill/model_ep3.pt \
  "$@"
