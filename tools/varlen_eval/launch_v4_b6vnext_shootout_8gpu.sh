#!/usr/bin/env bash
set -euo pipefail

export OUT_DIR="/root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v4_b6vnext_shootout"
V4_DIR="/root/group-shared/voiceprint/experiments/redimnet2/varlen_v4_candidates"
V32_DIR="/root/group-shared/voiceprint/models/a800_2gpus/redimnet2_varlen_v32"
OFF_PT="/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/official_b6_lm.pt"

exec bash /root/code/github_repos/redimnet2-fork/tools/varlen_eval/launch_v4_full_shootout_8gpu.sh   "v4_b6vnext_ep4=${V4_DIR}/v4_b6vnext_ep4.pt"   "v4_b6vnext_ep4_ema=${V4_DIR}/v4_b6vnext_ep4_ema.pt"   "v4_b6vnext_soup_60ep4_40ep3_exactbn=${V4_DIR}/v4_b6vnext_soup_60ep4_40ep3_exactbn.pt"   "v32_soup_55_30_e1_15_s2=${V32_DIR}/v32_soup_55_30_e1_15_s2.pt"   "official_b6_lm=${OFF_PT}"
