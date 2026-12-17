#!/usr/bin/env python3
"""V4 Model Soup builder with exact Gaussian mixture BN variance enabled by default."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.varlen_train.make_model_soup import (  # noqa: E402,F401
    load_backbone_sd,
    main as _main,
    merge_state_dicts_exact_bn,
)

if __name__ == "__main__":
    _main(default_exact_bn_var=True)
