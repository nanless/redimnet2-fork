#!/usr/bin/env python3
"""Zero-cost WiSE-FT Model Soup (theta = (1-alpha)*LM1 + alpha*FT) with mandatory
78-layer mixed-duration unpadded BN running-stat recalibration.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import yaml

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from redimnet2.redimnet2 import ReDimNet2Wrap
from tools.varlen_train.dataset_varlen import VarLenArrowIndex


def extract_backbone_sd(path: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    sd = {k.replace("backbone.", "", 1): v for k, v in raw.items() if k.startswith("backbone.")}
    return sd if sd else raw


def interpolate_backbones(sd_a: dict[str, torch.Tensor], sd_b: dict[str, torch.Tensor], alpha: float) -> dict[str, torch.Tensor]:
    out = {}
    for k, va in sd_a.items():
        vb = sd_b[k]
        if va.is_floating_point():
            out[k] = ((1.0 - alpha) * va.float() + alpha * vb.float()).to(va.dtype)
        else:
            out[k] = va.clone()
    return out


@torch.no_grad()
def recalibrate_bn_mixed_unpadded(
    model: ReDimNet2Wrap,
    arrow_path: Path,
    device: torch.device,
    num_batches: int = 400,
    batch_size: int = 32,
    seed: int = 20261214,
) -> None:
    """Recalibrate all 78 BN layers over exact unpadded length-bucketed batches
    (50% short 0.5-2.0s + 50% long 3.0-6.0s) so Var_within + Var_between are captured cleanly.
    """
    idx = VarLenArrowIndex(arrow_path)
    tier_s_rows = np.nonzero(idx.valid_mask & (idx.tier == 1) & (idx.dur_ms >= 2000))[0]
    path_col = idx.table["audio_path"]
    rng = random.Random(seed)

    # Reset all BN running stats to cumulative exact mean/var (momentum=None)
    saved_mom = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            saved_mom[name] = mod.momentum
            mod.reset_running_stats()
            mod.momentum = None
            mod.train()

    model.to(device)
    durations = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]
    for b in range(num_batches):
        dur_s = durations[b % len(durations)]
        req = int(round(dur_s * 16000))
        wavs = []
        tries = 0
        while len(wavs) < batch_size and tries < batch_size * 4:
            tries += 1
            r = int(tier_s_rows[rng.randrange(len(tier_s_rows))])
            p = path_col[r].as_py()
            try:
                w, sr = sf.read(p, dtype="float32", always_2d=False)
                if w.ndim > 1:
                    w = w.mean(axis=-1)
                if sr == 16000 and len(w) >= req:
                    off = rng.randint(0, len(w) - req)
                    wavs.append(w[off : off + req])
            except Exception:
                continue
        if len(wavs) < 2:
            continue
        x = torch.from_numpy(np.stack(wavs, axis=0)).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = model(x)  # unpadded exact length -> zero padding contamination

    for name, mod in model.named_modules():
        if name in saved_mom:
            mod.momentum = saved_mom[name]
    model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm1-ckpt", type=Path, required=True)
    ap.add_argument("--ft-ckpt", type=Path, required=True)
    ap.add_argument("--cfg", type=Path, required=True)
    ap.add_argument("--arrow-index", type=Path, default=Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/varlen_index.arrow"))
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--recal-batches", type=int, default=400)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sd_a = extract_backbone_sd(args.lm1_ckpt)
    sd_b = extract_backbone_sd(args.ft_ckpt)
    sd_soup = interpolate_backbones(sd_a, sd_b, alpha=args.alpha)

    model = ReDimNet2Wrap(**cfg["model_args"])
    res = model.load_state_dict(sd_soup, strict=True)
    assert not res.missing_keys and not res.unexpected_keys

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    recalibrate_bn_mixed_unpadded(model, args.arrow_index, device, num_batches=args.recal_batches)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"alpha": args.alpha, "model": {"backbone." + k: v.cpu() for k, v in model.state_dict().items()}}, args.out)
    print(f"Saved BN-recalibrated WiSE-FT soup (alpha={args.alpha}) -> {args.out}")


if __name__ == "__main__":
    main()
