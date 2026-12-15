#!/usr/bin/env python3
"""Extract EMA backbone or build linear weight-space Model Soup from same-basin PTN-115 checkpoints."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch


def load_backbone_sd(path: Path, use_ema: bool = False):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if use_ema and isinstance(ckpt, dict) and "ema_backbone" in ckpt:
        return {k: v.float() for k, v in ckpt["ema_backbone"].items()}
    raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    sd = {k.replace("backbone.", "", 1): v for k, v in raw.items() if k.startswith("backbone.")}
    if not sd:
        sd = raw
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="List of weight:path or weight:path:ema")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    parsed = []
    tot_w = 0.0
    for item in args.ckpts:
        parts = item.split(":")
        w = float(parts[0])
        p = Path(parts[1])
        use_ema = (len(parts) >= 3 and parts[2] == "ema")
        parsed.append((w, p, use_ema))
        tot_w += w

    sds = [(w / tot_w, load_backbone_sd(p, use_ema)) for w, p, use_ema in parsed]
    keys = list(sds[0][1].keys())
    merged = {}
    for k in keys:
        v0 = sds[0][1][k]
        if v0.is_floating_point():
            acc = sum(w * sd[k].float() for w, sd in sds)
            merged["backbone." + k] = acc.to(v0.dtype)
        else:
            merged["backbone." + k] = v0.clone()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"soup_sources": args.ckpts, "model": merged}, args.out)
    print(f"Saved {args.out} ({len(merged)} tensors from {len(parsed)} sources)")


if __name__ == "__main__":
    main()
