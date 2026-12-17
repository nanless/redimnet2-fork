#!/usr/bin/env python3
"""Extract EMA backbone or build weight-space Model Soup from same-basin checkpoints.

V4 upgrade (B-P1-2): supports exact Gaussian mixture variance synthesis for every
BatchNorm layer's running_var:
    var_mix = sum_i w_i * (var_i + (mu_i - mu_bar)^2)
fixing the up to 88.34% omitted between-parent BN variance in legacy linear averaging.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch


def load_backbone_sd(path: Path, use_ema: bool = False) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if use_ema and isinstance(ckpt, dict) and "ema_backbone" in ckpt:
        return {k: v.float() for k, v in ckpt["ema_backbone"].items()}
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return dict(ckpt["state_dict"])
    raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    is_combined = any(
        k.startswith(("backbone.backbone.", "backbone.spec.", "backbone.linear.", "backbone.pool."))
        for k in raw.keys()
    )
    if is_combined:
        return {k[len("backbone."):]: v for k, v in raw.items() if k.startswith("backbone.")}
    return {k: v for k, v in raw.items() if not k.startswith("projection.")}


def merge_state_dicts_exact_bn(
    weighted_sds: Sequence[Tuple[float, Dict[str, torch.Tensor]]],
    exact_bn_var: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Merge backbone state_dicts with optional exact Gaussian mixture BN variance.

    Args:
        weighted_sds: sequence of (weight, state_dict) pairs (weights auto-normalized).
        exact_bn_var: if True, applies var_mix = sum_i w_i * (var_i + (mu_i - mu_bar)^2)
                      to every BatchNorm running_var buffer paired with running_mean.

    Returns:
        (merged_backbone_sd, bn_diagnostics_dict)
    """
    tot_w = sum(float(w) for w, _ in weighted_sds)
    if tot_w <= 0.0:
        raise ValueError(f"Sum of soup weights must be > 0, got {tot_w}")
    norm_sds = [(float(w) / tot_w, sd) for w, sd in weighted_sds]
    keys = list(norm_sds[0][1].keys())

    merged: Dict[str, torch.Tensor] = {}
    bn_layers = 0
    max_omitted_frac = 0.0
    max_omitted_layer = ""
    post_pool_bn_max_omitted_frac = 0.0
    per_layer_omitted: Dict[str, float] = {}

    for k in keys:
        v0 = norm_sds[0][1][k]
        if not v0.is_floating_point():
            merged[k] = v0.clone()
            continue

        is_bn_var = k == "running_var" or k.endswith(".running_var")
        mean_k = k[: -len("running_var")] + "running_mean" if is_bn_var else None
        if is_bn_var and mean_k in norm_sds[0][1]:
            bn_layers += 1
            mu_bar = sum(w * sd[mean_k].double() for w, sd in norm_sds)
            var_within = sum(w * sd[k].double() for w, sd in norm_sds)
            var_between = sum(w * (sd[mean_k].double() - mu_bar).pow(2) for w, sd in norm_sds)
            var_mix = (var_within + var_between).clamp_min(0.0)
            omitted_frac = (var_between / var_mix.clamp_min(1e-12)).max().item()
            per_layer_omitted[k] = round(float(omitted_frac), 6)
            if omitted_frac > max_omitted_frac:
                max_omitted_frac = float(omitted_frac)
                max_omitted_layer = k
            if k == "bn.running_var":
                post_pool_bn_max_omitted_frac = float(omitted_frac)
            acc = var_mix if exact_bn_var else var_within
            merged[k] = acc.to(v0.dtype)
        else:
            acc = sum(w * sd[k].double() for w, sd in norm_sds)
            merged[k] = acc.to(v0.dtype)

    diag = {
        "exact_bn_var_applied": bool(exact_bn_var),
        "num_bn_layers": int(bn_layers),
        "max_omitted_var_frac": round(max_omitted_frac, 6),
        "max_omitted_var_layer": max_omitted_layer,
        "post_pool_bn_max_omitted_var_frac": round(post_pool_bn_max_omitted_frac, 6),
        "top5_omitted_layers": sorted(per_layer_omitted.items(), key=lambda kv: kv[1], reverse=True)[:5],
    }
    return merged, diag


def main(default_exact_bn_var: bool = False):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="List of weight:path or weight:path:ema")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--exact-bn-var",
        dest="exact_bn_var",
        action="store_true",
        default=default_exact_bn_var,
        help="Apply exact Gaussian mixture variance law var_mix = sum w_i (var_i + (mu_i - mu_bar)^2)",
    )
    ap.add_argument(
        "--legacy-linear-bn-var",
        dest="exact_bn_var",
        action="store_false",
        help="Use legacy linear running_var averaging (for A/B ablation only)",
    )
    ap.add_argument(
        "--save-released",
        action="store_true",
        help="Save in released {model_config, state_dict} format if model_config is available",
    )
    args = ap.parse_args()

    parsed = []
    for item in args.ckpts:
        parts = item.split(":")
        w = float(parts[0])
        p = Path(parts[1])
        use_ema = len(parts) >= 3 and parts[2] == "ema"
        parsed.append((w, p, use_ema))

    sds = [(w, load_backbone_sd(p, use_ema)) for w, p, use_ema in parsed]
    merged_raw, diag = merge_state_dicts_exact_bn(sds, exact_bn_var=args.exact_bn_var)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.save_released:
        first_ckpt = torch.load(parsed[0][1], map_location="cpu", weights_only=False)
        model_cfg = first_ckpt.get("model_config") if isinstance(first_ckpt, dict) else None
        payload: Dict[str, Any] = {
            "soup_sources": args.ckpts,
            "bn_diagnostics": diag,
            "state_dict": merged_raw,
        }
        if model_cfg is not None:
            payload["model_config"] = model_cfg
        torch.save(payload, args.out)
    else:
        merged = {"backbone." + k: v for k, v in merged_raw.items()}
        torch.save({"soup_sources": args.ckpts, "bn_diagnostics": diag, "model": merged}, args.out)
    print(f"Saved {args.out} ({len(merged_raw)} tensors from {len(parsed)} sources)")
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main(default_exact_bn_var=False)
