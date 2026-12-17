#!/usr/bin/env python3
"""V4 (B6-vNext & B6-Large) model configs and zero-shock warm-start helpers.

All V4 architectural upgrades are strictly opt-in; legacy B6/V2/V3.1/V3.2/official
checkpoints continue to load with exact 0.0 numerical drift.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from redimnet2.redimnet2 import ReDimNet2Wrap


B6_STAGES_SETUP = [
    [(1, 1), 3, 3, [(3, 3)], 64],
    [(2, 1), 4, 2, [(3, 3)], 64],
    [(1, 2), 5, 2, [(3, 3)], 48],
    [(2, 1), 5, 1, [(3, 3)], 48],
    [(1, 2), 4, 0.75, [(3, 3)], 32],
    [(2, 1), 3, 0.5, [(3, 3)], 24],
]

# ~27.5M B6-Large stages setup (C=96, F=80, out_channels=288, embed_dim=256)
B6_LARGE_STAGES_SETUP = [
    [(1, 1), 3, 3, [(3, 3)], 64],
    [(2, 1), 4, 2, [(3, 3)], 64],
    [(1, 2), 5, 2, [(3, 3)], 48],
    [(2, 1), 5, 1, [(3, 3)], 48],
    [(1, 2), 4, 0.75, [(3, 3)], 32],
    [(2, 1), 3, 0.5, [(3, 3)], 24],
]


def b6_legacy_config() -> Dict[str, Any]:
    """Exact legacy B6 (12.46M, F=72, C=64, 192-D) matching ptn_config.yaml."""
    return {
        "C": 64,
        "F": 72,
        "agg_gnorm": True,
        "block_1d_type": "conv+att",
        "block_2d_type": "basic_resnet",
        "causal": "none",
        "compress_tconvs": True,
        "dual_agg": False,
        "emb_bn": False,
        "embed_dim": 192,
        "feat_type": "tf",
        "fm_weigthing_type": "NC",
        "global_context_att": True,
        "group_divisor": 1,
        "hop_length": 160,
        "out_channels": 224,
        "pooling_func": "ASTP",
        "return_2d_output": True,
        "spec_in_channels": 1,
        "spec_params": {
            "do_preemph": True,
            "do_spec_aug": False,
            "freq_mask_width": [0, 6],
            "norm_signal": True,
            "time_mask_width": [0, 8],
        },
        "stages_setup": copy.deepcopy(B6_STAGES_SETUP),
    }


def b6_vnext_config(
    embed_dim: int = 192,
    gated_cmn: bool = True,
    cmn_half_frames: float = 40.0,
    cmn_global_mean: Optional[Sequence[float]] = None,
    cmn_learnable_mean: bool = True,
    fix_mel_grid: bool = True,
    use_freq_pos_enc: Union[bool, str] = "zero_init",
    adaptive_tcm: bool = True,
    fbank_n_mels: Optional[int] = None,
    c_scale: float = 1.0,
) -> Dict[str, Any]:
    """Surgical warm-startable B6-vNext config (192-D or 256-D).

    When fbank_n_mels is None (F=72) and c_scale == 1.0 (C=64), every pretrained
    B6 parameter key maps 1-to-1 with zero key shifts and exact step-0 warm-start.
    """
    cfg = b6_legacy_config()
    cfg["embed_dim"] = int(embed_dim)
    if fbank_n_mels is not None:
        cfg["F"] = int(fbank_n_mels)
    if float(c_scale) != 1.0:
        cfg["c_scale"] = float(c_scale)
    cfg["use_freq_pos_enc"] = use_freq_pos_enc
    cfg["freq_pos_enc_zero_init"] = (use_freq_pos_enc == "zero_init")
    cfg["adaptive_tcm"] = bool(adaptive_tcm)
    cfg["spec_params"]["fix_mel_grid"] = bool(fix_mel_grid)
    cfg["spec_params"]["gated_cmn"] = bool(gated_cmn)
    cfg["spec_params"]["cmn_half_frames"] = float(cmn_half_frames)
    cfg["spec_params"]["cmn_learnable_mean"] = bool(cmn_learnable_mean)
    if cmn_global_mean is not None:
        cfg["spec_params"]["cmn_global_mean"] = [float(x) for x in cmn_global_mean]
    return cfg


def b6_large_config(
    F: int = 80,
    C: int = 96,
    out_channels: int = 256,
    embed_dim: int = 256,
    block_1d_type: str = "v2_conv+att",
    gated_cmn: bool = True,
    cmn_half_frames: float = 40.0,
    cmn_global_mean: Optional[Sequence[float]] = None,
    cmn_learnable_mean: bool = True,
    fix_mel_grid: bool = True,
    use_freq_pos_enc: Union[bool, str] = "zero_init",
    adaptive_tcm: bool = False,
) -> Dict[str, Any]:
    """V4-Large (~27M params, F=80 mel, 256-D embedding, stride-adaptive 1D TCM V2)."""
    cfg = b6_vnext_config(
        embed_dim=embed_dim,
        gated_cmn=gated_cmn,
        cmn_half_frames=cmn_half_frames,
        cmn_global_mean=cmn_global_mean,
        cmn_learnable_mean=cmn_learnable_mean,
        fix_mel_grid=fix_mel_grid,
        use_freq_pos_enc=use_freq_pos_enc,
        adaptive_tcm=adaptive_tcm,
    )
    cfg["F"] = int(F)
    cfg["C"] = int(C)
    cfg["out_channels"] = int(out_channels)
    cfg["block_1d_type"] = str(block_1d_type)
    cfg["stages_setup"] = copy.deepcopy(B6_LARGE_STAGES_SETUP)
    return cfg


def _extract_backbone_state_dict(ckpt_or_sd: Union[Path, str, Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt_or_sd, (str, Path)):
        ckpt = torch.load(str(ckpt_or_sd), map_location="cpu", weights_only=False)
    else:
        ckpt = ckpt_or_sd
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        raw = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        raw = ckpt["model"]
    else:
        raw = ckpt
    # Detect CombinedModel training state_dict (has 'backbone.backbone.*' or 'backbone.spec.*')
    # vs ReDimNet2Wrap released state_dict (already has 'backbone.stem.*', 'spec.*', 'linear.*').
    is_combined = any(
        k.startswith(("backbone.backbone.", "backbone.spec.", "backbone.linear.", "backbone.pool."))
        for k in raw.keys()
    )
    if is_combined:
        return {k[len("backbone."):]: v for k, v in raw.items() if k.startswith("backbone.")}
    return {k: v for k, v in raw.items() if not k.startswith("projection.")}


def _is_expected_v4_new_key(key: str) -> bool:
    return (
        key == "spec.cmn_global_mean"
        or ".fpe." in key
        or ".local_tcm." in key
    )


@torch.no_grad()
def load_warmstart_b6_vnext(
    model: ReDimNet2Wrap,
    ckpt_or_sd: Union[Path, str, Dict[str, Any]],
    expand_embed_mode: str = "zero_pad",
    expand_init_scale: float = 1e-3,
    keep_new_mel_grid: bool = True,
    strict_check: bool = True,
    seed: int = 20261217,
) -> Dict[str, Any]:
    """Load pretrained legacy B6 weights into B6-vNext (192-D or expanded 256-D).

    - Preserves newly computed fixed mel filterbank buffer when ``keep_new_mel_grid=True``
      and ``model.spec.fix_mel_grid=True``.
    - If ``model.embed_dim > src_embed_dim`` (e.g. 192 -> 256), warm-starts rows
      ``0:src_dim`` of ``linear.weight/bias`` identically and initializes extra rows
      with tiny orthogonal vectors (``expand_init_scale``) or exact zeros.
    - Verifies 0 unexpected keys and ONLY expected V4-new keys missing.
    """
    src_sd = _extract_backbone_state_dict(ckpt_or_sd)
    dst_sd = model.state_dict()
    load_sd: Dict[str, torch.Tensor] = {}
    expanded_linear = False
    kept_mel_grid = False

    for k, v in src_sd.items():
        if k not in dst_sd:
            if strict_check:
                raise KeyError(f"Unexpected pretrained key not present in B6-vNext: {k}")
            continue
        if (
            keep_new_mel_grid
            and k == "spec.torchfbank.2.melbanks_pt"
            and getattr(getattr(model, "spec", None), "fix_mel_grid", False)
        ):
            kept_mel_grid = True
            continue
        if k == "linear.weight" and v.shape != dst_sd[k].shape:
            src_out, src_in = v.shape
            dst_out, dst_in = dst_sd[k].shape
            if dst_in != src_in or dst_out < src_out:
                raise ValueError(f"Incompatible linear.weight {tuple(v.shape)} -> {tuple(dst_sd[k].shape)}")
            new_w = torch.zeros_like(dst_sd[k], dtype=torch.float32)
            new_w[:src_out] = v.float()
            extra = dst_out - src_out
            if extra > 0 and expand_embed_mode == "orthogonal" and expand_init_scale > 0.0:
                gen = torch.Generator().manual_seed(int(seed))
                rand = torch.randn((extra, dst_in), generator=gen, dtype=torch.float32)
                # Orthogonalize rows against each other and scale gently so step-0 cos ~ 1.0
                q, _ = torch.linalg.qr(rand.T)
                new_w[src_out:] = q.T[:extra] * float(expand_init_scale)
            elif extra > 0 and expand_embed_mode == "zero_pad" and expand_init_scale > 0.0:
                gen = torch.Generator().manual_seed(int(seed))
                rand = torch.randn((extra, dst_in), generator=gen, dtype=torch.float32)
                rand = F.normalize(rand, dim=-1) * float(expand_init_scale)
                new_w[src_out:] = rand
            load_sd[k] = new_w.to(dst_sd[k].dtype)
            expanded_linear = True
        elif k == "linear.bias" and v.shape != dst_sd[k].shape:
            src_out = v.shape[0]
            dst_out = dst_sd[k].shape[0]
            if dst_out < src_out:
                raise ValueError(f"Incompatible linear.bias {tuple(v.shape)} -> {tuple(dst_sd[k].shape)}")
            new_b = torch.zeros_like(dst_sd[k], dtype=torch.float32)
            new_b[:src_out] = v.float()
            load_sd[k] = new_b.to(dst_sd[k].dtype)
            expanded_linear = True
        else:
            if v.shape != dst_sd[k].shape:
                raise ValueError(f"Shape mismatch on {k}: {tuple(v.shape)} vs {tuple(dst_sd[k].shape)}")
            load_sd[k] = v

    res = model.load_state_dict(load_sd, strict=False)
    unexpected_missing = [
        k for k in res.missing_keys
        if not _is_expected_v4_new_key(k)
        and not (kept_mel_grid and k == "spec.torchfbank.2.melbanks_pt")
    ]
    if strict_check and (res.unexpected_keys or unexpected_missing):
        raise RuntimeError(
            f"B6-vNext warm-start contract violated: unexpected={res.unexpected_keys[:8]}, "
            f"unexpected_missing={unexpected_missing[:8]}"
        )
    return {
        "loaded_tensors": len(load_sd),
        "new_v4_tensors": [k for k in res.missing_keys if _is_expected_v4_new_key(k)],
        "kept_new_mel_grid": kept_mel_grid,
        "expanded_linear": expanded_linear,
    }


@torch.no_grad()
def estimate_speech_logmel_mean(
    spec_module: nn.Module,
    waveforms: Iterable[torch.Tensor],
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute per-mel-bin global mean log-mel vector (n_mels,) over real speech waveforms."""
    if device is None:
        device = next(spec_module.buffers(), torch.empty(0)).device
    sum_vec = None
    total_frames = 0
    for wav in waveforms:
        w = wav.to(device=device, dtype=torch.float32)
        if w.ndim == 1:
            w = w.unsqueeze(0)
        lm = spec_module.raw_log_mel(w)  # (B, F, T)
        s = lm.double().sum(dim=(0, 2))
        n = int(lm.size(0) * lm.size(2))
        sum_vec = s if sum_vec is None else (sum_vec + s)
        total_frames += n
    if sum_vec is None or total_frames == 0:
        raise ValueError("No waveforms provided to estimate_speech_logmel_mean")
    return (sum_vec / float(total_frames)).float().cpu()
