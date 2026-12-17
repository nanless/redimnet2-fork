#!/usr/bin/env python3
"""Unified 8x/16x A800 PyTorch DDP Trainer for E1 / E2 / E3 / E4 ReDimNet2 B6.

Modes:
  - e1_fixed5s : Debiased cleaned index + 25/55/20 reweight, fixed 5.0s LM control (from PTN-115)
  - e2_varlen  : + Multi-granularity 1-N word/VAD + MaskedBN + FP32 ASTP + Paired 9-bucket + Classroom Aug (fixed m=0.25)
  - e3_distill : + PTN-115 zero-shock Sub-Center K=3 + Asymmetric SF2 + 65/35 Dual-Anchor & Relational KD
  - e4_stage3  : + Stage 3 Joint LM (EMA teacher 0.9995, frozen BN stats, warm-started from E3)
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
import yaml

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from redimnet2.redimnet2 import ReDimNet2Wrap
from redimnet2.layers.features_tf import MaskedSpecAug
from redimnet2.layers.masking import (
    enable_batch_renorm_,
    enable_post_pool_sync_bn_,
    enable_sync_bn_,
    set_bn_momentum_scale_,
)
from redimnet2.v4_configs import (
    b6_large_config,
    b6_vnext_config,
    estimate_speech_logmel_mean,
    load_warmstart_b6_vnext,
)
from tools.varlen_data.subcenter_warmstart import (
    ChunkedAsymmetricSubCenterSphereFace2,
    build_expanded_subcenter_weights,
    build_subcenter_weights_from_ptn115,
    dual_anchor_and_relational_distill_loss,
)
from tools.varlen_train.losses_v4 import (
    ChunkedSubCenterLossV4,
    DomainAdversarialHead,
    compute_analytical_equilibrium_bias,
    compute_ramped_margin,
    domain_mean_orthogonalization_loss,
    grl_schedule,
    purge_speed_perturb_subcenters,
)
from tools.varlen_train.augs_classroom import ClassroomAugmentor, DEFAULT_AUG_CACHE
from tools.varlen_train.dataset_varlen import (
    LONG_BUCKET_WEIGHTS,
    MED_LONG_BUCKETS,
    PAIRED_BUCKET_SPECS,
    SHORT_BUCKET_WEIGHTS,
    SHORT_MED_BUCKETS,
    LOOCentroidStore,
    VarLenArrowIndex,
    VarLenAudioDataset,
    load_excluded_dup_classes,
)

DEFAULT_INDEX_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index")
DEFAULT_PTN_CKPT = DEFAULT_INDEX_DIR / "checkpoints" / "ptn_115.pt"
DEFAULT_PTN_CFG = DEFAULT_INDEX_DIR / "checkpoints" / "ptn_config.yaml"
DEFAULT_LM1_CKPT = DEFAULT_INDEX_DIR / "checkpoints" / "lm_1.pt"


def enable_masked_spec_aug_(
    backbone: nn.Module,
    min_valid_frames: int = 100,
    freq_mask_width: Tuple[int, int] = (0, 8),
    time_mask_width: Tuple[int, int] = (0, 10),
    max_time_mask_ratio: float = 0.15,
) -> bool:
    """Install length-adaptive MaskedSpecAug onto backbone.spec (training-only, zero ONNX/state_dict change)."""
    spec = getattr(backbone, "spec", None)
    if spec is None or not hasattr(spec, "specaug"):
        return False
    spec.specaug = MaskedSpecAug(
        freq_mask_width=freq_mask_width,
        time_mask_width=time_mask_width,
        min_valid_frames=min_valid_frames,
        max_time_mask_ratio=max_time_mask_ratio,
    )
    return True


def _varlen_batch_renorm_predicate(name: str, _mod: nn.Module) -> bool:
    """Select the exact 9 high-variance MaskedBN layers: post-ASTP bn + stage4/stage5 TCM BNs."""
    return name == "bn" or ((".stage4." in name or ".stage5." in name) and ".tcm." in name)


def mix_sample_seed(epoch: int, step: int, sub_i: int, rank: int, j: int) -> int:
    """Collision-free 64-bit RNG seed mixing via blake2b across (epoch, step, sub_i, rank, j)."""
    payload = struct.pack("<qqqqq", int(epoch), int(step), int(sub_i), int(rank), int(j))
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little", signed=False)


@torch.no_grad()
def sync_bn_running_stats_(module: nn.Module) -> int:
    """Average BatchNorm running_mean and running_var across DDP ranks at epoch end."""
    if not (dist.is_available() and dist.is_initialized()):
        return 0
    ws = dist.get_world_size()
    if ws <= 1:
        return 0
    synced = 0
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            if m.track_running_stats and m.running_mean is not None and m.running_var is not None:
                dist.all_reduce(m.running_mean, op=dist.ReduceOp.SUM)
                m.running_mean.div_(float(ws))
                dist.all_reduce(m.running_var, op=dist.ReduceOp.SUM)
                m.running_var.div_(float(ws))
                synced += 1
    return synced


def effective_ema_decay(decay: float, step: Optional[int] = None, use_warmup: bool = False) -> float:
    """Compute warmup-ramped EMA decay: min(decay, (1 + step) / (10 + step))."""
    d = float(decay)
    if use_warmup and step is not None:
        return min(d, (1.0 + float(step)) / (10.0 + float(step)))
    return d


@torch.no_grad()
def update_ema_backbone_(
    ema_backbone: nn.Module,
    backbone: nn.Module,
    decay: float = 0.9995,
    step: Optional[int] = None,
    use_warmup: bool = False,
    copy_bn_buffers: bool = False,
) -> float:
    """Update EMA backbone parameters and BN buffers.

    V4 fixes (opt-in via use_warmup=True, copy_bn_buffers=True):
      - Warmup ramp min(decay, (1 + step) / (10 + step)) prevents stale init drag.
      - Direct BN running_mean/running_var copy prevents double-EMA running_var lag.
    """
    eff_d = effective_ema_decay(decay, step=step, use_warmup=use_warmup)
    one_minus = 1.0 - eff_d
    for pe, pm in zip(ema_backbone.parameters(), backbone.parameters()):
        pe.mul_(eff_d).add_(pm, alpha=one_minus)
    for (ne, be), (nm, bm) in zip(ema_backbone.named_buffers(), backbone.named_buffers()):
        if ne.endswith(("running_mean", "running_var")):
            if copy_bn_buffers:
                be.copy_(bm)
            else:
                be.mul_(eff_d).add_(bm, alpha=one_minus)
        elif ne.endswith("num_batches_tracked"):
            be.copy_(bm)
    return eff_d


def clip_split_grad_norms(
    model: nn.Module,
    grad_clip: float,
    clip_backbone: Optional[float] = None,
    clip_head: Optional[float] = None,
) -> Tuple[float, float, float, float, float]:
    """Clip gradients with optional split thresholds for backbone vs 153k-class projection head.

    Returns (grad_norm_total, grad_norm_bb, grad_norm_head, clipped_bb, clipped_head).
    """
    if clip_backbone is None and clip_head is None:
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip)).item())
        clipped = 1.0 if gn > float(grad_clip) else 0.0
        return gn, gn, 0.0, clipped, 0.0

    bb_thresh = float(clip_backbone) if clip_backbone is not None else float(grad_clip)
    hd_thresh = float(clip_head) if clip_head is not None else float(grad_clip)
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    if getattr(model, "domain_adv_head", None) is not None:
        bb_params.extend(p for p in model.domain_adv_head.parameters() if p.requires_grad)
    hd_params = [p for p in model.projection.parameters() if p.requires_grad]

    gn_bb = float(torch.nn.utils.clip_grad_norm_(bb_params, bb_thresh).item()) if bb_params else 0.0
    gn_hd = float(torch.nn.utils.clip_grad_norm_(hd_params, hd_thresh).item()) if hd_params else 0.0
    gn_tot = math.sqrt(gn_bb * gn_bb + gn_hd * gn_hd)
    clipped_bb = 1.0 if gn_bb > bb_thresh else 0.0
    clipped_hd = 1.0 if gn_hd > hd_thresh else 0.0
    return gn_tot, gn_bb, gn_hd, clipped_bb, clipped_hd


@torch.no_grad()
def all_reduce_metrics_mean(
    values: Sequence[float],
    device: torch.device,
    world_size: int,
) -> List[float]:
    """All-reduce scalar monitoring metrics across all DDP ranks before rank-0 logging."""
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return [float(v) for v in values]
    t = torch.tensor([float(v) for v in values], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    t.div_(float(world_size))
    return [float(x) for x in t.cpu().tolist()]


def compute_dead_class_ids(index: VarLenArrowIndex, num_classes: int) -> Set[int]:
    """Return every class_id in [0, num_classes) with 0 valid rows in index."""
    active = np.zeros(int(num_classes), dtype=bool)
    valid_cids = index.class_id[index.valid_mask]
    valid_cids = valid_cids[(valid_cids >= 0) & (valid_cids < int(num_classes))]
    active[valid_cids] = True
    return set(int(c) for c in np.flatnonzero(~active))


def register_base_head_grad_hook(
    head: nn.Module,
    new_class_start: int,
    sub_k: int,
    base_head_lr_mult: Optional[float],
    head_lr_mult: float,
) -> Optional[object]:
    """Scale gradients on PTN base head rows (< new_class_start * sub_k) by base_head_lr_mult / head_lr_mult."""
    if base_head_lr_mult is None or head_lr_mult <= 0.0:
        return None
    ratio = float(base_head_lr_mult) / float(head_lr_mult)
    base_row_end = int(new_class_start) * int(sub_k)
    if abs(ratio - 1.0) <= 1e-8 or base_row_end <= 0:
        return None
    base_row_end = min(base_row_end, int(head.weight.size(0)))

    def _scale_base_grad(grad: torch.Tensor) -> torch.Tensor:
        if grad is None:
            return grad
        grad[:base_row_end].mul_(ratio)
        return grad

    return head.weight.register_hook(_scale_base_grad)


def build_optimizer_param_groups(
    model: CombinedModel,
    weight_decay: float,
    head_lr_mult: float = 1.0,
    bias_no_wd: bool = False,
) -> List[Dict[str, object]]:
    """Build SGD param groups supporting --head-lr-mult and --bias-no-wd."""
    if not bias_no_wd:
        bb_all = list(model.backbone.parameters())
        if getattr(model, "domain_adv_head", None) is not None:
            bb_all = bb_all + list(model.domain_adv_head.parameters())
        return [
            {"params": bb_all, "weight_decay": weight_decay, "lr_mult": 1.0},
            {"params": list(model.projection.parameters()), "weight_decay": weight_decay * 0.25, "lr_mult": float(head_lr_mult)},
        ]
    bb_decay, bb_nodecay = [], []
    for name, p in model.backbone.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name == "bias" or name.endswith(".bias"):
            bb_nodecay.append(p)
        else:
            bb_decay.append(p)
    if getattr(model, "domain_adv_head", None) is not None:
        for name, p in model.domain_adv_head.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name == "bias" or name.endswith(".bias"):
                bb_nodecay.append(p)
            else:
                bb_decay.append(p)
    hd_decay, hd_nodecay = [], []
    for name, p in model.projection.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name == "bias" or name.endswith(".bias"):
            hd_nodecay.append(p)
        else:
            hd_decay.append(p)
    groups: List[Dict[str, object]] = []
    if bb_decay:
        groups.append({"params": bb_decay, "weight_decay": weight_decay, "lr_mult": 1.0})
    if bb_nodecay:
        groups.append({"params": bb_nodecay, "weight_decay": 0.0, "lr_mult": 1.0})
    if hd_decay:
        groups.append({"params": hd_decay, "weight_decay": weight_decay * 0.25, "lr_mult": float(head_lr_mult)})
    if hd_nodecay:
        groups.append({"params": hd_nodecay, "weight_decay": 0.0, "lr_mult": float(head_lr_mult)})
    return groups


def prepare_metrics_log(log_file: Path, resume_global_step: Optional[int]) -> None:
    """Rotate existing train_metrics.jsonl on fresh run, or trim post-resume stale entries safely."""
    if not log_file.exists() or log_file.stat().st_size == 0:
        return
    if resume_global_step is None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        bak = log_file.with_name(f"{log_file.stem}.{ts}.bak{log_file.suffix}")
        os.replace(log_file, bak)
        return
    kept_lines: List[str] = []
    for line in log_file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if int(obj.get("global_step", -1)) <= int(resume_global_step):
                kept_lines.append(s)
        except Exception:
            kept_lines.append(s)
    tmp = log_file.with_suffix(".jsonl.tmp")
    tmp.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")
    os.replace(tmp, log_file)


def save_rolling_state(
    out_path: Path,
    model: CombinedModel,
    optimizer: torch.optim.Optimizer,
    ema_backbone: Optional[nn.Module],
    epoch: int,
    step_in_epoch: int,
    global_step: int,
    mode: str,
) -> None:
    """Atomically save rolling training state (model, head, optimizer, ema, epoch, global_step)."""
    backbone_sd = {k: v.cpu() for k, v in model.backbone.state_dict().items()}
    head_sd = {k: v.cpu() for k, v in model.projection.state_dict().items()}
    merged_sd = {"backbone." + k: v for k, v in backbone_sd.items()}
    merged_sd.update({"projection." + k: v for k, v in head_sd.items()})
    payload: Dict[str, object] = {
        "epoch": int(epoch),
        "step_in_epoch": int(step_in_epoch),
        "global_step": int(global_step),
        "mode": mode,
        "model": merged_sd,
        "head": head_sd,
        "optimizer": optimizer.state_dict(),
        "ema": {k: v.cpu() for k, v in ema_backbone.state_dict().items()} if ema_backbone is not None else None,
    }
    if payload["ema"] is not None:
        payload["ema_backbone"] = payload["ema"]
    if getattr(model, "domain_adv_head", None) is not None:
        payload["domain_adv_head"] = {k: v.cpu() for k, v in model.domain_adv_head.state_dict().items()}
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)


def load_rolling_state(
    resume_path: Path,
    model: CombinedModel,
    optimizer: torch.optim.Optimizer,
    ema_backbone: Optional[nn.Module],
) -> Tuple[int, int, int]:
    """Restore model, head, optimizer, ema and return (epoch, step_in_epoch, global_step)."""
    ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
    raw_model = ckpt.get("model", {})
    b_sd = {k.replace("backbone.", "", 1): v for k, v in raw_model.items() if k.startswith("backbone.")}
    if b_sd:
        res_b = model.backbone.load_state_dict(b_sd, strict=True)
        assert not res_b.missing_keys and not res_b.unexpected_keys
    h_sd = ckpt.get("head")
    if h_sd is None:
        h_sd = {k.replace("projection.", "", 1): v for k, v in raw_model.items() if k.startswith("projection.")}
    if h_sd:
        res_h = model.projection.load_state_dict(h_sd, strict=True)
        assert not res_h.missing_keys and not res_h.unexpected_keys
    if "optimizer" in ckpt and ckpt["optimizer"] is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    ema_sd = ckpt.get("ema") or ckpt.get("ema_backbone")
    if ema_backbone is not None and ema_sd is not None:
        res_e = ema_backbone.load_state_dict(ema_sd, strict=True)
        assert not res_e.missing_keys and not res_e.unexpected_keys
    dom_sd = ckpt.get("domain_adv_head")
    if getattr(model, "domain_adv_head", None) is not None and dom_sd is not None:
        res_d = model.domain_adv_head.load_state_dict(dom_sd, strict=True)
        assert not res_d.missing_keys and not res_d.unexpected_keys
    return int(ckpt.get("epoch", 1)), int(ckpt.get("step_in_epoch", 0)), int(ckpt.get("global_step", 0))


class StepBatchDataset(Dataset):
    """Wraps a deterministic list of (row_idx, min_s, max_s, pad_s, seed) for parallel DataLoader workers."""

    def __init__(self, audio_ds: VarLenAudioDataset, specs: List[Tuple[int, float, float, float, int]]):
        self.audio_ds = audio_ds
        self.specs = specs

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, i: int):
        ridx, lo, hi, pad_s, seed = self.specs[i]
        item = self.audio_ds.fetch_item(ridx, lo, hi, pad_s, seed)
        dom_arr = getattr(self.audio_ds.index, "domain_id", None)
        item["domain_id"] = int(dom_arr[ridx]) if dom_arr is not None else 0
        return item


def collate_microbatch(items: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
    return {
        "wav": torch.from_numpy(np.stack([x["wav"] for x in items], axis=0)),
        "lengths": torch.tensor([x["length"] for x in items], dtype=torch.long),
        "labels": torch.tensor([x["label"] for x in items], dtype=torch.long),
        "domain_id": torch.tensor([int(x.get("domain_id", 0)) for x in items], dtype=torch.long),
        "dur_s": torch.tensor([x["dur_s"] for x in items], dtype=torch.float32),
        "tier_scale": torch.tensor([x["tier_scale"] for x in items], dtype=torch.float32),
        "sample_weight": torch.tensor([x["sample_weight"] for x in items], dtype=torch.float32),
        "anchor_emb": torch.from_numpy(np.stack([x["anchor_emb"] for x in items], axis=0)),
        "has_anchor": torch.tensor([x["has_anchor"] for x in items], dtype=torch.bool),
        "anchor1_wav": torch.from_numpy(np.stack([x["anchor1_wav"] for x in items], axis=0)),
        "anchor1_len": torch.tensor([x["anchor1_len"] for x in items], dtype=torch.long),
    }


class CombinedModel(nn.Module):
    def __init__(
        self,
        backbone: ReDimNet2Wrap,
        head: nn.Module,
        domain_adv_head: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.projection = head
        self.domain_adv_head = domain_adv_head

    def forward(
        self,
        wav: torch.Tensor,
        labels: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        durations_sec: Optional[torch.Tensor] = None,
        tier_scales: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
        use_bf16: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=wav.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            emb = self.backbone(wav) if lengths is None else self.backbone(wav, lengths=lengths)
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            pos_cos, loss_sf2 = self.projection(
                emb.float(),
                labels,
                durations_sec=durations_sec,
                tier_scales=tier_scales,
                sample_weights=sample_weights,
            )
        return emb, pos_cos, loss_sf2


def build_epoch_microbatches(
    index: VarLenArrowIndex,
    mode: str,
    epoch: int,
    steps_per_epoch: int,
    rank: int,
    world_size: int,
    fixed5s_batch: int = 48,
    bucket_scale: float = 1.0,
    min_bucket_bsz: int = 4,
    total_pool_size: Optional[int] = None,
    domain_ratios: Optional[Tuple[float, ...]] = None,
    spk_temp_alpha: Optional[float] = None,
) -> List[List[Tuple[int, float, float, float, int]]]:
    """Build rank-synchronized micro-batch specs for one epoch.

    - For e1_fixed5s: draws directly from the unfiltered 25/55/20 reweighted pool so dataset
      ratios stay exact (no bucket-length filter skew).
    - For varlen modes: returns 2 * steps_per_epoch micro-batches where each consecutive pair
      (2t, 2t+1) is (1 short/med bucket + 1 med/long bucket) in randomized order.
    """
    if total_pool_size is None:
        total_pool_size = max(3_000_000, steps_per_epoch * max(120, fixed5s_batch) * max(1, world_size))

    spk_alpha = float(spk_temp_alpha) if spk_temp_alpha is not None else (0.50 if mode == "e4_stage3" else 0.65)
    microbatches: List[List[Tuple[int, float, float, float, int]]] = []
    if mode == "e1_fixed5s":
        pool = index.build_reweighted_pool(
            epoch_seed=10007 + epoch * 97,
            target_ratios=domain_ratios,
            max_utts_per_spk=350,
            spk_temp_alpha=spk_alpha,
            total_samples_per_epoch=total_pool_size,
        )
        n = len(pool)
        cur = rank % max(1, n)
        for st in range(steps_per_epoch):
            rows = [int(pool[(cur + j * world_size) % n]) for j in range(fixed5s_batch)]
            cur = (cur + fixed5s_batch * world_size) % n
            specs = [
                (r, 5.0, 5.0, 5.0, mix_sample_seed(epoch, st, 0, rank, j))
                for j, r in enumerate(rows)
            ]
            microbatches.append(specs)
        return microbatches

    per_bucket_samples = max(64_000, total_pool_size // 9)
    bucket_pools = index.build_stratified_bucket_pools(
        epoch_seed=10007 + epoch * 97,
        target_ratios=domain_ratios,
        max_utts_per_spk=350,
        spk_temp_alpha=spk_alpha,
        samples_per_bucket=per_bucket_samples,
    )

    # Rank-synchronized schedule RNG (identical across all ranks!)
    sched_rng = random.Random(20261214 + epoch * 131)
    cursors: Dict[int, int] = {b_id: rank for b_id in range(9)}

    def draw_rows(b_id: int, count: int) -> List[int]:
        arr = bucket_pools[b_id]
        n = len(arr)
        cur = cursors[b_id]
        idxs = [(cur + j * world_size) % n for j in range(count)]
        cursors[b_id] = (cur + count * world_size) % n
        return [int(arr[j]) for j in idxs]

    # Paired-Duration K=2: every optimizer step gets 1 short/med + 1 med/long micro-batch
    # In Stage-3 Joint LM (e4_stage3), shift long half to 80% >=4.5s true LM duration while keeping short half active
    s_weights = (0.15, 0.25, 0.30, 0.30) if mode == "e4_stage3" else SHORT_BUCKET_WEIGHTS
    l_weights = (0.05, 0.15, 0.40, 0.25, 0.15) if mode == "e4_stage3" else LONG_BUCKET_WEIGHTS
    for st in range(steps_per_epoch):
        b_short = sched_rng.choices(SHORT_MED_BUCKETS, weights=s_weights, k=1)[0]
        b_long = sched_rng.choices(MED_LONG_BUCKETS, weights=l_weights, k=1)[0]
        pair = [b_short, b_long]
        if sched_rng.random() < 0.5:
            pair.reverse()
        for sub_i, b_id in enumerate(pair):
            _, lo, hi, pad_s, raw_bsz = PAIRED_BUCKET_SPECS[b_id]
            bsz = max(int(min_bucket_bsz), int(round(raw_bsz * bucket_scale)))
            rows = draw_rows(b_id, bsz)
            specs = [
                (r, lo, hi, pad_s, mix_sample_seed(epoch, st, sub_i, rank, j))
                for j, r in enumerate(rows)
            ]
            microbatches.append(specs)
    return microbatches


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def load_frozen_backbone(cfg_path: Path, ckpt_path: Path, device: torch.device) -> ReDimNet2Wrap:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model = ReDimNet2Wrap(**cfg["model_args"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    sd = {k.replace("backbone.", "", 1): v for k, v in raw.items() if k.startswith("backbone.")}
    if not sd:
        sd = raw
    res = model.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def init_model_from_ptn115(
    mode: str,
    ptn_ckpt_path: Path,
    ptn_cfg_path: Path,
    spk2idx_path: Path,
    init_backbone_from: Optional[Path] = None,
    world_size: int = 1,
    lanbuda: float = 0.7,
    slow_bn_momentum: float = 0.5,
    subcenter_perturb: float = 0.0,
    newclass_centroids_path: Optional[Path] = None,
    enable_spec_aug: bool = False,
    excluded_classes: Optional[Sequence[int]] = None,
    init_bias_override: Optional[float] = None,
    margin_base_override: Optional[float] = None,
    center_gamma: float = 0.50,
    head_target_norm: Optional[float] = None,
    new_subcenter_perturb: Optional[float] = None,
    # V4 opt-in architecture, loss & training physics controls (legacy defaults)
    arch: str = "legacy",
    embed_dim_override: Optional[int] = None,
    gated_cmn: bool = False,
    cmn_half_frames: float = 40.0,
    fix_mel_grid: bool = False,
    use_freq_pos_enc: bool = False,
    adaptive_tcm: bool = False,
    loss_type: str = "sphereface2",
    sub_k_override: Optional[int] = None,
    subcenter_pool: str = "max",
    subcenter_tau: float = 0.10,
    subcenter_div_weight: float = 0.0,
    purge_speed_perturb_subcenters_flag: bool = False,
    auto_init_bias: bool = False,
    duration_margin_mode: str = "legacy",
    sync_bn_mode: str = "post_pool",
    domain_adv_num_domains: int = 0,
) -> Tuple[CombinedModel, int]:
    with open(ptn_cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(spk2idx_path, "r", encoding="utf-8") as f:
        spk_meta = json.load(f)

    num_classes = int(spk_meta["num_classes"])
    class_to_ptn = spk_meta["class_to_ptn115_idx"]

    prev_ckpt = None
    prev_sd = None
    if init_backbone_from is not None and init_backbone_from.exists():
        prev_ckpt = torch.load(init_backbone_from, map_location="cpu", weights_only=False)
        prev_sd = prev_ckpt.get("model", prev_ckpt)

    if arch == "b6_vnext":
        emb_d = int(embed_dim_override) if embed_dim_override is not None else 192
        model_cfg = b6_vnext_config(
            embed_dim=emb_d,
            gated_cmn=bool(gated_cmn),
            cmn_half_frames=float(cmn_half_frames),
            fix_mel_grid=bool(fix_mel_grid),
            use_freq_pos_enc=("zero_init" if use_freq_pos_enc else False),
            adaptive_tcm=bool(adaptive_tcm),
        )
        backbone = ReDimNet2Wrap(**model_cfg)
        backbone._v4_model_config = model_cfg
        src_ckpt = prev_ckpt if prev_ckpt is not None else torch.load(ptn_ckpt_path, map_location="cpu", weights_only=False)
        load_warmstart_b6_vnext(
            backbone,
            src_ckpt,
            expand_embed_mode="orthogonal",
            expand_init_scale=1e-3,
            keep_new_mel_grid=bool(fix_mel_grid),
            strict_check=True,
        )
    elif arch == "b6_large":
        emb_d = int(embed_dim_override) if embed_dim_override is not None else 256
        model_cfg = b6_large_config(
            embed_dim=emb_d,
            gated_cmn=bool(gated_cmn),
            cmn_half_frames=float(cmn_half_frames),
            fix_mel_grid=bool(fix_mel_grid),
            use_freq_pos_enc=("zero_init" if use_freq_pos_enc else False),
        )
        backbone = ReDimNet2Wrap(**model_cfg)
        backbone._v4_model_config = model_cfg
        if prev_sd is not None:
            b_sd = {k.replace("backbone.", "", 1): v for k, v in prev_sd.items() if k.startswith("backbone.")}
            if not b_sd:
                b_sd = prev_ckpt.get("state_dict", prev_sd)
            res = backbone.load_state_dict(b_sd, strict=True)
            assert not res.missing_keys and not res.unexpected_keys
    else:
        model_cfg = dict(cfg["model_args"])
        if embed_dim_override is not None:
            model_cfg["embed_dim"] = int(embed_dim_override)
        backbone = ReDimNet2Wrap(**model_cfg)
        backbone._v4_model_config = model_cfg
        if prev_sd is not None:
            b_sd = {k.replace("backbone.", "", 1): v for k, v in prev_sd.items() if k.startswith("backbone.")}
            if not b_sd:
                b_sd = prev_ckpt.get("state_dict", prev_sd)
        else:
            ptn_ckpt = torch.load(ptn_ckpt_path, map_location="cpu", weights_only=False)
            ptn_sd = ptn_ckpt["model"]
            b_sd = {k.replace("backbone.", "", 1): v for k, v in ptn_sd.items() if k.startswith("backbone.")}
        res = backbone.load_state_dict(b_sd, strict=True)
        assert not res.missing_keys and not res.unexpected_keys

    embed_dim = int(backbone.embed_dim)
    use_subcenter = mode in ("e3_distill", "e4_stage3")
    sub_k = int(sub_k_override) if sub_k_override is not None else (3 if use_subcenter else 1)
    margin_base = float(margin_base_override) if margin_base_override is not None else (0.30 if mode in ("e1_fixed5s", "e4_stage3") else 0.25)

    use_v4_head = (
        loss_type != "sphereface2"
        or sub_k_override is not None
        or subcenter_pool != "max"
        or float(subcenter_div_weight) > 0.0
        or bool(purge_speed_perturb_subcenters_flag)
        or bool(auto_init_bias)
        or duration_margin_mode != "legacy"
        or embed_dim != 192
    )

    if use_v4_head:
        init_bias = None if (auto_init_bias and init_bias_override is None) else (
            float(init_bias_override) if init_bias_override is not None else None
        )
        head = ChunkedSubCenterLossV4(
            in_features=embed_dim,
            num_classes=num_classes,
            sub_k=sub_k,
            loss_type=loss_type,
            subcenter_pool=subcenter_pool,
            subcenter_tau=float(subcenter_tau),
            subcenter_div_weight=float(subcenter_div_weight),
            scale=32.0,
            margin_base=margin_base,
            t=3.0,
            lanbuda=float(lanbuda),
            init_bias=init_bias,
            chunk_size=32768,
            excluded_classes=excluded_classes,
            duration_margin_mode=duration_margin_mode,
        )
    else:
        init_bias = float(init_bias_override) if init_bias_override is not None else (-2.9012 if margin_base >= 0.28 else -1.5000)
        head = ChunkedAsymmetricSubCenterSphereFace2(
            in_features=embed_dim,
            num_classes=num_classes,
            sub_k=sub_k,
            scale=32.0,
            margin_base=margin_base,
            t=3.0,
            lanbuda=float(lanbuda),
            init_bias=init_bias,
            chunk_size=32768,
            excluded_classes=excluded_classes,
        )

    with torch.no_grad():
        if (
            prev_sd is not None
            and "projection.weight" in prev_sd
            and purge_speed_perturb_subcenters_flag
        ):
            eff_p = float(new_subcenter_perturb) if (new_subcenter_perturb is not None and float(new_subcenter_perturb) >= 0.0) else 0.12
            w_purged = purge_speed_perturb_subcenters(
                prev_sd["projection.weight"].float(),
                num_classes=num_classes,
                src_layout="auto",
                target_sub_k=sub_k,
                new_perturb_std=eff_p,
                seed=20261217,
                target_dim=embed_dim,
            )
            head.weight.copy_(w_purged)
        elif (
            prev_sd is not None
            and "projection.weight" in prev_sd
            and tuple(prev_sd["projection.weight"].shape) == tuple(head.weight.shape)
        ):
            head.weight.copy_(prev_sd["projection.weight"].float())
            if "projection.bias" in prev_sd and mode != "e4_stage3" and not auto_init_bias:
                head.bias.copy_(prev_sd["projection.bias"].float())
        elif arch != "b6_large":
            ptn_ckpt = torch.load(ptn_ckpt_path, map_location="cpu", weights_only=False)
            ptn_sd = ptn_ckpt["model"]
            w_ptn = ptn_sd["projection.weight"].float()
            n_ptn_spks = w_ptn.size(0) // 3
            if purge_speed_perturb_subcenters_flag:
                # Drop 0.9x/1.1x blocks entirely before expanding to sub_k (1 or 2)
                w_ptn_clean = w_ptn[:n_ptn_spks]
                base_layout = "single_center"
            else:
                w_ptn_clean = w_ptn
                base_layout = "ptn115_blocked"
            has_new_classes = any(int(i) < 0 for i in class_to_ptn)
            if has_new_classes or newclass_centroids_path is not None:
                use_target_norm = (
                    float(head_target_norm)
                    if (head_target_norm is not None and float(head_target_norm) > 0.0)
                    else None
                )
                if new_subcenter_perturb is not None and float(new_subcenter_perturb) >= 0.0:
                    base_perturb = float(subcenter_perturb) if not purge_speed_perturb_subcenters_flag else float(new_subcenter_perturb)
                    new_perturb = float(new_subcenter_perturb)
                else:
                    base_perturb = float(subcenter_perturb) if subcenter_perturb > 0.0 else 0.02
                    new_perturb = None
                w_init = build_expanded_subcenter_weights(
                    base_proj_weight=w_ptn_clean,
                    num_ptn_speakers=n_ptn_spks,
                    class_to_ptn115_idx=class_to_ptn,
                    newclass_centroids=newclass_centroids_path,
                    sub_k=sub_k,
                    perturb_std=base_perturb,
                    seed=20261215,
                    normalize=(use_target_norm is None),
                    base_layout=base_layout,
                    newclass_speaker_names=spk_meta.get("new_class_speakers"),
                    center_new_by_corpus=True,
                    center_gamma=float(center_gamma),
                    target_norm=use_target_norm,
                    new_perturb_std=new_perturb,
                )
            elif sub_k == 3 and not purge_speed_perturb_subcenters_flag:
                w_init = build_subcenter_weights_from_ptn115(w_ptn, n_ptn_spks, class_to_ptn)
                if subcenter_perturb > 0.0:
                    gen = torch.Generator(device=w_init.device).manual_seed(20261215)
                    w_view = w_init.view(num_classes, sub_k, -1)
                    norms = w_view.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    noise = torch.randn(
                        (num_classes, sub_k - 1, w_view.size(-1)),
                        generator=gen,
                        device=w_init.device,
                        dtype=w_init.dtype,
                    )
                    noise = F.normalize(noise, dim=-1) * (float(subcenter_perturb) * norms[:, 1:, :])
                    w_view[:, 1:, :] = F.normalize(w_view[:, 1:, :] + noise, dim=-1) * norms[:, 1:, :]
                    w_init = w_view.reshape_as(w_init)
            else:
                idx = torch.as_tensor(class_to_ptn, dtype=torch.long)
                w_single = w_ptn[:n_ptn_spks][idx].contiguous()
                w_init = purge_speed_perturb_subcenters(
                    w_single,
                    num_classes=len(class_to_ptn),
                    src_layout="single",
                    target_sub_k=sub_k,
                    new_perturb_std=(float(new_subcenter_perturb) if new_subcenter_perturb is not None else 0.12),
                    seed=20261217,
                    target_dim=embed_dim,
                )
            if w_init.size(1) < embed_dim:
                padded = torch.zeros((w_init.size(0), embed_dim), dtype=w_init.dtype)
                padded[:, : w_init.size(1)] = w_init
                w_init = padded
            head.weight.copy_(w_init)

    # Enable Batch Renorm + SyncBN for varlen modes
    if mode != "e1_fixed5s":
        n_br = enable_batch_renorm_(
            backbone,
            predicate=_varlen_batch_renorm_predicate,
            rmax=1.5,
            dmax=0.5,
            enabled=True,
        )
        if arch != "b6_large":
            assert n_br == 9, f"Expected exact 9 BatchRenorm layers on B6, got {n_br}"
        if sync_bn_mode == "post_pool":
            n_sb = enable_post_pool_sync_bn_(backbone, exact_names=("bn",), enabled=(world_size > 1))
            assert n_sb == 1, f"Expected exact 1 post-ASTP SyncBN layer on B6, got {n_sb}"
        else:
            n_sb = enable_sync_bn_(backbone, mode=sync_bn_mode, enabled=(world_size > 1))
            assert n_sb >= 1, f"Expected >=1 SyncBN layer for mode={sync_bn_mode}, got {n_sb}"
        set_bn_momentum_scale_(backbone, float(slow_bn_momentum))

    if enable_spec_aug:
        enable_masked_spec_aug_(backbone, min_valid_frames=100)

    dom_head = (
        DomainAdversarialHead(embed_dim=embed_dim, num_domains=int(domain_adv_num_domains))
        if int(domain_adv_num_domains) > 0
        else None
    )
    return CombinedModel(backbone, head, domain_adv_head=dom_head), num_classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["e1_fixed5s", "e2_varlen", "e3_distill", "e4_stage3"])
    ap.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    ap.add_argument("--ptn-ckpt", type=Path, default=DEFAULT_PTN_CKPT)
    ap.add_argument("--ptn-cfg", type=Path, default=DEFAULT_PTN_CFG)
    ap.add_argument("--lm1-ckpt", type=Path, default=DEFAULT_LM1_CKPT)
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--steps-per-epoch", type=int, default=2500)
    ap.add_argument("--peak-lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=4e-5)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--fixed5s-batch", type=int, default=48)
    ap.add_argument("--bucket-scale", type=float, default=1.0)
    ap.add_argument("--min-bucket-bsz", type=int, default=4, help="Minimum per-rank microbatch size per bucket (default 4)")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--kd-scale", type=float, default=4.0)
    ap.add_argument("--enable-ema-distill", action="store_true", help="Use online Anchor-1 ema_backbone self-distillation in e3_distill")
    ap.add_argument("--ema-decay", type=float, default=0.999, help="EMA decay for ema_backbone")
    ap.add_argument("--head-lr-mult", type=float, default=1.0)
    ap.add_argument("--base-head-lr-mult", type=float, default=None, help="Optional separate LR multiplier for PTN base head rows (< new_class_start * sub_k)")
    ap.add_argument("--center-gamma", type=float, default=0.50, help="Soft partial per-corpus centering gamma for new-class warmstart")
    ap.add_argument("--head-target-norm", type=float, default=0.355, help="Target weight norm for new-class head slots (<=0.0 for legacy unit norm=1.0)")
    ap.add_argument("--new-subcenter-perturb", type=float, default=0.15, help="Orthogonal K=3 perturbation std for new classes (leaving PTN base untouched when --subcenter-perturb=0)")
    ap.add_argument("--lanbuda", type=float, default=0.7)
    ap.add_argument("--init-bias", type=float, default=None, help="Optional override for SphereFace2 initial bias")
    ap.add_argument("--margin-base", type=float, default=None, help="Optional override for SphereFace2 margin_base (default 0.30 for e1/e4, 0.25 for e2/e3)")
    ap.add_argument("--bias-no-wd", action="store_true")
    ap.add_argument("--slow-bn-momentum", type=float, default=0.5)
    ap.add_argument("--no-bn-freeze", action="store_true", help="In e4_stage3 ep>=2, use slow BN momentum (0.15) instead of hard BN eval() freeze")
    ap.add_argument("--subcenter-perturb", type=float, default=0.0)
    ap.add_argument("--spk-temp-alpha", type=float, default=0.65, help="Speaker sampling temperature exponent (0.65 for V2, 0.75 for V3.1)")
    ap.add_argument("--stage3-long-weight", type=float, default=0.67, help="Long microbatch loss weight in e4_stage3 (short gets 1 - w)")
    ap.add_argument("--aug-file-lists", type=Path, default=None, help="Optional path to aug_file_lists JSON (e.g. varlen_v3_index/aug_file_lists_v3.json)")
    ap.add_argument("--resume", type=Path, default=None, help="Resume full training state from last_state.pt")
    ap.add_argument("--save-state-every", type=int, default=500, help="Save rolling last_state.pt every N steps")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--v4-clean-dir", type=Path, default=None, help="Optional V4 clean overlay dir.")
    ap.add_argument("--v4-prep-dir", type=Path, default=None, help="Optional V4 8-GPU prep dir.")
    ap.add_argument("--enable-v4-augs", action="store_true", help="Enable V4 long-clip RTC-50pct/farfield/overlap/AEC augs.")
    ap.add_argument("--enable-v3-augs", action="store_true", help="Enable V3 rtc_digital_zero & whisper_low_rms augs")
    ap.add_argument("--enable-spec-aug", action="store_true", help="Enable length-adaptive MaskedSpecAug (T_valid >= 1.0s)")
    ap.add_argument("--newclass-centroids", type=Path, default=None, help="Path to newclass_centroids.pt for V3 head init")
    ap.add_argument("--domain-ratios", type=str, default=None, help="Comma-separated domain ratios (e.g. 0.15,0.30,0.12,0.18,0.15,0.10)")
    ap.add_argument("--allow-no-loo", action="store_true", help="Only for synthetic CPU tests without LOO store")
    # V4 Architecture, SubCenter/Loss Overhaul, Domain Decorrelation & Training Physics flags
    ap.add_argument("--arch", default="legacy", choices=["legacy", "b6_vnext", "b6_large"], help="Backbone architecture family")
    ap.add_argument("--embed-dim", type=int, default=None, help="Override embedding dimension (e.g. 256 for B6-vNext-256D / B6-Large)")
    ap.add_argument("--gated-cmn", action="store_true", help="Enable short-duration gated CMN in TFMelBanks")
    ap.add_argument("--cmn-half-frames", type=float, default=40.0, help="Half-saturation frame count T_half for gated CMN (40 = 0.40s)")
    ap.add_argument("--fix-mel-grid", action="store_true", help="Fix 31.25Hz Nyquist grid drift in get_filterbanks")
    ap.add_argument("--use-freq-pos-enc", action="store_true", help="Enable zero-init learnable Frequency Positional Encoding")
    ap.add_argument("--adaptive-tcm", action="store_true", help="Enable stride-adaptive zero-init local 1D context in TimeContextBlock1d")
    ap.add_argument("--loss-type", default="sphereface2", choices=["sphereface2", "aam"], help="Classification loss type")
    ap.add_argument("--sub-k", type=int, default=None, help="Override SubCenter K (e.g. 1 for clean AAM/SF2 or 2 for LSE soft subcenters)")
    ap.add_argument("--subcenter-pool", default="max", choices=["max", "lse"], help="SubCenter pooling: max (legacy) or lse (LogSumExp soft)")
    ap.add_argument("--subcenter-tau", type=float, default=0.10, help="Temperature tau for LSE soft-subcenter pooling")
    ap.add_argument("--subcenter-div-weight", type=float, default=0.0, help="Orthogonal subcenter diversity regularization weight (for K>=2)")
    ap.add_argument("--purge-speed-perturb-subcenters", action="store_true", help="Drop frozen 0.9x/1.1x speed-perturb ghost subcenters (k=1,2) on load")
    ap.add_argument("--auto-init-bias", action="store_true", help="Auto-solve analytical equilibrium init_bias from (s, m, N_active, K)")
    ap.add_argument("--margin-start", type=float, default=None, help="Linear margin ramp start value -> --margin-base over --margin-ramp-frac")
    ap.add_argument("--margin-ramp-frac", type=float, default=0.20, help="Fraction of total steps for linear margin ramp")
    ap.add_argument("--duration-margin-mode", default="legacy", choices=["legacy", "v4_bucket"], help="Duration margin scaling (v4_bucket: b0=0.65m, b1=0.80m, b2+=1.0m)")
    ap.add_argument("--domain-adv-weight", type=float, default=0.0, help="Weight of GRL Domain/Language Adversarial loss (0.0 = disabled)")
    ap.add_argument("--domain-ortho-weight", type=float, default=0.0, help="Weight of Batch+Prototype Domain-Mean Orthogonalization loss (0.0 = disabled)")
    ap.add_argument("--num-domains", type=int, default=6, help="Number of domains for GRL / domain-mean orthogonalization")
    ap.add_argument("--clip-backbone", type=float, default=None, help="Split grad clip max-norm for backbone (e.g. 3.0)")
    ap.add_argument("--clip-head", type=float, default=None, help="Split grad clip max-norm for projection head (e.g. 10.0)")
    ap.add_argument("--sync-bn", default="post_pool", choices=["post_pool", "1d", "all"], help="SyncBN scope across DDP ranks")
    ap.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps (scales effective microbatch for b6-b8 stability)")
    ap.add_argument("--ema-warmup", action="store_true", help="Enable EMA warmup ramp min(decay, (1+step)/(10+step))")
    ap.add_argument("--ema-copy-bn-buffers", action="store_true", help="Copy BN running buffers directly from live backbone instead of double-EMA")
    ap.add_argument("--ema-v4", action="store_true", help="Shorthand enabling --ema-warmup + --ema-copy-bn-buffers + EMA tracking")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=2))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    centroid_dir = args.index_dir / "lm1_loo_centroids"
    excl_dups = load_excluded_dup_classes(
        centroid_dir,
        index_dir=args.index_dir,
        extra_dirs=[args.v4_clean_dir, args.v4_prep_dir],
    )

    index = VarLenArrowIndex(
        args.index_dir / "varlen_index.arrow",
        excluded_classes=excl_dups,
        allow_singing_b2=False,
        allow_gray_b3=False,
        v4_clean_dir=args.v4_clean_dir,
        v4_prep_dir=args.v4_prep_dir,
    )
    if rank == 0 and index.v4_overlay_stats:
        print(f"[V4 Overlays] excl_dups={len(excl_dups)} stats={index.v4_overlay_stats}", flush=True)
    need_distill = args.mode in ("e3_distill", "e4_stage3")
    enable_kd = bool(need_distill and args.kd_scale > 0.0)
    loo_ready = (centroid_dir / "spk_total_sum.npy").exists()
    if enable_kd and not args.enable_ema_distill and not loo_ready and not args.allow_no_loo:
        raise FileNotFoundError(
            f"LOO centroids required for {args.mode} not found in {centroid_dir}. "
            "Wait for extract_lm1_loo_centroids.py to complete."
        )
    loo_store = LOOCentroidStore(centroid_dir) if (enable_kd and loo_ready) else None
    aug_cache_path = args.aug_file_lists if args.aug_file_lists is not None else DEFAULT_AUG_CACHE
    aug = None if args.no_aug else ClassroomAugmentor(
        aug_cache=aug_cache_path,
        enable_classroom_channel=(args.mode != "e1_fixed5s"),
        stage3_gentle_long=(args.mode == "e4_stage3"),
        enable_v3_augs=args.enable_v3_augs,
        enable_v4_augs=args.enable_v4_augs,
    )
    ds_mode = "fixed5s" if args.mode == "e1_fixed5s" else ("varlen_distill" if enable_kd else "varlen")
    audio_ds = VarLenAudioDataset(
        index=index,
        mode=ds_mode,
        augmentor=aug,
        loo_store=loo_store,
        enable_kd=enable_kd,
    )

    spk2idx_path = args.index_dir / "spk2idx.json"
    with open(spk2idx_path, "r", encoding="utf-8") as f:
        spk_meta_hdr = json.load(f)
    total_num_classes = int(spk_meta_hdr["num_classes"])
    new_class_start = int(spk_meta_hdr.get("new_class_start", total_num_classes))
    dead_class_ids = compute_dead_class_ids(index, total_num_classes)
    head_excluded_classes = sorted(excl_dups | dead_class_ids)

    grad_accum = max(1, int(args.grad_accum_steps))
    eff_slow_bn = float(args.slow_bn_momentum) / float(grad_accum)
    model, num_classes = init_model_from_ptn115(
        mode=args.mode,
        ptn_ckpt_path=args.ptn_ckpt,
        ptn_cfg_path=args.ptn_cfg,
        spk2idx_path=spk2idx_path,
        init_backbone_from=args.init_from,
        world_size=world_size,
        lanbuda=args.lanbuda,
        slow_bn_momentum=eff_slow_bn,
        subcenter_perturb=args.subcenter_perturb,
        newclass_centroids_path=args.newclass_centroids,
        enable_spec_aug=args.enable_spec_aug,
        excluded_classes=head_excluded_classes,
        init_bias_override=args.init_bias,
        margin_base_override=(args.margin_start if args.margin_start is not None else args.margin_base),
        center_gamma=args.center_gamma,
        head_target_norm=(args.head_target_norm if args.head_target_norm > 0.0 else None),
        new_subcenter_perturb=args.new_subcenter_perturb,
        arch=args.arch,
        embed_dim_override=args.embed_dim,
        gated_cmn=args.gated_cmn,
        cmn_half_frames=args.cmn_half_frames,
        fix_mel_grid=args.fix_mel_grid,
        use_freq_pos_enc=args.use_freq_pos_enc,
        adaptive_tcm=args.adaptive_tcm,
        loss_type=args.loss_type,
        sub_k_override=args.sub_k,
        subcenter_pool=args.subcenter_pool,
        subcenter_tau=args.subcenter_tau,
        subcenter_div_weight=args.subcenter_div_weight,
        purge_speed_perturb_subcenters_flag=args.purge_speed_perturb_subcenters,
        auto_init_bias=args.auto_init_bias,
        duration_margin_mode=args.duration_margin_mode,
        sync_bn_mode=args.sync_bn,
        domain_adv_num_domains=(args.num_domains if args.domain_adv_weight > 0.0 else 0),
    )
    target_margin_base = float(args.margin_base) if args.margin_base is not None else (
        0.30 if args.mode in ("e1_fixed5s", "e4_stage3") else 0.25
    )
    model = model.to(device)
    # Initialize gated CMN global log-mel mean from real speech stats (prevents zero-init DC shock!)
    spec_mod = getattr(model.backbone, "spec", None)
    if (
        args.gated_cmn
        and spec_mod is not None
        and getattr(spec_mod, "gated_cmn", False)
        and (args.resume is None or not args.resume.exists())
        and float(spec_mod.cmn_global_mean.abs().max().item()) == 0.0
    ):
        if rank == 0:
            import soundfile as sf
            cal_wavs = []
            valid_rows = np.nonzero(index.valid_mask & (index.dur_ms >= 2000))[0]
            if len(valid_rows) > 0:
                rng_cal = np.random.default_rng(20261217)
                picks = rng_cal.choice(valid_rows, size=min(64, len(valid_rows)), replace=False)
                p_col = index.table["audio_path"]
                for r in picks:
                    try:
                        w_np, sr_w = sf.read(p_col[int(r)].as_py(), dtype="float32", always_2d=False)
                        if w_np.ndim > 1:
                            w_np = w_np.mean(axis=-1)
                        if sr_w == 16000 and len(w_np) >= 16000:
                            cal_wavs.append(torch.from_numpy(w_np[:48000]))
                    except Exception:
                        continue
            if cal_wavs:
                g_mean = estimate_speech_logmel_mean(spec_mod, cal_wavs, device=device)
                spec_mod.init_cmn_global_mean_(g_mean)
                print(
                    f"[GatedCMN] Initialized cmn_global_mean from {len(cal_wavs)} real utterances "
                    f"(mean={float(g_mean.mean()):.3f}, min={float(g_mean.min()):.3f}, max={float(g_mean.max()):.3f})",
                    flush=True,
                )
        if world_size > 1:
            dist.broadcast(spec_mod.cmn_global_mean.data, src=0)
    register_base_head_grad_hook(
        model.projection,
        new_class_start=new_class_start,
        sub_k=model.projection.sub_k,
        base_head_lr_mult=args.base_head_lr_mult,
        head_lr_mult=args.head_lr_mult,
    )

    param_groups = build_optimizer_param_groups(
        model,
        weight_decay=args.weight_decay,
        head_lr_mult=args.head_lr_mult,
        bias_no_wd=args.bias_no_wd,
    )
    optimizer = torch.optim.SGD(
        param_groups,
        lr=args.peak_lr,
        momentum=0.9,
        nesterov=True,
    )

    ema_backbone = None
    lm1_teacher = None
    use_ema_warmup = bool(args.ema_warmup or args.ema_v4)
    use_ema_copy_bn = bool(args.ema_copy_bn_buffers or args.ema_v4)
    if args.mode == "e4_stage3" or args.ema_v4 or (args.mode == "e3_distill" and args.enable_ema_distill and args.kd_scale > 0.0):
        ema_backbone = copy.deepcopy(model.backbone).eval()
        if hasattr(getattr(ema_backbone, "spec", None), "specaug"):
            ema_backbone.spec.specaug = nn.Identity()
        for p in ema_backbone.parameters():
            p.requires_grad_(False)
    elif args.mode == "e3_distill" and args.kd_scale > 0.0 and args.lm1_ckpt.exists():
        lm1_teacher = load_frozen_backbone(args.ptn_cfg, args.lm1_ckpt, device)

    total_steps = args.epochs * args.steps_per_epoch
    global_step = 0
    start_epoch = 1
    resume_step_in_epoch = 0
    is_paired = (args.mode != "e1_fixed5s")
    log_file = args.out_dir / "train_metrics.jsonl"

    if args.resume is not None and args.resume.exists():
        r_ep, r_st, r_gs = load_rolling_state(args.resume, model, optimizer, ema_backbone)
        global_step = r_gs
        if r_st >= args.steps_per_epoch:
            start_epoch = r_ep + 1
            resume_step_in_epoch = 0
        else:
            start_epoch = r_ep
            resume_step_in_epoch = r_st
        if rank == 0:
            prepare_metrics_log(log_file, resume_global_step=global_step)
            print(
                f"[Resumed] {args.resume} -> start_epoch={start_epoch} "
                f"resume_step_in_epoch={resume_step_in_epoch} global_step={global_step}",
                flush=True,
            )
    elif rank == 0:
        prepare_metrics_log(log_file, resume_global_step=None)

    if world_size > 1:
        ddp_model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            broadcast_buffers=False,
        )
    else:
        ddp_model = model

    if rank == 0:
        print(
            f"[Start {args.mode}] world_size={world_size} classes={num_classes} excl_dups={len(excl_dups)} "
            f"dead_classes={len(dead_class_ids)} head_excluded={len(head_excluded_classes)} "
            f"ds_mode={ds_mode} enable_kd={enable_kd} loo_store={loo_store is not None} "
            f"a1_teacher={'ema' if ema_backbone else ('lm1' if lm1_teacher else 'none')} "
            f"ema_decay={args.ema_decay} spk_temp_alpha={args.spk_temp_alpha} "
            f"steps={total_steps} peak_lr={args.peak_lr} fixed5s_batch={args.fixed5s_batch}",
            flush=True,
        )

    for ep in range(start_epoch, args.epochs + 1):
        t_ep = time.time()
        parsed_dom_ratios = (
            tuple(float(x.strip()) for x in args.domain_ratios.split(",") if x.strip())
            if args.domain_ratios
            else None
        )
        mbs = build_epoch_microbatches(
            index=index,
            mode=args.mode,
            epoch=ep,
            steps_per_epoch=args.steps_per_epoch * grad_accum,
            rank=rank,
            world_size=world_size,
            fixed5s_batch=args.fixed5s_batch,
            bucket_scale=args.bucket_scale,
            min_bucket_bsz=args.min_bucket_bsz,
            domain_ratios=parsed_dom_ratios,
            spk_temp_alpha=args.spk_temp_alpha,
        )
        base_n_micro = 2 if is_paired else 1
        n_micro = base_n_micro * grad_accum
        skip_steps = resume_step_in_epoch if ep == start_epoch else 0
        skip_mbs = skip_steps * n_micro
        active_mbs = mbs[skip_mbs:]

        flat_specs = []
        batch_indices = []
        offset = 0
        for mb in active_mbs:
            flat_specs.extend(mb)
            batch_indices.append(list(range(offset, offset + len(mb))))
            offset += len(mb)

        step_ds = StepBatchDataset(audio_ds, flat_specs)
        dl = DataLoader(
            step_ds,
            batch_sampler=batch_indices,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_microbatch,
        )

        ddp_model.train()
        if args.mode == "e4_stage3":
            if ep == 1:
                set_bn_momentum_scale_(model.backbone, 0.25 / float(grad_accum))
            elif args.no_bn_freeze:
                set_bn_momentum_scale_(model.backbone, 0.15 / float(grad_accum))
            else:
                for m in model.backbone.modules():
                    if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                        m.eval()

        dl_iter = iter(dl)
        clip_bb_hits = 0.0
        clip_hd_hits = 0.0
        clip_window_steps = 0
        for st in range(skip_steps + 1, args.steps_per_epoch + 1):
            lr = cosine_warmup_lr(global_step, total_steps, args.warmup_steps, args.peak_lr, args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

            cur_margin = compute_ramped_margin(
                global_step=global_step,
                total_steps=total_steps,
                margin_target=target_margin_base,
                margin_start=args.margin_start,
                ramp_frac=args.margin_ramp_frac,
            )
            if hasattr(model.projection, "set_margin_base"):
                model.projection.set_margin_base(cur_margin, track_bias_equilibrium=bool(args.auto_init_bias))

            optimizer.zero_grad(set_to_none=True)

            step_loss_sf2 = 0.0
            step_loss_kd = 0.0
            step_loss_dom_adv = 0.0
            step_loss_dom_ortho = 0.0
            step_pos_cos = 0.0
            grl_alpha = grl_schedule(float(global_step) / float(max(1, total_steps)))

            for m_i in range(n_micro):
                batch = next(dl_iter)
                wav = batch["wav"].to(device, non_blocking=True)
                lengths = batch["lengths"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                dom_ids = batch["domain_id"].to(device, non_blocking=True)
                durs = batch["dur_s"].to(device, non_blocking=True)
                t_scale = batch["tier_scale"].to(device, non_blocking=True)
                s_wt = batch["sample_weight"].to(device, non_blocking=True)
                anc_emb = batch["anchor_emb"].to(device, non_blocking=True)
                has_anc = batch["has_anchor"].to(device, non_blocking=True)
                a1_wav = batch["anchor1_wav"]
                a1_len = batch["anchor1_len"]

                # Compute online Anchor 1 embeddings for the 35% decoupled / single-rec fallback items
                a1_teacher = ema_backbone if ema_backbone is not None else lm1_teacher
                if enable_kd and a1_teacher is not None and (a1_len > 0).any():
                    need_a1 = a1_len > 0
                    max_l1 = int(a1_len[need_a1].max().item())
                    a1_w_gpu = a1_wav[need_a1, :max_l1].to(device, non_blocking=True)
                    a1_l_gpu = a1_len[need_a1].to(device, non_blocking=True)
                    with torch.no_grad():
                        with torch.amp.autocast(
                            device_type=device.type,
                            dtype=torch.bfloat16,
                            enabled=(device.type == "cuda"),
                        ):
                            e_a1 = a1_teacher(a1_w_gpu, lengths=a1_l_gpu)
                    e_a1 = F.normalize(e_a1.float(), dim=-1)
                    need_a1_gpu = need_a1.to(device, non_blocking=True)
                    anc_emb = anc_emb.clone()
                    has_anc = has_anc.clone()
                    anc_emb[need_a1_gpu] = e_a1
                    has_anc[need_a1_gpu] = True

                if args.mode == "e4_stage3" and base_n_micro == 2:
                    lw = float(args.stage3_long_weight)
                    pair_weight = lw if (wav.size(1) > 32000) else (1.0 - lw)
                    mb_weight = pair_weight / float(grad_accum)
                else:
                    mb_weight = 1.0 / float(n_micro)

                use_nosync = (world_size > 1) and (m_i < n_micro - 1)
                sync_ctx = ddp_model.no_sync() if use_nosync else torch.enable_grad()
                with sync_ctx:
                    len_arg = None if args.mode == "e1_fixed5s" else lengths
                    dur_arg = durs if (need_distill or args.duration_margin_mode == "v4_bucket") else None
                    tier_arg = t_scale if need_distill else None
                    emb, pos_cos, loss_sf2 = ddp_model(
                        wav,
                        labels,
                        lengths=len_arg,
                        durations_sec=dur_arg,
                        tier_scales=tier_arg,
                        sample_weights=s_wt,
                        use_bf16=(device.type == "cuda"),
                    )
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        if enable_kd and has_anc.any():
                            loss_kd = dual_anchor_and_relational_distill_loss(
                                emb.float(),
                                anc_emb.float(),
                                durs,
                                has_anc,
                                kd_scale=args.kd_scale,
                                rel_weight=0.25,
                            )
                        else:
                            loss_kd = loss_sf2.new_zeros(())

                        if args.domain_adv_weight > 0.0 and model.domain_adv_head is not None:
                            loss_dom_adv = float(args.domain_adv_weight) * model.domain_adv_head(
                                emb.float(),
                                dom_ids,
                                grl_alpha=grl_alpha,
                                sample_weights=s_wt,
                            )
                        else:
                            loss_dom_adv = loss_sf2.new_zeros(())

                        if args.domain_ortho_weight > 0.0:
                            loss_dom_ortho = float(args.domain_ortho_weight) * domain_mean_orthogonalization_loss(
                                emb.float(),
                                dom_ids,
                                projection_weight=model.projection.weight,
                                labels=labels,
                                sub_k=model.projection.sub_k,
                                num_domains=args.num_domains,
                                sync_ddp=(world_size > 1),
                            )
                        else:
                            loss_dom_ortho = loss_sf2.new_zeros(())

                        micro_loss = (loss_sf2 + loss_kd + loss_dom_adv + loss_dom_ortho) * mb_weight

                    if not torch.isfinite(micro_loss):
                        raise RuntimeError(
                            f"Non-finite loss detected at ep={ep} step={st}: "
                            f"sf2={loss_sf2.item()} kd={loss_kd.item()} "
                            f"dom_adv={loss_dom_adv.item()} dom_ortho={loss_dom_ortho.item()}"
                        )
                    micro_loss.backward()

                step_loss_sf2 += float(loss_sf2.item()) * mb_weight
                step_loss_kd += float(loss_kd.item()) * mb_weight
                step_loss_dom_adv += float(loss_dom_adv.item()) * mb_weight
                step_loss_dom_ortho += float(loss_dom_ortho.item()) * mb_weight
                step_pos_cos += float(pos_cos.mean().item()) * mb_weight

            grad_norm, gn_bb, gn_hd, clipped_bb, clipped_hd = clip_split_grad_norms(
                model,
                grad_clip=args.grad_clip,
                clip_backbone=args.clip_backbone,
                clip_head=args.clip_head,
            )
            clip_bb_hits += clipped_bb
            clip_hd_hits += clipped_hd
            clip_window_steps += 1
            optimizer.step()
            global_step += 1

            if ema_backbone is not None:
                update_ema_backbone_(
                    ema_backbone,
                    model.backbone,
                    decay=float(args.ema_decay),
                    step=global_step,
                    use_warmup=use_ema_warmup,
                    copy_bn_buffers=use_ema_copy_bn,
                )

            if (
                args.save_state_every > 0
                and global_step % args.save_state_every == 0
                and st < args.steps_per_epoch
            ):
                if world_size > 1:
                    sync_bn_running_stats_(model.backbone)
                    if ema_backbone is not None:
                        sync_bn_running_stats_(ema_backbone)
                    dist.barrier()
                if rank == 0:
                    save_rolling_state(
                        args.out_dir / "last_state.pt",
                        model=model,
                        optimizer=optimizer,
                        ema_backbone=ema_backbone,
                        epoch=ep,
                        step_in_epoch=st,
                        global_step=global_step,
                        mode=args.mode,
                    )
                if world_size > 1:
                    dist.barrier()

            if st % args.log_interval == 0 or st == 1 or st == args.steps_per_epoch:
                clip_rate_bb = clip_bb_hits / float(max(1, clip_window_steps))
                clip_rate_hd = clip_hd_hits / float(max(1, clip_window_steps))
                clip_bb_hits = 0.0
                clip_hd_hits = 0.0
                clip_window_steps = 0
                reduced = all_reduce_metrics_mean(
                    [
                        step_loss_sf2,
                        step_loss_kd,
                        step_loss_dom_adv,
                        step_loss_dom_ortho,
                        step_pos_cos,
                        grad_norm,
                        gn_bb,
                        gn_hd,
                        clip_rate_bb,
                        clip_rate_hd,
                    ],
                    device=device,
                    world_size=world_size,
                )
                if rank == 0:
                    mem_gb = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
                    rec = {
                        "epoch": ep,
                        "step": st,
                        "global_step": global_step,
                        "lr": round(lr, 6),
                        "margin": round(cur_margin, 4),
                        "loss_sf2": round(reduced[0], 4),
                        "loss_kd": round(reduced[1], 4),
                        "loss_dom_adv": round(reduced[2], 4),
                        "loss_dom_ortho": round(reduced[3], 4),
                        "pos_cos": round(reduced[4], 4),
                        "grad_norm": round(reduced[5], 3),
                        "grad_norm_bb": round(reduced[6], 3),
                        "grad_norm_head": round(reduced[7], 3),
                        "clip_rate_bb": round(reduced[8], 4),
                        "clip_rate_head": round(reduced[9], 4),
                        "max_vram_gib": round(mem_gb, 2),
                        "elapsed_s": round(time.time() - t_ep, 1),
                    }
                    print(json.dumps(rec), flush=True)
                    with open(log_file, "a", encoding="utf-8") as lf:
                        lf.write(json.dumps(rec) + "\n")

        if world_size > 1:
            sync_bn_running_stats_(model.backbone)
            if ema_backbone is not None:
                sync_bn_running_stats_(ema_backbone)
            dist.barrier()
        if rank == 0:
            ckpt_out = args.out_dir / f"model_ep{ep}.pt"
            save_sd = {"backbone." + k: v.cpu() for k, v in model.backbone.state_dict().items()}
            save_sd.update({"projection." + k: v.cpu() for k, v in model.projection.state_dict().items()})
            payload = {"epoch": ep, "global_step": global_step, "mode": args.mode, "model": save_sd}
            if hasattr(model.backbone, "_v4_model_config"):
                payload["model_config"] = model.backbone._v4_model_config
            if ema_backbone is not None:
                payload["ema_backbone"] = {k: v.cpu() for k, v in ema_backbone.state_dict().items()}
            torch.save(payload, ckpt_out)
            save_rolling_state(
                args.out_dir / "last_state.pt",
                model=model,
                optimizer=optimizer,
                ema_backbone=ema_backbone,
                epoch=ep,
                step_in_epoch=args.steps_per_epoch,
                global_step=global_step,
                mode=args.mode,
            )
            print(f"[Saved] {ckpt_out}", flush=True)
        if world_size > 1:
            dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
