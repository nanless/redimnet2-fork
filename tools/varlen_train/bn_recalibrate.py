#!/usr/bin/env python3
"""Forward-only Multi-Duration BN Running-Stats Recalibration for ReDimNet2 B6.

Runs --steps forward-only no_grad passes across paired short+long clean/classroom batches
with masked BN updates (BatchRenorm disabled during pure recalibration, cumulative moving
average across recalibration steps, synced across DDP ranks on post-ASTP bn) and saves a
new checkpoint with recalibrated running_mean/running_var (weights untouched).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from redimnet2.redimnet2 import ReDimNet2Wrap
from redimnet2.layers.masking import (
    MaskedBatchNorm1d,
    MaskedBatchNorm2d,
    enable_batch_renorm_,
    enable_post_pool_sync_bn_,
)
from tools.varlen_train.augs_classroom import ClassroomAugmentor
from tools.varlen_train.dataset_varlen import VarLenArrowIndex, VarLenAudioDataset, load_excluded_dup_classes
from tools.varlen_train.train_varlen_ddp import (
    DEFAULT_INDEX_DIR,
    DEFAULT_PTN_CFG,
    StepBatchDataset,
    build_epoch_microbatches,
    collate_microbatch,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-ckpt", type=Path, required=True)
    ap.add_argument("--cfg", type=Path, default=DEFAULT_PTN_CFG)
    ap.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    ap.add_argument("--steps", type=int, default=1000, help="Paired steps (2 microbatches each -> 2000 forward passes)")
    ap.add_argument("--bucket-scale", type=float, default=0.85)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--use-ema", action="store_true", help="Recalibrate ema_backbone if present in ckpt")
    ap.add_argument("--clean-bn", action="store_true", help="Use clean real speech (no synthetic distortion) + Stage-3 balanced durations for BN stats")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=1))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    backbone = ReDimNet2Wrap(**cfg["model_args"])
    if args.use_ema and isinstance(ckpt, dict) and "ema_backbone" in ckpt:
        b_sd = ckpt["ema_backbone"]
    else:
        raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        b_sd = {k.replace("backbone.", "", 1): v for k, v in raw.items() if k.startswith("backbone.")}
        if not b_sd:
            b_sd = raw
    res = backbone.load_state_dict(b_sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys

    # Disable BatchRenorm clamping & reset BN buffers for clean cumulative moving average recalibration
    enable_batch_renorm_(backbone, predicate=lambda _n, _m: True, enabled=False)
    enable_post_pool_sync_bn_(backbone, exact_names=("bn",), enabled=(world_size > 1))
    for m in backbone.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()
            m.momentum = None  # Exact cumulative moving average over all 2*steps batches
    backbone = backbone.to(device).train()

    excl_dups = load_excluded_dup_classes(args.index_dir / "lm1_loo_centroids", index_dir=args.index_dir)
    index = VarLenArrowIndex(args.index_dir / "varlen_index.arrow", excluded_classes=excl_dups)
    aug = None if args.clean_bn else ClassroomAugmentor(enable_classroom_channel=True)
    audio_ds = VarLenAudioDataset(index=index, mode="varlen", augmentor=aug, loo_store=None)

    mbs = build_epoch_microbatches(
        index=index,
        mode="e4_stage3" if args.clean_bn else "e2_varlen",
        epoch=99,
        steps_per_epoch=args.steps,
        rank=rank,
        world_size=world_size,
        bucket_scale=args.bucket_scale,
    )
    flat_specs, batch_indices, off = [], [], 0
    for mb in mbs:
        flat_specs.extend(mb)
        batch_indices.append(list(range(off, off + len(mb))))
        off += len(mb)
    dl = DataLoader(
        StepBatchDataset(audio_ds, flat_specs),
        batch_sampler=batch_indices,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_microbatch,
    )

    t0 = time.time()
    with torch.no_grad():
        for i, batch in enumerate(dl, 1):
            wav = batch["wav"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = backbone(wav, lengths=lengths)
            if rank == 0 and (i % 200 == 0 or i == len(batch_indices)):
                print(f"[BN Recal] pass={i}/{len(batch_indices)} elapsed={time.time()-t0:.1f}s", flush=True)

    # Average running_mean & running_var across all ranks so every GPU yields identical stats
    if world_size > 1:
        for m in backbone.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                if m.running_mean is not None:
                    dist.all_reduce(m.running_mean, op=dist.ReduceOp.AVG)
                if m.running_var is not None:
                    dist.all_reduce(m.running_var, op=dist.ReduceOp.AVG)
        dist.barrier()

    if rank == 0:
        args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        out_sd = {"backbone." + k: v.cpu() for k, v in backbone.state_dict().items()}
        payload = {
            "source_ckpt": str(args.ckpt),
            "bn_recalibrated_passes": len(batch_indices),
            "use_ema": args.use_ema,
            "model": out_sd,
        }
        torch.save(payload, args.out_ckpt)
        print(f"[Saved BN-recalibrated ckpt] {args.out_ckpt}", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
