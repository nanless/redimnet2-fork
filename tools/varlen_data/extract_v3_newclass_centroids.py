#!/usr/bin/env python3
"""Multi-GPU (8x/16x A800) Frozen Backbone New-Class Centroid Extractor for V3.

Computes L2-normalized class centroids for ALL new V3 classes (class_id >= new_class_start,
default 119274), sampling up to --max-clips-per-spk (default 16) random valid clips per
new speaker (round-robin across distinct recordings) and using full V3 audio preparation:
  - random single channel selection for multi-channel array audio (e.g. 3dspeaker 8ch)
  - clean polyphase resampling to 16kHz (e.g. 3dspeaker 48kHz)
  - active [active_start_ms, active_end_ms] slicing when needs_vad_trim=True (King-ASR-EN-Kid)
  - masked forward pass with real sample lengths (zero padding leak!)

Saves newclass_centroids.pt ([num_new_classes, 192] unit-norm FP32 centroids + provenance)
so subcenter_warmstart.py can zero-shock initialize the expanded [N_total * 3, 192] head.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import soundfile as sf
from scipy import signal
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from redimnet2.redimnet2 import ReDimNet2Wrap

DEFAULT_V3_INDEX_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index")
DEFAULT_BACKBONE_CKPT = Path(
    "/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e4_candidates/soup_50_e1_e4.pt"
)
DEFAULT_BACKBONE_CFG = Path(
    "/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/lm_config.yaml"
)


def prepare_v3_audio_segment(
    path: str,
    target_sr: int,
    needs_vad_trim: bool,
    active_start_ms: int,
    active_end_ms: int,
    vad_start_ms: int,
    vad_end_ms: int,
    max_samples: int,
    rng: random.Random,
    min_samples: int = 4000,
) -> Tuple[np.ndarray, int]:
    """Read audio cleanly with V3 multi-channel, resample, and VAD-trim semantics."""
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        return np.zeros(target_sr, dtype=np.float32), 0

    if wav.ndim > 1:
        ch = rng.randrange(wav.shape[1])
        wav = wav[:, ch]
    wav = np.asarray(wav, dtype=np.float32)

    if sr != target_sr:
        if sr <= 0:
            return np.zeros(target_sr, dtype=np.float32), 0
        g = math.gcd(int(sr), int(target_sr))
        wav = signal.resample_poly(wav, target_sr // g, int(sr) // g).astype(np.float32, copy=False)

    if not np.isfinite(wav).all() or len(wav) < min_samples:
        return np.zeros(target_sr, dtype=np.float32), 0

    if needs_vad_trim:
        a_s = max(0, min(len(wav), int(round(active_start_ms * target_sr / 1000.0))))
        a_e = max(a_s, min(len(wav), int(round(active_end_ms * target_sr / 1000.0))))
        if (a_e - a_s) >= min_samples:
            wav = wav[a_s:a_e]

    s_i = max(0, min(len(wav), int(round(vad_start_ms * target_sr / 1000.0))))
    e_i = max(s_i, min(len(wav), int(round(vad_end_ms * target_sr / 1000.0))))
    seg = wav[s_i:e_i] if (e_i - s_i) >= min_samples else wav

    if len(seg) > max_samples:
        off = (len(seg) - max_samples) // 2
        seg = seg[off : off + max_samples]
    if len(seg) < min_samples:
        return np.zeros(target_sr, dtype=np.float32), 0
    return np.ascontiguousarray(seg, dtype=np.float32), len(seg)


class NewClassClipDataset(Dataset):
    """Dataset yielding (local_new_class_idx, wav_np, valid_len)."""

    def __init__(
        self,
        rows: List[Tuple[int, str, bool, int, int, int, int, int]],
        max_sec: float = 6.0,
        sr: int = 16000,
    ):
        # Each tuple: (local_cls_idx, path, needs_vad_trim, active_s_ms, active_e_ms, vad_s_ms, vad_e_ms, seed)
        self.rows = rows
        self.max_samples = int(round(max_sec * sr))
        self.sr = sr

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        local_cls, path, needs_trim, a_s, a_e, v_s, v_e, seed = self.rows[idx]
        rng = random.Random(seed)
        seg, length = prepare_v3_audio_segment(
            path=path,
            target_sr=self.sr,
            needs_vad_trim=needs_trim,
            active_start_ms=a_s,
            active_end_ms=a_e,
            vad_start_ms=v_s,
            vad_end_ms=v_e,
            max_samples=self.max_samples,
            rng=rng,
            min_samples=int(0.25 * self.sr),
        )
        return local_cls, seg, length


def collate_newclass(batch):
    cls_ids = torch.tensor([b[0] for b in batch], dtype=torch.long)
    lens = torch.tensor([b[2] for b in batch], dtype=torch.long)
    max_l = max(int(lens.max().item()), 4000)
    wavs = torch.zeros((len(batch), max_l), dtype=torch.float32)
    for i, (_, w, ln) in enumerate(batch):
        if ln > 0:
            wavs[i, :ln] = torch.from_numpy(w[:ln])
    return cls_ids, wavs, lens


def load_frozen_backbone(cfg_path: Path, ckpt_path: Path, device: torch.device) -> ReDimNet2Wrap:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model = ReDimNet2Wrap(**cfg["model_args"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "ema_backbone" in ckpt and ckpt["ema_backbone"]:
        raw = ckpt["ema_backbone"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        raw = ckpt["model"]
    else:
        raw = ckpt
    sd = {k.replace("backbone.", "", 1): v for k, v in raw.items() if k.startswith("backbone.")}
    if not sd:
        sd = {k: v for k, v in raw.items() if not k.startswith("projection.")}
    res = model.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys, (
        f"Backbone load mismatch: missing={res.missing_keys[:5]}, unexpected={res.unexpected_keys[:5]}"
    )
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def select_newclass_clips(
    index_dir: Path,
    new_class_start: Optional[int] = None,
    max_clips_per_spk: int = 16,
    seed: int = 20261215,
) -> Tuple[List[Tuple[int, str, bool, int, int, int, int, int]], int, int, int]:
    """Select up to max_clips_per_spk random valid clips per new speaker (class_id >= new_class_start)."""
    spk_meta_path = index_dir / "spk2idx.json"
    with open(spk_meta_path, "r", encoding="utf-8") as f:
        spk_meta = json.load(f)

    num_total_classes = int(spk_meta["num_classes"])
    if new_class_start is None:
        new_class_start = int(spk_meta.get("new_class_start", spk_meta.get("num_ptn_classes", 119274)))
    num_new_classes = max(0, num_total_classes - new_class_start)

    arrow_path = index_dir / "varlen_index.arrow"
    with pa.memory_map(str(arrow_path), "r") as src:
        tbl = pa_ipc.open_file(src).read_all()

    col_names = set(tbl.column_names)
    cls_np = tbl["class_id"].to_numpy(zero_copy_only=False)
    sub_np = tbl["sub_tier"].to_numpy(zero_copy_only=False)
    sel_mask = (cls_np >= new_class_start) & (sub_np != 32) & (sub_np != 33)
    sel_indices = np.nonzero(sel_mask)[0]

    sub_tbl = tbl.take(pa.array(sel_indices, type=pa.int64()))
    cls_list = sub_tbl["class_id"].to_pylist()
    path_list = sub_tbl["audio_path"].to_pylist()
    rec_list = sub_tbl["rec_key"].to_pylist()
    vs_list = sub_tbl["vad_starts_ms"].to_pylist()
    ve_list = sub_tbl["vad_ends_ms"].to_pylist()
    dur_list = sub_tbl["dur_ms"].to_pylist()
    trim_list = sub_tbl["needs_vad_trim"].to_pylist() if "needs_vad_trim" in col_names else [False] * len(cls_list)
    as_list = sub_tbl["active_start_ms"].to_pylist() if "active_start_ms" in col_names else [0] * len(cls_list)
    ae_list = sub_tbl["active_end_ms"].to_pylist() if "active_end_ms" in col_names else dur_list

    # Group by (local_cls, rec_key)
    by_spk_rec: Dict[int, Dict[str, List[Tuple[str, bool, int, int, int, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for c, p, rk, vss, ves, dur_ms, n_trim, a_s, a_e in zip(
        cls_list, path_list, rec_list, vs_list, ve_list, dur_list, trim_list, as_list, ae_list
    ):
        local_c = int(c) - new_class_start
        if local_c < 0 or local_c >= num_new_classes:
            continue
        if vss and ves:
            best_i = max(range(len(vss)), key=lambda k: int(ves[k]) - int(vss[k]))
            v_s, v_e = int(vss[best_i]), int(ves[best_i])
        else:
            v_s, v_e = 0, int(dur_ms)
        by_spk_rec[local_c][str(rk or "")].append((str(p), bool(n_trim), int(a_s), int(a_e), v_s, v_e))

    rng = random.Random(seed)
    selected: List[Tuple[int, str, bool, int, int, int, int, int]] = []
    for local_c in sorted(by_spk_rec.keys()):
        rec_map = by_spk_rec[local_c]
        rec_keys = list(rec_map.keys())
        rng.shuffle(rec_keys)
        for rk in rec_keys:
            rng.shuffle(rec_map[rk])
        taken = 0
        layer = 0
        while taken < max_clips_per_spk:
            progressed = False
            for rk in rec_keys:
                lst = rec_map[rk]
                if layer < len(lst):
                    p, n_trim, a_s, a_e, v_s, v_e = lst[layer]
                    clip_seed = rng.randrange(1 << 60)
                    selected.append((local_c, p, n_trim, a_s, a_e, v_s, v_e, clip_seed))
                    taken += 1
                    progressed = True
                    if taken >= max_clips_per_spk:
                        break
            if not progressed:
                break
            layer += 1

    return selected, new_class_start, num_new_classes, num_total_classes


def extract_newclass_centroids(
    index_dir: Path,
    backbone_ckpt: Path,
    backbone_cfg: Path,
    out_path: Path,
    new_class_start: Optional[int] = None,
    max_clips_per_spk: int = 16,
    max_sec: float = 6.0,
    batch_size: int = 64,
    num_workers: int = 8,
    seed: int = 20261215,
    model_override: Optional[torch.nn.Module] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run (single-process or DDP) centroid extraction and save newclass_centroids.pt on rank 0."""
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    if device is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    rows, eff_start, num_new_classes, num_total_classes = select_newclass_clips(
        index_dir=index_dir,
        new_class_start=new_class_start,
        max_clips_per_spk=max_clips_per_spk,
        seed=seed,
    )
    my_rows = rows[rank::world_size]
    if rank == 0:
        print(
            f"[Rank 0] Selected {len(rows):,} clips for {num_new_classes:,} new classes "
            f"(class_id {eff_start}..{num_total_classes - 1}, world_size={world_size})",
            flush=True,
        )

    model = model_override if model_override is not None else load_frozen_backbone(backbone_cfg, backbone_ckpt, device)
    model.eval().to(device)
    embed_dim = int(getattr(model, "embed_dim", 192))

    local_sum = torch.zeros((num_new_classes, embed_dim), dtype=torch.float64, device=device)
    local_cnt = torch.zeros((num_new_classes,), dtype=torch.int64, device=device)

    if len(my_rows) > 0:
        ds = NewClassClipDataset(my_rows, max_sec=max_sec, sr=16000)
        dl = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_newclass,
            persistent_workers=(num_workers > 0),
        )
        use_bf16 = device.type == "cuda"
        done_clips = 0
        with torch.no_grad():
            for cls_ids, wavs, lens in dl:
                valid = lens > 0
                if not valid.any():
                    continue
                c_v = cls_ids[valid].to(device, non_blocking=True)
                w_v = wavs[valid].to(device, non_blocking=True)
                l_v = lens[valid].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    emb = model(w_v, lengths=l_v)
                emb = F.normalize(emb.float(), dim=-1).double()
                local_sum.index_add_(0, c_v, emb)
                local_cnt.index_add_(0, c_v, torch.ones_like(c_v, dtype=torch.int64))
                done_clips += int(c_v.numel())
                if rank == 0 and done_clips % max(batch_size * 50, 1) < batch_size:
                    print(f"[Rank 0] embedded {done_clips:,}/{len(my_rows):,} clips ({time.time() - t0:.1f}s)", flush=True)

    if is_dist and world_size > 1:
        dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_cnt, op=dist.ReduceOp.SUM)

    report: Dict[str, Any] = {}
    if rank == 0:
        sums_cpu = local_sum.cpu()
        cnts_cpu = local_cnt.cpu()
        norms = sums_cpu.norm(dim=-1, keepdim=True)
        valid_c = (cnts_cpu > 0) & (norms.squeeze(-1) > 1e-6)
        centroids = torch.zeros((num_new_classes, embed_dim), dtype=torch.float32)
        if valid_c.any():
            centroids[valid_c] = (sums_cpu[valid_c] / norms[valid_c]).float()
        missing_idx = torch.nonzero(~valid_c, as_tuple=False).squeeze(1).tolist()
        if missing_idx:
            gen = torch.Generator().manual_seed(seed + 999)
            rand_v = F.normalize(torch.randn((len(missing_idx), embed_dim), generator=gen), dim=-1)
            centroids[torch.tensor(missing_idx, dtype=torch.long)] = rand_v

        assert torch.isfinite(centroids).all(), "Non-finite centroid detected!"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "centroids": centroids,
            "counts": cnts_cpu.to(torch.int32),
            "new_class_start": int(eff_start),
            "num_new_classes": int(num_new_classes),
            "num_total_classes": int(num_total_classes),
            "embed_dim": int(embed_dim),
            "backbone_ckpt": str(backbone_ckpt),
            "index_dir": str(index_dir),
            "max_clips_per_spk": int(max_clips_per_spk),
            "missing_local_indices": missing_idx,
        }
        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        torch.save(payload, tmp_out)
        os.replace(tmp_out, out_path)

        report = {
            "elapsed_sec": round(time.time() - t0, 2),
            "world_size": int(world_size),
            "new_class_start": int(eff_start),
            "num_new_classes": int(num_new_classes),
            "num_total_classes": int(num_total_classes),
            "embed_dim": int(embed_dim),
            "selected_clips": int(len(rows)),
            "embedded_clips": int(cnts_cpu.sum().item()),
            "classes_with_real_centroid": int(valid_c.sum().item()),
            "classes_missing_fallback": int(len(missing_idx)),
            "min_clips_embedded_per_valid_class": int(cnts_cpu[valid_c].min().item()) if valid_c.any() else 0,
            "median_clips_embedded_per_valid_class": float(cnts_cpu[valid_c].float().median().item()) if valid_c.any() else 0.0,
            "out_path": str(out_path),
        }
        rep_path = out_path.with_name(out_path.stem + "_report.json")
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)

    if is_dist and world_size > 1:
        dist.barrier()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract L2-normalized V3 new-class centroids via frozen DDP backbone")
    ap.add_argument("--index-dir", type=Path, default=DEFAULT_V3_INDEX_DIR)
    ap.add_argument("--backbone-ckpt", type=Path, default=DEFAULT_BACKBONE_CKPT)
    ap.add_argument("--backbone-cfg", type=Path, default=DEFAULT_BACKBONE_CFG)
    ap.add_argument("--out-path", type=Path, default=None)
    ap.add_argument("--new-class-start", type=int, default=None)
    ap.add_argument("--max-clips-per-spk", type=int, default=16)
    ap.add_argument("--max-sec", type=float, default=6.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    out_path = args.out_path or (args.index_dir / "newclass_centroids.pt")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=2))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    try:
        extract_newclass_centroids(
            index_dir=args.index_dir,
            backbone_ckpt=args.backbone_ckpt,
            backbone_cfg=args.backbone_cfg,
            out_path=out_path,
            new_class_start=args.new_class_start,
            max_clips_per_spk=args.max_clips_per_spk,
            max_sec=args.max_sec,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
            device=device,
        )
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
