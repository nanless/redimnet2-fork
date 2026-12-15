#!/usr/bin/env python3
"""Multi-GPU (8x or 16x A800) Frozen LM-1 Cross-Recording LOO Centroid Extractor.

Reads the zero-copy Arrow mmap index produced by build_varlen_index.py, extracts
BF16 L2-normalized LM-1 embeddings on eligible spoken anchor clips (capped at
--max-clips-per-spk across distinct recordings), saves exact per-speaker and
per-(speaker, recording) sums plus zero-COW sorted blake2b hash lookup tables
for O(1) Leave-One-Out cross-recording distillation, and runs a global
cross-corpus centroid kNN duplicate audit (Vox2 vs VB2 vs CNC2) on rank 0.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from redimnet2.redimnet2 import ReDimNet2Wrap

DEFAULT_INDEX_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index")
DEFAULT_LM1_CKPT = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/lm_1.pt")
DEFAULT_LM1_CFG = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/lm_config.yaml")


def _hash_rec_key(class_id: int, rec_key: str) -> np.uint64:
    h = hashlib.blake2b(f"{class_id}|{rec_key}".encode("utf-8"), digest_size=8).digest()
    return np.frombuffer(h, dtype=np.uint64)[0]


class AnchorClipDataset(Dataset):
    """Sequential single-open reader cropping up to max_sec of longest safe VAD span."""

    def __init__(self, rows: List[Tuple[int, int, str, int, int]], max_sec: float = 6.0, sr: int = 16000):
        self.rows = rows
        self.max_samples = int(round(max_sec * sr))
        self.sr = sr

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        cls_id, rec_id, path, s_ms, e_ms = self.rows[idx]
        try:
            wav, sr = sf.read(path, dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            if sr != self.sr:
                return cls_id, rec_id, np.zeros(self.sr, dtype=np.float32), 0
            s_i = max(0, int(round(s_ms * self.sr / 1000.0)))
            e_i = min(len(wav), int(round(e_ms * self.sr / 1000.0)))
            seg = wav[s_i:e_i] if (e_i - s_i) >= int(0.5 * self.sr) else wav
            if len(seg) > self.max_samples:
                off = (len(seg) - self.max_samples) // 2
                seg = seg[off : off + self.max_samples]
            if len(seg) < int(0.5 * self.sr):
                return cls_id, rec_id, np.zeros(self.sr, dtype=np.float32), 0
            return cls_id, rec_id, np.ascontiguousarray(seg, dtype=np.float32), len(seg)
        except Exception:
            return cls_id, rec_id, np.zeros(self.sr, dtype=np.float32), 0


def collate_pad(batch):
    cls_ids = torch.tensor([b[0] for b in batch], dtype=torch.long)
    rec_ids = torch.tensor([b[1] for b in batch], dtype=torch.long)
    lens = torch.tensor([b[3] for b in batch], dtype=torch.long)
    max_l = max(int(lens.max().item()), 8000)
    wavs = torch.zeros((len(batch), max_l), dtype=torch.float32)
    for i, (_, _, w, l) in enumerate(batch):
        if l > 0:
            wavs[i, :l] = torch.from_numpy(w[:l])
    return cls_ids, rec_ids, wavs, lens


def load_lm1_backbone(cfg_path: Path, ckpt_path: Path, device: torch.device) -> ReDimNet2Wrap:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model = ReDimNet2Wrap(**cfg["model_args"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("backbone.", "", 1): v for k, v in ckpt["model"].items() if k.startswith("backbone.")}
    res = model.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    model.eval().to(device)
    return model


def select_anchor_rows(
    arrow_path: Path, max_clips_per_spk: int = 60, min_dur_ms: int = 1200
) -> Tuple[List[Tuple[int, int, str, int, int]], List[Tuple[int, str]], int, Dict[int, int]]:
    with pa.memory_map(str(arrow_path), "r") as src:
        tbl = pa_ipc.open_file(src).read_all()

    cls_col = tbl["class_id"].to_pylist()
    ds_col = tbl["dataset_id"].to_pylist()
    tier_col = tbl["tier"].to_pylist()
    sub_col = tbl["sub_tier"].to_pylist()
    rec_col = tbl["rec_key"].to_pylist()
    path_col = tbl["audio_path"].to_pylist()
    vs_col = tbl["vad_starts_ms"].to_pylist()
    ve_col = tbl["vad_ends_ms"].to_pylist()
    snr_col = tbl["snr_db"].to_pylist()

    rec_map: Dict[Tuple[int, str], int] = {}
    rec_list: List[Tuple[int, str]] = []
    cls_ds: Dict[int, int] = {}

    by_spk: Dict[int, List[Tuple[int, float, int, str, int, int]]] = defaultdict(list)
    max_cls = 0
    for c, ds_id, tier, sub, rk, p, vss, ves, snr in zip(
        cls_col, ds_col, tier_col, sub_col, rec_col, path_col, vs_col, ve_col, snr_col
    ):
        if c > max_cls:
            max_cls = c
        cls_ds[c] = ds_id
        if sub in (32, 33):
            continue
        if not vss or not ves:
            continue
        best_i = 0
        best_d = -1
        for k in range(len(vss)):
            d = ves[k] - vss[k]
            if d > best_d:
                best_d = d
                best_i = k
        if best_d < min_dur_ms:
            continue
        key = (c, rk)
        rid = rec_map.get(key)
        if rid is None:
            rid = len(rec_list)
            rec_map[key] = rid
            rec_list.append(key)
        prio = 0 if tier == 1 else (1 if sub in (23, 24) else 2)
        by_spk[c].append((prio, -(best_d + 50.0 * min(snr, 30.0)), rid, p, int(vss[best_i]), int(ves[best_i])))

    selected: List[Tuple[int, int, str, int, int]] = []
    for c, items in by_spk.items():
        by_rec: Dict[int, List[Tuple[int, float, int, str, int, int]]] = defaultdict(list)
        for it in items:
            by_rec[it[2]].append(it)
        for lst in by_rec.values():
            lst.sort(key=lambda x: (x[0], x[1]))
        rec_order = sorted(by_rec.keys(), key=lambda r: (by_rec[r][0][0], by_rec[r][0][1]))
        taken = 0
        layer = 0
        while taken < max_clips_per_spk:
            progressed = False
            for r in rec_order:
                lst = by_rec[r]
                if layer < len(lst):
                    _, _, rid, p, sm, em = lst[layer]
                    selected.append((c, rid, p, sm, em))
                    taken += 1
                    progressed = True
                    if taken >= max_clips_per_spk:
                        break
            if not progressed:
                break
            layer += 1
    return selected, rec_list, max_cls + 1, cls_ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    ap.add_argument("--lm1-ckpt", type=Path, default=DEFAULT_LM1_CKPT)
    ap.add_argument("--lm1-cfg", type=Path, default=DEFAULT_LM1_CFG)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_INDEX_DIR / "lm1_loo_centroids")
    ap.add_argument("--max-clips-per-spk", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=3))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    t0 = time.time()
    arrow_path = args.index_dir / "varlen_index.arrow"
    rows, rec_list, num_classes, cls_ds = select_anchor_rows(arrow_path, args.max_clips_per_spk)
    my_rows = rows[rank::world_size]
    if rank == 0:
        print(
            f"[Rank 0] Selected {len(rows):,} anchor clips across {num_classes:,} speakers "
            f"and {len(rec_list):,} recordings (world_size={world_size})",
            flush=True,
        )

    model = load_lm1_backbone(args.lm1_cfg, args.lm1_ckpt, device)
    ds = AnchorClipDataset(my_rows, max_sec=6.0)
    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        collate_fn=collate_pad, drop_last=False,
    )

    spk_sum = np.zeros((num_classes, 192), dtype=np.float32)
    spk_cnt = np.zeros((num_classes,), dtype=np.int32)
    rec_sum = np.zeros((len(rec_list), 192), dtype=np.float32)
    rec_cnt = np.zeros((len(rec_list),), dtype=np.int32)

    seen = 0
    with torch.no_grad():
        for step, (cids, rids, wavs, lens) in enumerate(dl, 1):
            valid = lens >= 8000
            if not valid.any():
                continue
            wavs = wavs[valid].to(device, non_blocking=True)
            lens_v = lens[valid].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                emb = model(wavs, lengths=lens_v)
            emb = F.normalize(emb.float(), dim=-1).cpu().numpy()
            c_np = cids[valid].numpy()
            r_np = rids[valid].numpy()
            np.add.at(spk_sum, c_np, emb)
            np.add.at(spk_cnt, c_np, 1)
            np.add.at(rec_sum, r_np, emb)
            np.add.at(rec_cnt, r_np, 1)
            seen += len(c_np)
            if rank == 0 and step % 200 == 0:
                rate = seen * world_size / max(time.time() - t0, 1e-3)
                print(f"  step={step}/{len(dl)} est_global_rate={rate:.0f} clips/s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_out = args.out_dir / f"partial_rank_{rank:03d}.npz"
    nz_r = np.nonzero(rec_cnt)[0]
    np.savez(
        shard_out,
        spk_sum=spk_sum, spk_cnt=spk_cnt,
        nz_r=nz_r.astype(np.int32),
        rec_sum_nz=rec_sum[nz_r].astype(np.float16),
        rec_cnt_nz=rec_cnt[nz_r].astype(np.int32),
    )

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        tot_spk_sum = np.zeros((num_classes, 192), dtype=np.float32)
        tot_spk_cnt = np.zeros((num_classes,), dtype=np.int32)
        tot_rec_sum = np.zeros((len(rec_list), 192), dtype=np.float32)
        tot_rec_cnt = np.zeros((len(rec_list),), dtype=np.int32)
        for r in range(world_size):
            f_r = args.out_dir / f"partial_rank_{r:03d}.npz"
            z = np.load(f_r)
            tot_spk_sum += z["spk_sum"]
            tot_spk_cnt += z["spk_cnt"]
            idx = z["nz_r"]
            tot_rec_sum[idx] += z["rec_sum_nz"].astype(np.float32)
            tot_rec_cnt[idx] += z["rec_cnt_nz"]
            f_r.unlink()

        np.save(args.out_dir / "spk_total_sum.npy", tot_spk_sum)
        np.save(args.out_dir / "spk_total_cnt.npy", tot_spk_cnt)
        np.save(args.out_dir / "rec_sum_fp16.npy", tot_rec_sum.astype(np.float16))
        np.save(args.out_dir / "rec_cnt.npy", tot_rec_cnt)
        pq.write_table(
            pa.table({
                "rec_id": pa.array(np.arange(len(rec_list), dtype=np.int32)),
                "class_id": pa.array([x[0] for x in rec_list], type=pa.int32()),
                "rec_key": pa.array([x[1] for x in rec_list], type=pa.string()),
            }),
            args.out_dir / "rec_key_table.parquet",
            compression="zstd",
        )
        # Pre-save zero-COW sorted blake2b lookup arrays for instant LOOCentroidStore mmap startup
        hashes = np.fromiter(
            (_hash_rec_key(c, rk) for c, rk in rec_list),
            dtype=np.uint64,
            count=len(rec_list),
        )
        rids = np.arange(len(rec_list), dtype=np.int32)
        order = np.argsort(hashes)
        np.save(args.out_dir / "rec_hash_keys.npy", np.ascontiguousarray(hashes[order]))
        np.save(args.out_dir / "rec_hash_rids.npy", np.ascontiguousarray(rids[order]))

        # Global cross-corpus centroid kNN duplicate audit (Vox2 vs VB2, CNC2 vs VB2, Vox2 vs CNC2)
        norms = np.linalg.norm(tot_spk_sum, axis=1, keepdims=True)
        valid_c = (tot_spk_cnt > 0) & (norms[:, 0] > 1e-6)
        centroids = np.zeros_like(tot_spk_sum)
        centroids[valid_c] = tot_spk_sum[valid_c] / norms[valid_c]
        c_gpu = torch.from_numpy(centroids).to(device)
        ds_arr = np.array([cls_ds.get(i, 255) for i in range(num_classes)], dtype=np.int32)

        cross_hits = []
        for q_ds, q_name, t_ds, t_name in (
            (0, "voxceleb2", 1, "voxblink2"),
            (2, "cnceleb2", 1, "voxblink2"),
            (0, "voxceleb2", 2, "cnceleb2"),
        ):
            q_idx = np.where((ds_arr == q_ds) & valid_c)[0]
            t_idx = np.where((ds_arr == t_ds) & valid_c)[0]
            if len(q_idx) == 0 or len(t_idx) == 0:
                continue
            Q = c_gpu[torch.from_numpy(q_idx).to(device)]
            T = c_gpu[torch.from_numpy(t_idx).to(device)]
            sims = Q @ T.T
            top_v, top_i = sims.max(dim=1)
            for qi, v, ti in zip(q_idx, top_v.cpu().tolist(), top_i.cpu().tolist()):
                if v >= 0.75:
                    cross_hits.append({
                        "query_dataset": q_name,
                        "target_dataset": t_name,
                        "query_class_id": int(qi),
                        "target_class_id": int(t_idx[ti]),
                        "lm1_centroid_cos": round(v, 4),
                    })
        cross_hits.sort(key=lambda x: -x["lm1_centroid_cos"])

        with open(args.index_dir / "spk2idx.json", "r", encoding="utf-8") as f:
            spk_meta = json.load(f)
        cls_to_spk = {int(v): k for k, v in spk_meta["spk2class"].items()}
        rec_by_yt_vox2 = defaultdict(set)
        rec_by_yt_vb2 = defaultdict(set)
        for c_id, r_key in rec_list:
            ds_id = cls_ds.get(c_id, 255)
            if ds_id == 0:
                rec_by_yt_vox2[r_key].add(c_id)
            elif ds_id == 1:
                rec_by_yt_vb2[r_key].add(c_id)
        shared_yt = set(rec_by_yt_vox2.keys()) & set(rec_by_yt_vb2.keys())
        vid_pair_seen = {}
        for yt in shared_yt:
            for ca in rec_by_yt_vox2[yt]:
                for cb in rec_by_yt_vb2[yt]:
                    vid_pair_seen[(ca, cb)] = vid_pair_seen.get((ca, cb), 0) + 1
        confirmed_vid_dups = []
        dup_vb2_class_ids = set()
        for (ca, cb), n_v in sorted(vid_pair_seen.items()):
            cos_v = float(np.dot(centroids[ca], centroids[cb])) if (valid_c[ca] and valid_c[cb]) else -1.0
            if cos_v >= 0.55:
                dup_vb2_class_ids.add(int(cb))
                confirmed_vid_dups.append({
                    "vox2_spk": cls_to_spk.get(ca, str(ca)),
                    "vb2_spk": cls_to_spk.get(cb, str(cb)),
                    "vb2_class_id": int(cb),
                    "n_shared_videos": int(n_v),
                    "lm1_centroid_cos": round(cos_v, 4),
                })
        # Also exclude high-confidence Vox2-vs-VB2 global kNN duplicates (cos >= 0.80)
        for hit in cross_hits:
            if hit["query_dataset"] == "voxceleb2" and hit["target_dataset"] == "voxblink2" and hit["lm1_centroid_cos"] >= 0.80:
                dup_vb2_class_ids.add(int(hit["target_class_id"]))

        with open(args.out_dir / "confirmed_duplicate_vb2_classes.json", "w", encoding="utf-8") as f:
            json.dump({
                "excluded_vb2_class_ids": sorted(dup_vb2_class_ids),
                "confirmed_video_collision_pairs": confirmed_vid_dups,
                "global_knn_cos_ge_075": cross_hits,
            }, f, indent=2, ensure_ascii=False)

        report = {
            "elapsed_sec": round(time.time() - t0, 1),
            "world_size": world_size,
            "total_clips_embedded": int(tot_spk_cnt.sum()),
            "speakers_with_anchor": int((tot_spk_cnt > 0).sum()),
            "recordings_with_anchor": int((tot_rec_cnt > 0).sum()),
            "shared_yt_video_pairs_confirmed_ge_055": len(confirmed_vid_dups),
            "excluded_vb2_class_ids_total": len(dup_vb2_class_ids),
            "cross_corpus_knn_cos_ge_075": len(cross_hits),
            "top_hits": cross_hits[:50],
        }
        with open(args.out_dir / "centroid_extraction_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
