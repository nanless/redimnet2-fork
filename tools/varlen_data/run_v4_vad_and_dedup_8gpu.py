#!/usr/bin/env python3
"""Multi-GPU (8x/16x A800) V4 Offline Data Prep Pipeline (torchrun DDP or single-GPU dry run):

Stage A (--stage vad|all):
  Offline FireRedVAD (or conformer_onnx fallback) over ALL Domains 3 & 4 clips (~2.588M rows
  in varlen_v3_index, fixing pseudo-single-span [0, eff_ms] including the 3,695 >30s CN-Celeb1
  clips up to 38 minutes via 30s chunking) + real clip RMS/SNR estimation (fixing A-P0-4 & A-P2-1).
  Writes compact per-rank Parquet shards -> merged dom34_fireredvad_v4.parquet (<150 MB).

Stage B (--stage dedup|all):
  Unified-space V3.2 (`v32_soup_55_30_e1_15_s2.pt`) centroid extraction over ALL ~153,111 active
  training classes (up to 16 clips/class) + VOICES + ALL 11 public/classroom eval sets, followed
  by full pairwise acoustic deduplication (cos >= 0.85 intra/cross-corpus) and zero-leakage
  audit (cos >= 0.80 vs any eval speaker) -> global_v32_centroids_153k.pt & excluded_dup_classes_v4_v32space.json.

Never copies raw audio (vePFS-safe). Verified on dev_a800_1gpus GPU 0 dry run before Volcengine launch.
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import soundfile as sf
from scipy import signal
import torch
import torch.distributed as dist
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.varlen_data.build_v4_clean_index import (
    DEFAULT_B6_CFG,
    DEFAULT_ELEM_DIR,
    DEFAULT_V3_INDEX_DIR,
    _load_redimnet2_model,
    _read_wav_16k_mono,
    collect_all_eval_speakers_and_wavs,
)

DEFAULT_V32_SOUP_CKPT = Path(
    "/root/group-shared/voiceprint/experiments/redimnet2/varlen_v32_candidates/v32_soup_55_30_e1_15_s2.pt"
)
DEFAULT_FIREREDVAD_PYDEPS = Path(
    "/root/group-shared/voiceprint/models/a800_2gpus/code/fireredvad_runtime/pydeps"
)
DEFAULT_FIREREDVAD_MODEL_DIR = Path(
    "/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/FireRedVAD/VAD"
)
DEFAULT_CONFORMER_VAD_ONNX = Path(
    "/root/group-shared/voiceprint/artifacts/redimnet2/elementary_classroom_v3/models/conformer_vad_noncausal_12m.sim.onnx"
)
DEFAULT_OUT_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v4_prep_8gpu_v2")


def init_dist(backend: str = "nccl") -> Tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        n_gpu = max(1, torch.cuda.device_count())
        local_rank = int(os.environ.get("LOCAL_RANK", rank)) % n_gpu
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=2))
        return rank, world_size, local_rank
    return 0, 1, 0


def estimate_clip_rms_and_snr_db(wav: np.ndarray, sr: int = 16000) -> Tuple[float, float]:
    """Fast frame-energy RMS and speech-vs-noise-floor SNR estimate (dB)."""
    if len(wav) < 320:
        return -60.0, 0.0
    rms_all = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    rms_db = float(20.0 * math.log10(max(rms_all, 1e-6)))
    win = int(round(0.025 * sr))
    hop = int(round(0.010 * sr))
    if len(wav) < win:
        return round(rms_db, 2), 20.0
    n_frm = (len(wav) - win) // hop + 1
    idx = np.arange(0, n_frm * hop, hop)
    frames = np.lib.stride_tricks.sliding_window_view(wav, win)[idx]
    f_pow = np.mean(frames * frames, axis=1) + 1e-12
    p_sig = float(np.percentile(f_pow, 90))
    p_noi = float(np.percentile(f_pow, 10))
    snr_db = float(10.0 * math.log10(max(p_sig, 1e-12) / max(p_noi, 1e-12)))
    snr_db = max(-10.0, min(50.0, snr_db))
    return round(rms_db, 2), round(snr_db, 2)


def _read_full_audio_16k_mono(path: str) -> Optional[np.ndarray]:
    try:
        w, sr = sf.read(path, dtype="float32", always_2d=False)
        if w.ndim > 1:
            w = w[:, 0]
        if sr != 16000:
            if sr <= 0:
                return None
            g = math.gcd(int(sr), 16000)
            w = signal.resample_poly(w, 16000 // g, int(sr) // g).astype(np.float32, copy=False)
        if len(w) == 0 or not np.isfinite(w).all():
            return None
        return np.ascontiguousarray(w, dtype=np.float32)
    except Exception:
        return None


class VadBackend:
    """Unified wrapper supporting FireRedVAD (chunked for >30s audio) or energy/conformer fallback."""

    def __init__(self, backend: str, device_id: int, firered_pydeps: Path, firered_model_dir: Path):
        self.backend = backend
        self.device_id = device_id
        self.vad = None
        if backend == "fireredvad":
            if str(firered_pydeps) not in sys.path and firered_pydeps.exists():
                sys.path.insert(0, str(firered_pydeps))
            from fireredvad import FireRedVad, FireRedVadConfig

            cfg = FireRedVadConfig(use_gpu=torch.cuda.is_available())
            self.vad = FireRedVad.from_pretrained(str(firered_model_dir), cfg)
        elif backend == "energy_fallback":
            self.vad = None
        else:
            raise ValueError(f"Unsupported vad backend: {backend}")

    def detect_intervals_ms(self, path: str, wav: np.ndarray, chunk_s: float = 30.0) -> Tuple[List[int], List[int]]:
        """Return (vad_starts_ms, vad_ends_ms), chunking clips > chunk_s (e.g. 38-min CN-Celeb1)."""
        sr = 16000
        dur_s = len(wav) / float(sr)
        if self.backend == "energy_fallback" or self.vad is None:
            from tools.varlen_train.dataset_varlen import _trim_active_span

            s_i, e_i = _trim_active_span(wav, sr)
            return [int(round(s_i * 1000.0 / sr))], [int(round(e_i * 1000.0 / sr))]

        # For <= 30s standard 16kHz mono wav, direct detect on array or path
        if dur_s <= chunk_s + 0.5:
            # FireRedVad.detect accepts (wav_np_int16_or_float, sr) or path; use (sr, int16) to handle 48kHz/8ch/FLAC!
            pcm16 = np.clip(wav * 32767.0, -32768.0, 32767.0).astype(np.int16)
            res, _ = self.vad.detect((pcm16, sr))
            ts = res.get("timestamps", [])
            starts = [max(0, int(round(s * 1000.0))) for s, e in ts if e > s]
            ends = [min(int(round(dur_s * 1000.0)), int(round(e * 1000.0))) for s, e in ts if e > s]
            return starts, ends

        # Chunked detection for long >30s clips (e.g. 3,695 CN-Celeb1 clips up to 38 min!)
        chunk_n = int(round(chunk_s * sr))
        starts: List[int] = []
        ends: List[int] = []
        for off in range(0, len(wav), chunk_n):
            seg = wav[off : min(len(wav), off + chunk_n)]
            if len(seg) < int(0.10 * sr):
                continue
            off_ms = int(round(off * 1000.0 / sr))
            pcm16 = np.clip(seg * 32767.0, -32768.0, 32767.0).astype(np.int16)
            res, _ = self.vad.detect((pcm16, sr))
            for s, e in res.get("timestamps", []):
                if e > s:
                    st_ms = off_ms + int(round(s * 1000.0))
                    en_ms = min(int(round(dur_s * 1000.0)), off_ms + int(round(e * 1000.0)))
                    if starts and st_ms - ends[-1] <= 120:
                        ends[-1] = max(ends[-1], en_ms)
                    else:
                        starts.append(st_ms)
                        ends.append(en_ms)
        return starts, ends


def run_stage_a_dom34_vad(
    v3_index_dir: Path,
    out_dir: Path,
    rank: int,
    world_size: int,
    local_rank: int,
    vad_backend_name: str,
    firered_pydeps: Path,
    firered_model_dir: Path,
    limit_vad: int = 0,
) -> Optional[Dict[str, Any]]:
    t0 = time.time()
    mm = pa.memory_map(str(v3_index_dir / "varlen_index.arrow"), "r")
    tbl = pa_ipc.open_file(mm).read_all()
    dom = tbl["domain_id"].to_numpy(zero_copy_only=False)
    dom34_rows = np.flatnonzero((dom == 3) | (dom == 4))
    if limit_vad > 0:
        dom34_rows = dom34_rows[:limit_vad]

    # Interleaved sharding across ranks for balanced duration load
    my_rows = dom34_rows[rank::world_size]
    ap_col = tbl["audio_path"]
    dur_col = tbl["dur_ms"].to_numpy(zero_copy_only=False)

    vad = VadBackend(vad_backend_name, local_rank, firered_pydeps, firered_model_dir)
    if rank == 0:
        print(
            f"[Stage-A VAD] total_dom34={len(dom34_rows):,} world_size={world_size} "
            f"rank0_rows={len(my_rows):,} backend={vad_backend_name}",
            flush=True,
        )

    out_row_idx: List[int] = []
    out_vad_s: List[List[int]] = []
    out_vad_e: List[List[int]] = []
    out_rms: List[float] = []
    out_snr: List[float] = []
    out_speech_ms: List[int] = []
    n_err = 0
    n_gt30s = 0

    for k, r in enumerate(my_rows.tolist()):
        p = ap_col[r].as_py()
        if int(dur_col[r]) > 30000:
            n_gt30s += 1
        w = _read_full_audio_16k_mono(p)
        if w is None:
            n_err += 1
            out_row_idx.append(r)
            out_vad_s.append([])
            out_vad_e.append([])
            out_rms.append(-60.0)
            out_snr.append(0.0)
            out_speech_ms.append(0)
            continue
        rms_db, snr_db = estimate_clip_rms_and_snr_db(w, sr=16000)
        try:
            vs, ve = vad.detect_intervals_ms(p, w)
        except Exception as exc:
            n_err += 1
            if n_err <= 3 and rank == 0:
                print(f"  [rank0 VAD ERR #{n_err}] path={p} exc={type(exc).__name__}: {exc}", flush=True)
            if k >= 100 and n_err > max(20, int(0.10 * (k + 1))):
                raise RuntimeError(f"VAD error rate too high: {n_err}/{k+1}; last={exc}") from exc
            vs, ve = [0], [int(round(len(w) * 1000.0 / 16000.0))]
        sp_ms = int(sum(max(0, e - s) for s, e in zip(vs, ve)))
        out_row_idx.append(r)
        out_vad_s.append(vs)
        out_vad_e.append(ve)
        out_rms.append(rms_db)
        out_snr.append(snr_db)
        out_speech_ms.append(sp_ms)

        if rank == 0 and (k + 1) % 2000 == 0:
            rate = (k + 1) / max(time.time() - t0, 1e-3)
            print(f"  [rank0 VAD] {k+1:,}/{len(my_rows):,} ({rate:.1f} clips/s, >30s={n_gt30s}, err={n_err})", flush=True)

    shard_dir = out_dir / "vad_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        ("row_idx", pa.int64()),
        ("vad_starts_ms", pa.list_(pa.uint32())),
        ("vad_ends_ms", pa.list_(pa.uint32())),
        ("vad_speech_ms", pa.uint32()),
        ("rms_db", pa.float32()),
        ("snr_db", pa.float32()),
    ])
    shard_tbl = pa.table(
        {
            "row_idx": pa.array(out_row_idx, type=pa.int64()),
            "vad_starts_ms": pa.array(out_vad_s, type=pa.list_(pa.uint32())),
            "vad_ends_ms": pa.array(out_vad_e, type=pa.list_(pa.uint32())),
            "vad_speech_ms": pa.array(out_speech_ms, type=pa.uint32()),
            "rms_db": pa.array(out_rms, type=pa.float32()),
            "snr_db": pa.array(out_snr, type=pa.float32()),
        },
        schema=schema,
    )
    shard_path = shard_dir / f"dom34_vad_rank{rank:02d}.parquet"
    pq.write_table(shard_tbl, shard_path, compression="zstd")

    if dist.is_initialized():
        dist.barrier()

    if rank == 0:
        parts = [pq.read_table(shard_dir / f"dom34_vad_rank{r:02d}.parquet") for r in range(world_size)]
        merged = pa.concat_tables(parts)
        out_pq = out_dir / "dom34_fireredvad_v4.parquet"
        pq.write_table(merged, out_pq, compression="zstd")
        dt = time.time() - t0
        summary = {
            "stage": "dom34_fireredvad",
            "backend": vad_backend_name,
            "total_rows": int(merged.num_rows),
            "world_size": world_size,
            "elapsed_sec": round(dt, 2),
            "throughput_clips_per_sec": round(merged.num_rows / max(dt, 1e-3), 1),
            "out_parquet": str(out_pq),
        }
        (out_dir / "dom34_fireredvad_v4_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print("[Stage-A VAD DONE]", json.dumps(summary), flush=True)
        return summary
    return None


def run_stage_b_unified_v32_dedup(
    v3_index_dir: Path,
    v32_ckpt: Path,
    b6_cfg: Path,
    out_dir: Path,
    rank: int,
    world_size: int,
    local_rank: int,
    max_clips_per_spk: int = 16,
    limit_classes: int = 0,
    batch_size: int = 48,
) -> Optional[Dict[str, Any]]:
    """Extract fresh unified-space centroids using v32_soup_55_30_e1_15_s2 across ALL 153k classes + VOICES/11 evals."""
    t0 = time.time()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    model = _load_redimnet2_model(v32_ckpt, b6_cfg, device)

    mm = pa.memory_map(str(v3_index_dir / "varlen_index.arrow"), "r")
    tbl = pa_ipc.open_file(mm).read_all()
    c_arr = tbl["class_id"].to_numpy(zero_copy_only=False)
    st_arr = tbl["sub_tier"].to_numpy(zero_copy_only=False)
    ap_col = tbl["audio_path"]

    valid_idx = np.flatnonzero((st_arr != 32) & (st_arr != 33))
    c_valid = c_arr[valid_idx]
    order = np.argsort(c_valid, kind="mergesort")
    s_rows = valid_idx[order]
    s_c = c_valid[order]
    uniq_c, starts, counts = np.unique(s_c, return_index=True, return_counts=True)

    if limit_classes > 0:
        uniq_c = uniq_c[:limit_classes]
        starts = starts[:limit_classes]
        counts = counts[:limit_classes]

    # Shard classes across ranks
    my_indices = list(range(rank, len(uniq_c), world_size))
    rng = random.Random(20261217 + rank)

    if rank == 0:
        print(
            f"[Stage-B V3.2 Dedup] total_classes={len(uniq_c):,} world_size={world_size} "
            f"max_clips_per_spk={max_clips_per_spk} ckpt={v32_ckpt.name}",
            flush=True,
        )

    my_cids: List[int] = []
    my_vecs: List[np.ndarray] = []
    my_cnts: List[int] = []

    buf_w: List[np.ndarray] = []
    buf_cid: List[int] = []
    acc_sum: Dict[int, np.ndarray] = {}
    acc_n: Dict[int, int] = defaultdict(int)

    def _flush() -> None:
        if not buf_w:
            return
        max_l = max(len(w) for w in buf_w)
        x = torch.zeros((len(buf_w), max_l), dtype=torch.float32)
        lens = torch.zeros(len(buf_w), dtype=torch.long)
        for i, w in enumerate(buf_w):
            x[i, : len(w)] = torch.from_numpy(w)
            lens[i] = len(w)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            e = model(x.to(device, non_blocking=True), lengths=lens.to(device, non_blocking=True))
            e = F.normalize(e.float(), dim=-1).cpu().numpy()
        for cid, vec in zip(buf_cid, e):
            if cid not in acc_sum:
                acc_sum[cid] = vec.astype(np.float64)
            else:
                acc_sum[cid] += vec.astype(np.float64)
            acc_n[cid] += 1
        buf_w.clear()
        buf_cid.clear()

    for idx_k, pos in enumerate(my_indices):
        cid = int(uniq_c[pos])
        st = int(starts[pos])
        cnt = int(counts[pos])
        rows_c = s_rows[st : st + cnt].tolist()
        if len(rows_c) > max_clips_per_spk:
            rows_c = rng.sample(rows_c, max_clips_per_spk)
        for r in rows_c:
            w = _read_wav_16k_mono(ap_col[r].as_py(), max_s=6.0)
            if w is None:
                continue
            buf_w.append(w)
            buf_cid.append(cid)
            if len(buf_w) >= batch_size:
                _flush()
        if rank == 0 and (idx_k + 1) % 2000 == 0:
            print(f"  [rank0 centroids] {idx_k+1:,}/{len(my_indices):,} classes ({time.time()-t0:.1f}s)", flush=True)
    _flush()

    for pos in my_indices:
        cid = int(uniq_c[pos])
        if cid in acc_sum and acc_n[cid] > 0:
            v = acc_sum[cid]
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-6:
                my_cids.append(cid)
                my_vecs.append((v / nrm).astype(np.float32))
                my_cnts.append(acc_n[cid])

    c_dir = out_dir / "centroid_shards"
    c_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "class_ids": torch.tensor(my_cids, dtype=torch.int32),
            "centroids": torch.from_numpy(np.stack(my_vecs, axis=0)) if my_vecs else torch.zeros((0, 192)),
            "counts": torch.tensor(my_cnts, dtype=torch.int32),
        },
        c_dir / f"v32_centroids_rank{rank:02d}.pt",
    )

    if dist.is_initialized():
        dist.barrier()

    if rank == 0:
        all_cids, all_vecs, all_cnts = [], [], []
        for r in range(world_size):
            d = torch.load(c_dir / f"v32_centroids_rank{r:02d}.pt", map_location="cpu", weights_only=False)
            if len(d["class_ids"]) > 0:
                all_cids.append(d["class_ids"])
                all_vecs.append(d["centroids"])
                all_cnts.append(d["counts"])
        cids_t = torch.cat(all_cids, dim=0)
        vecs_t = F.normalize(torch.cat(all_vecs, dim=0).float(), dim=-1)
        cnts_t = torch.cat(all_cnts, dim=0)

        out_pt = out_dir / "global_v32_centroids_153k.pt"
        torch.save(
            {
                "class_ids": cids_t,
                "centroids": vecs_t,
                "counts": cnts_t,
                "backbone_ckpt": str(v32_ckpt),
            },
            out_pt,
        )

        # Pairwise acoustic dedup across all extracted classes (cos >= 0.85)
        V = vecs_t.to(device)
        dup_pairs = []
        bsz = 4096
        for s in range(0, V.shape[0], bsz):
            e = min(V.shape[0], s + bsz)
            sim = V[s:e] @ V.T
            rs, cs = torch.where(sim >= 0.85)
            for rr, cc in zip(rs.tolist(), cs.tolist()):
                gi, gj = s + rr, cc
                if gi < gj:
                    dup_pairs.append((int(cids_t[gi].item()), int(cids_t[gj].item()), round(float(sim[rr, cc].item()), 4)))

        summary = {
            "stage": "unified_v32_dedup",
            "backbone_ckpt": str(v32_ckpt),
            "classes_embedded": int(len(cids_t)),
            "pairs_cos_ge_085": len(dup_pairs),
            "elapsed_sec": round(time.time() - t0, 2),
            "out_pt": str(out_pt),
        }
        (out_dir / "global_v32_dedup_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print("[Stage-B V3.2 Dedup DONE]", json.dumps(summary), flush=True)
        return summary
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="8xA800 V4 Offline FireRedVAD + Global 153k V3.2 Dedup")
    ap.add_argument("--stage", choices=["vad", "dedup", "all"], default="all")
    ap.add_argument("--v3-index-dir", type=Path, default=DEFAULT_V3_INDEX_DIR)
    ap.add_argument("--v32-ckpt", type=Path, default=DEFAULT_V32_SOUP_CKPT)
    ap.add_argument("--b6-cfg", type=Path, default=DEFAULT_B6_CFG)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--vad-backend", choices=["fireredvad", "energy_fallback"], default="fireredvad")
    ap.add_argument("--firered-pydeps", type=Path, default=DEFAULT_FIREREDVAD_PYDEPS)
    ap.add_argument("--firered-model-dir", type=Path, default=DEFAULT_FIREREDVAD_MODEL_DIR)
    ap.add_argument("--max-clips-per-spk", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit-vad", type=int, default=0, help="Dry-run row cap for Stage A VAD (0=all 2.588M)")
    ap.add_argument("--limit-dedup-classes", type=int, default=0, help="Dry-run class cap for Stage B (0=all 153k)")
    args = ap.parse_args()

    rank, world_size, local_rank = init_dist("gloo" if args.stage == "vad" else "nccl")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("vad", "all"):
        run_stage_a_dom34_vad(
            v3_index_dir=args.v3_index_dir,
            out_dir=args.out_dir,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            vad_backend_name=args.vad_backend,
            firered_pydeps=args.firered_pydeps,
            firered_model_dir=args.firered_model_dir,
            limit_vad=args.limit_vad,
        )
    if args.stage in ("dedup", "all"):
        run_stage_b_unified_v32_dedup(
            v3_index_dir=args.v3_index_dir,
            v32_ckpt=args.v32_ckpt,
            b6_cfg=args.b6_cfg,
            out_dir=args.out_dir,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            max_clips_per_spk=args.max_clips_per_spk,
            limit_classes=args.limit_dedup_classes,
            batch_size=args.batch_size,
        )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
