#!/usr/bin/env python3
"""Build V4 stratified full-distance RIR & MUSAN augmentation file lists (CPU-only).

Fixes A-P0-2 from the V3.2 red-team audit:
  - V3 aug_file_lists_v3.json selected sorted()[:12000] of simulated_rirs -> 100% smallroom
    (0 mediumroom, 0 largeroom) and unshuffled first 15,000 classroom_rirs (100% dist <= 0.51m).
  - V4 stratifies ALL 60,000 simulated_rirs across smallroom / mediumroom / largeroom (shuffled
    and balanced), explicitly includes all 325 real RIRs from RIRS_NOISES/real_rirs_isotropic_noises
    (true 1-5m far-field RWCP / REVERB2014 / AIR), creates a dedicated `farfield_rirs` pool
    combining real far-field RIRs + medium/large simulated RIRs with RT60 in [0.40s, 1.20s],
    and shuffles the full classroom_rirs pool.

Outputs:
  - <out-json> (default: /root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index/aug_file_lists_v4.json)
  - <out-json>.stats.json (exact counts, room-size breakdown, distance & RT60 distributions)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

DEFAULT_MUSAN_ROOT = Path("/root/group-shared/voiceprint/data/wespeaker_data/raw/musan")
DEFAULT_SIM_RIR_ROOT = Path("/root/group-shared/voiceprint/data/wespeaker_data/raw/rirs/simulated_rirs")
DEFAULT_REAL_RIR_ROOT = Path(
    "/root/group-shared/voiceprint/data/wespeaker_data/rirs/RIRS_NOISES/real_rirs_isotropic_noises"
)
DEFAULT_CLASSROOM_RIR_ROOT = Path("/root/group-shared/voiceprint/data/rirs_monaural_16k_all_distances_20250527")
DEFAULT_OUT_JSON = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index/aug_file_lists_v4.json")


def estimate_schroeder_rt60(rir: np.ndarray, sr: int = 16000) -> Optional[float]:
    """Estimate RT60 (seconds) from a RIR waveform via Schroeder backward integration (-5 to -25/-35 dB)."""
    x = np.asarray(rir, dtype=np.float64).reshape(-1)
    if x.size < max(64, int(0.02 * sr)):
        return None
    p_idx = int(np.argmax(np.abs(x)))
    tail = x[p_idx:]
    e = tail * tail
    tot = float(np.sum(e))
    if tot <= 1e-12:
        return None
    edc = np.cumsum(e[::-1])[::-1] / tot
    edc_db = 10.0 * np.log10(np.maximum(edc, 1e-12))

    # Prefer T30 (-5 to -35 dB), fallback T20 (-5 to -25 dB), fallback T15 (-5 to -20 dB)
    for lo_db, hi_db, mult in ((-5.0, -35.0, 2.0), (-5.0, -25.0, 3.0), (-5.0, -20.0, 4.0)):
        i_lo = np.flatnonzero(edc_db <= lo_db)
        i_hi = np.flatnonzero(edc_db <= hi_db)
        if i_lo.size > 0 and i_hi.size > 0 and i_hi[0] > i_lo[0] + 5:
            t_span = (int(i_hi[0]) - int(i_lo[0])) / float(sr)
            rt60 = t_span * mult
            if 0.02 <= rt60 <= 5.0:
                return float(rt60)
    return None


def parse_simulated_room_info(room_info_path: Path) -> Dict[str, Dict[str, float]]:
    """Parse Kaldi/OpenSLR simulated_rirs room_info -> Sabine RT60 and room geometry."""
    out: Dict[str, Dict[str, float]] = {}
    if not room_info_path.exists():
        return out
    for line in room_info_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 8 or parts[0].startswith("#"):
            continue
        # Room_name L W H rx ry rz absorption
        room_key = parts[0]  # e.g. small-Room001
        short_room = room_key.split("-", 1)[-1]
        try:
            L, W, H = float(parts[1]), float(parts[2]), float(parts[3])
            alpha = float(parts[7])
        except ValueError:
            continue
        vol = L * W * H
        area = 2.0 * (L * W + L * H + W * H)
        eff_a = max(0.05, min(0.99, alpha))
        # Eyring-Sabine RT60 (more accurate at higher absorption than pure Sabine)
        rt60_eyring = float(0.161 * vol / (-area * math.log(1.0 - eff_a)))
        rt60_sabine = float(0.161 * vol / (area * eff_a))
        out[short_room] = {
            "length_m": L,
            "width_m": W,
            "height_m": H,
            "absorption": alpha,
            "rt60_eyring_s": round(rt60_eyring, 4),
            "rt60_sabine_s": round(rt60_sabine, 4),
        }
    return out


def _quantiles(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
    }


def collect_musan(musan_root: Path, rng: random.Random) -> Tuple[List[str], Dict[str, int]]:
    out: List[str] = []
    counts: Dict[str, int] = {}
    if not musan_root.exists():
        return out, counts
    for sub in ("noise", "music", "speech"):
        sd = musan_root / sub
        if sd.exists():
            files = sorted(str(p) for p in sd.rglob("*.wav"))
            rng.shuffle(files)
            counts[sub] = len(files)
            out.extend(files)
        else:
            counts[sub] = 0
    return out, counts


def collect_stratified_sim_rirs(
    sim_rir_root: Path,
    rng: random.Random,
    max_per_room_size: int = 20000,
    farfield_rt_lo: float = 0.40,
    farfield_rt_hi: float = 1.20,
    max_sim_farfield: int = 12000,
) -> Tuple[List[str], List[str], Dict[str, Any]]:
    """Collect balanced smallroom / mediumroom / largeroom RIRs + RT60 0.4-1.2s far-field subset."""
    per_size_files: Dict[str, List[str]] = {}
    per_size_rt: Dict[str, List[float]] = {}
    sim_farfield_cands: List[str] = []
    sim_farfield_rts: List[float] = []

    for size_name in ("smallroom", "mediumroom", "largeroom"):
        sub = sim_rir_root / size_name
        if not sub.exists():
            per_size_files[size_name] = []
            per_size_rt[size_name] = []
            continue
        room_info = parse_simulated_room_info(sub / "room_info")
        files = sorted(sub.rglob("*.wav"))
        rng.shuffle(files)
        if max_per_room_size > 0:
            files = files[:max_per_room_size]
        str_files = [str(p) for p in files]
        per_size_files[size_name] = str_files

        rts: List[float] = []
        for p in files:
            room_name = p.parent.name
            info = room_info.get(room_name)
            if info is not None:
                rt = info["rt60_eyring_s"]
                rts.append(rt)
                if size_name in ("mediumroom", "largeroom") and (farfield_rt_lo <= rt <= farfield_rt_hi):
                    sim_farfield_cands.append(str(p))
                    sim_farfield_rts.append(rt)
        per_size_rt[size_name] = rts

    # Interleave small/medium/large evenly so any prefix or random choice is balanced
    sim_rirs: List[str] = []
    max_len = max((len(v) for v in per_size_files.values()), default=0)
    for i in range(max_len):
        for size_name in ("smallroom", "mediumroom", "largeroom"):
            arr = per_size_files[size_name]
            if i < len(arr):
                sim_rirs.append(arr[i])

    # Shuffle and cap simulated far-field subset
    paired_ff = list(zip(sim_farfield_cands, sim_farfield_rts))
    rng.shuffle(paired_ff)
    if max_sim_farfield > 0:
        paired_ff = paired_ff[:max_sim_farfield]
    sim_ff_files = [x[0] for x in paired_ff]
    sim_ff_rts = [x[1] for x in paired_ff]

    all_rts = per_size_rt["smallroom"] + per_size_rt["mediumroom"] + per_size_rt["largeroom"]
    stats = {
        "total_sim_rirs": len(sim_rirs),
        "room_size_counts": {k: len(v) for k, v in per_size_files.items()},
        "rt60_eyring_by_size": {k: _quantiles(v) for k, v in per_size_rt.items()},
        "rt60_eyring_overall": _quantiles(all_rts),
        "sim_farfield_rt04_12_count": len(sim_ff_files),
        "sim_farfield_rt04_12_dist": _quantiles(sim_ff_rts),
        "distance_note": "OpenSLR-28 simulated_rirs samples source-mic distances uniformly up to 5.0m (room 1-10m / 10-30m / 30-50m).",
    }
    return sim_rirs, sim_ff_files, stats


def collect_real_rirs(real_rir_root: Path, rng: random.Random) -> Tuple[List[str], List[str], Dict[str, Any]]:
    """Collect all real RIRs from RIRS_NOISES/real_rirs_isotropic_noises and classify far-field vs near."""
    if not real_rir_root.exists():
        return [], [], {"total_real_rirs": 0}

    rir_list_file = real_rir_root / "rir_list"
    paths: List[Path] = []
    if rir_list_file.exists():
        for line in rir_list_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            rel = parts[-1]
            fname = Path(rel).name
            p = real_rir_root / fname
            if p.exists():
                paths.append(p)
    else:
        paths = sorted(p for p in real_rir_root.glob("*.wav") if "noise" not in p.name.lower())

    # Deduplicate preserving order then shuffle
    seen = set()
    uniq: List[Path] = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            uniq.append(p)

    source_counts: Counter = Counter()
    dist_buckets: Counter = Counter()
    rts_all: List[float] = []
    real_farfield: List[str] = []
    for p in uniq:
        name = p.name
        lname = name.lower()
        if lname.startswith("rvb2014"):
            source_counts["REVERB2014"] += 1
        elif lname.startswith("air_"):
            source_counts["AIR"] += 1
        elif lname.startswith("rwcp_"):
            source_counts["RWCP"] += 1
        else:
            source_counts["other"] += 1

        # Distance tagging from corpus naming conventions (REVERB2014 far=2m/near=0.5m, AIR 1-10m, RWCP 1-3m)
        is_far = False
        if "_far_" in lname or "office" in lname or "lecture" in lname or "stairway" in lname or "meeting" in lname or "aul" in lname:
            dist_buckets["far_1_to_5m"] += 1
            is_far = True
        elif "_near_" in lname or "booth" in lname:
            dist_buckets["near_0.5_to_1m"] += 1
        else:
            # RWCP & other AIR rooms are typically 1.0-3.0m
            dist_buckets["mid_far_1_to_3m"] += 1
            is_far = True

        try:
            wav, sr = sf.read(str(p), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav[:, 0]
            rt = estimate_schroeder_rt60(wav, sr=sr)
            if rt is not None:
                rts_all.append(rt)
                if rt >= 0.40:
                    is_far = True
        except Exception:
            pass

        if is_far:
            real_farfield.append(str(p))

    all_strs = [str(p) for p in uniq]
    rng.shuffle(all_strs)
    rng.shuffle(real_farfield)
    stats = {
        "total_real_rirs": len(all_strs),
        "real_farfield_rirs": len(real_farfield),
        "source_breakdown": dict(source_counts),
        "distance_bucket_breakdown": dict(dist_buckets),
        "measured_schroeder_rt60_s": _quantiles(rts_all),
    }
    return all_strs, real_farfield, stats


def collect_classroom_rirs(
    classroom_root: Path,
    rng: random.Random,
    max_total: int = 30000,
    rt_lo: float = 0.20,
    rt_hi: float = 0.85,
) -> Tuple[List[str], Dict[str, Any]]:
    """Collect full shuffled classroom RIRs across farfield + nearfield subdirs."""
    if not classroom_root.exists():
        return [], {"total_classroom_rirs": 0}

    re_dist = re.compile(r"dist([0-9]+(?:\.[0-9]+)?)")
    re_rt = re.compile(r"actual_rt([0-9]+(?:\.[0-9]+)?)")

    kept: List[Tuple[str, float, float, str]] = []
    sub_counts_raw: Counter = Counter()
    for sub_name in ("farfield", "nearfield"):
        sd = classroom_root / sub_name
        if not sd.exists():
            continue
        for p in sorted(sd.glob("*.pkl")):
            sub_counts_raw[sub_name] += 1
            m_rt = re_rt.search(p.name)
            m_d = re_dist.search(p.name)
            rt = float(m_rt.group(1)) if m_rt else -1.0
            dist = float(m_d.group(1)) if m_d else -1.0
            if rt_lo <= rt <= rt_hi:
                kept.append((str(p), dist, rt, sub_name))

    rng.shuffle(kept)
    if max_total > 0:
        kept = kept[:max_total]

    paths = [x[0] for x in kept]
    dists = [x[1] for x in kept if x[1] >= 0]
    rts = [x[2] for x in kept if x[2] >= 0]
    sub_kept = Counter(x[3] for x in kept)

    stats = {
        "raw_disk_counts": dict(sub_counts_raw),
        "total_classroom_rirs": len(paths),
        "kept_subdir_counts": dict(sub_kept),
        "distance_m": _quantiles(dists),
        "actual_rt60_s": _quantiles(rts),
    }
    return paths, stats


def build_v4_aug_lists(
    out_json: Path = DEFAULT_OUT_JSON,
    musan_root: Path = DEFAULT_MUSAN_ROOT,
    sim_rir_root: Path = DEFAULT_SIM_RIR_ROOT,
    real_rir_root: Path = DEFAULT_REAL_RIR_ROOT,
    classroom_rir_root: Path = DEFAULT_CLASSROOM_RIR_ROOT,
    max_per_room_size: int = 20000,
    max_sim_farfield: int = 12000,
    max_classroom: int = 30000,
    seed: int = 20261217,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    musan, musan_counts = collect_musan(musan_root, rng)
    sim_rirs, sim_ff_rirs, sim_stats = collect_stratified_sim_rirs(
        sim_rir_root,
        rng,
        max_per_room_size=max_per_room_size,
        max_sim_farfield=max_sim_farfield,
    )
    real_rirs, real_ff_rirs, real_stats = collect_real_rirs(real_rir_root, rng)
    classroom_rirs, classroom_stats = collect_classroom_rirs(
        classroom_rir_root,
        rng,
        max_total=max_classroom,
    )

    # Dedicated farfield_rirs pool: all real RIRs (1-5m) + medium/large simulated RIRs (RT60 0.4-1.2s)
    # Note: ClassroomAugmentor also loads `real_rirs` separately so real 1-5m RIRs get explicit sampling share!
    farfield_rirs = list(real_ff_rirs) + list(sim_ff_rirs)
    rng.shuffle(farfield_rirs)

    stats = {
        "schema_version": "aug_file_lists_v4",
        "seed": seed,
        "musan": {"total": len(musan), "by_category": musan_counts},
        "sim_rirs": sim_stats,
        "real_rirs": real_stats,
        "farfield_rirs": {
            "total": len(farfield_rirs),
            "real_farfield_count": len(real_ff_rirs),
            "sim_medium_large_rt04_12_count": len(sim_ff_rirs),
        },
        "classroom_rirs": classroom_stats,
    }

    payload = {
        "schema_version": "aug_file_lists_v4",
        "musan": musan,
        "sim_rirs": sim_rirs,
        "real_rirs": real_rirs,
        "farfield_rirs": farfield_rirs,
        "classroom_rirs": classroom_rirs,
        "stats": stats,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    stats_path = out_json.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build V4 stratified RIR & MUSAN augmentation file lists")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--musan-root", type=Path, default=DEFAULT_MUSAN_ROOT)
    ap.add_argument("--sim-rir-root", type=Path, default=DEFAULT_SIM_RIR_ROOT)
    ap.add_argument("--real-rir-root", type=Path, default=DEFAULT_REAL_RIR_ROOT)
    ap.add_argument("--classroom-rir-root", type=Path, default=DEFAULT_CLASSROOM_RIR_ROOT)
    ap.add_argument("--max-per-room-size", type=int, default=20000)
    ap.add_argument("--max-sim-farfield", type=int, default=12000)
    ap.add_argument("--max-classroom", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    stats = build_v4_aug_lists(
        out_json=args.out_json,
        musan_root=args.musan_root,
        sim_rir_root=args.sim_rir_root,
        real_rir_root=args.real_rir_root,
        classroom_rir_root=args.classroom_rir_root,
        max_per_room_size=args.max_per_room_size,
        max_sim_farfield=args.max_sim_farfield,
        max_classroom=args.max_classroom,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
