#!/usr/bin/env python3
"""Build debiased, deduplicated variable-length Arrow/Parquet training index
from the 232-shard V13.0-FAST voiceprint annotations (pure CPU).

Outputs under --out-dir (default: /root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index):
  - varlen_index.parquet  (ZSTD compressed archive)
  - varlen_index.arrow    (uncompressed Arrow IPC file for zero-copy mmap across workers)
  - spk2idx.json          (contiguous class_id -> speaker_id + PTN-115 source index)
  - build_summary.json    (exact audit counts, dedup report, Vox1 leakage exclusion, island yield)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

DEFAULT_SHARDS_DIR = Path(
    "/root/group-shared/voiceprint/annotation_v2_20261125/prod_v13_fast_32gpu_20261209_r3/shards_out"
)
DEFAULT_VOX1_PROTOCOLS = Path(
    "/root/group-shared/voiceprint/data/speech/speaker_verification/voxceleb1/protocols"
)
DEFAULT_PTN115_CKPT = Path(
    "/root/dsh-workspaces-mac/02_实验与标注_ReDimNet2/redimnet2/b6-mix-official-20261019/"
    "ptn-resume-model47-capture-20261026-v1/ptn/models/model_115.pt"
)
DEFAULT_PTN115_SPK2ID = Path(
    "/root/dsh-workspaces-mac/02_实验与标注_ReDimNet2/redimnet2/b6-mix-official-20261019/"
    "ptn-resume-model47-capture-20261026-v1/ptn/spk2id.json"
)
DEFAULT_OUT_DIR = Path(
    "/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index"
)

# 9 duration buckets (seconds): [lo, hi]
BUCKET_EDGES: Tuple[Tuple[float, float], ...] = (
    (0.25, 0.50),   # b0
    (0.50, 0.75),   # b1
    (0.75, 1.25),   # b2
    (1.25, 2.00),   # b3
    (2.00, 3.00),   # b4
    (3.00, 4.50),   # b5
    (4.50, 6.00),   # b6
    (6.00, 8.00),   # b7
    (8.00, 10.00),  # b8
)

CJK_LANGS = {"zh", "yue", "ja", "ko"}
EN_FILLERS = {
    "um", "uh", "ah", "er", "oh", "hmm", "hm", "mhm", "uhh", "umm", "eh", "mm", "huh",
}
ZH_FILLERS = {"啊", "嗯", "呃", "哦", "哎", "哈", "诶", "哼", "呀", "哇"}

TIER_DROP = 0
TIER_S = 1
TIER_A = 2
TIER_B = 3

SUB_NONE = 0
SUB_D1 = 1
SUB_D2 = 2
SUB_D3 = 3
SUB_D4 = 4
SUB_D5 = 5
SUB_D6_VOX1 = 6
SUB_D7_DUP = 7
SUB_S = 10
SUB_A1 = 21
SUB_A2 = 22
SUB_A3 = 23
SUB_A4 = 24
SUB_B1 = 31
SUB_B2 = 32
SUB_B3 = 33

DATASET_TO_ID = {"voxceleb2": 0, "voxblink2": 1, "cnceleb2": 2}
SUB_ID_TO_NAME = {
    SUB_D1: "D1_audio_nonspeech_choir",
    SUB_D2: "D2_unanimous_wrong_spk",
    SUB_D3: "D3_w2vb_or_majority_nt",
    SUB_D4: "D4_missed_mismatch",
    SUB_D5: "D5_heavy_overlap_unrescued",
    SUB_D6_VOX1: "D6_vox1_shared_video",
    SUB_D7_DUP: "D7_cross_corpus_dup_spk",
    SUB_S: "S_clean_spoken_core",
    SUB_A1: "A1_n3_safe_subspan",
    SUB_A2: "A2_hard_positive_rescue",
    SUB_A3: "A3_two_tone_rescue",
    SUB_A4: "A4_heavy_bgm_valid",
    SUB_B1: "B1_null_sv_single_rec",
    SUB_B2: "B2_high_conf_singing",
    SUB_B3: "B3_borderline_gray",
}


def load_vox1_video_ids(protocols_dir: Path) -> Set[str]:
    vids: Set[str] = set()
    if not protocols_dir.exists():
        return vids
    for fname in ("veri_test2.txt", "list_test_all2.txt", "list_test_hard2.txt", "list_test_bilingual.txt"):
        fpath = protocols_dir / fname
        if not fpath.exists():
            continue
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                for tok in (parts[1], parts[2]):
                    segs = tok.split("/")
                    if len(segs) >= 2:
                        vids.add(segs[1])
    return vids


def parse_recording_key(dataset: str, audio_path: str) -> Tuple[str, Optional[str]]:
    """Return (recording_key, youtube_video_id_or_None)."""
    if dataset in ("voxceleb2", "voxblink2"):
        # .../<raw_spk>/<yt_id>/<clip>.wav
        parts = audio_path.rsplit("/", 3)
        if len(parts) >= 3:
            yt_id = parts[-2]
            return yt_id, yt_id
        return audio_path, None
    # cnceleb2: .../<raw_spk>/<genre>-<sess>-<clip>.flac
    base = audio_path.rsplit("/", 1)[-1]
    stem = base.rsplit(".", 1)[0]
    pieces = stem.split("-")
    rec = "-".join(pieces[:2]) if len(pieces) >= 2 else stem
    return rec, None


def _parse_spans(raw: Optional[str]) -> List[Tuple[float, float]]:
    if not raw or raw == "[]" or raw == "null":
        return []
    try:
        arr = json.loads(raw)
    except Exception:
        return []
    out: List[Tuple[float, float]] = []
    for item in arr:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            s, e = float(item[0]), float(item[1])
            if e > s:
                out.append((s, e))
        elif isinstance(item, dict) and "s" in item and "e" in item:
            s, e = float(item["s"]), float(item["e"])
            if e > s:
                out.append((s, e))
    return out


def merge_intervals(spans: Sequence[Tuple[float, float]], gap: float = 0.0) -> List[Tuple[float, float]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: List[Tuple[float, float]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + gap:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def subtract_intervals(
    base: Sequence[Tuple[float, float]],
    excludes: Sequence[Tuple[float, float]],
    min_dur: float = 0.25,
) -> List[Tuple[float, float]]:
    if not base:
        return []
    if not excludes:
        return [(s, e) for s, e in base if (e - s) >= min_dur]
    exc = merge_intervals(excludes)
    result: List[Tuple[float, float]] = []
    for bs, be in base:
        cur = bs
        for es, ee in exc:
            if ee <= cur:
                continue
            if es >= be:
                break
            if es > cur and (es - cur) >= min_dur:
                result.append((cur, es))
            cur = max(cur, ee)
            if cur >= be:
                break
        if cur < be and (be - cur) >= min_dur:
            result.append((cur, be))
    return result


def classify_row(
    audio_ok: bool,
    channel: str,
    dur_s: float,
    active_voice_ratio: float,
    is_choir: bool,
    clip_sim: Optional[float],
    clip_mis: bool,
    mect_cos: Optional[float],
    w2vb_sim: Optional[float],
    sv_tiger_rescued: bool,
    overlap_ratio: float,
    n3_num_speakers: int,
    raw_nt_spans: Sequence[Tuple[float, float]],
    nt_spans_1s: Sequence[Tuple[float, float]],
) -> Tuple[int, int]:
    """Deterministic 4-tier ordered classification (DROP -> TIER-S -> TIER-A -> TIER-B)."""
    active_dur = dur_s * max(0.0, min(1.0, active_voice_ratio))
    nt_dur_1s = sum(e - s for s, e in nt_spans_1s)
    nt_ratio_1s = nt_dur_1s / max(active_dur, 1e-3)

    # ---- DROP (ordered) ----
    if (not audio_ok) or (channel == "pure_non_speech") or (active_dur < 0.25) or is_choir:
        return TIER_DROP, SUB_D1

    sim_low = (clip_sim is None) or (clip_sim < 0.35)
    mect_low_30 = (mect_cos is not None) and (mect_cos < 0.30)
    w2vb_low_30 = (w2vb_sim is None) or (w2vb_sim < 0.30)
    if clip_mis and sim_low and mect_low_30 and w2vb_low_30:
        return TIER_DROP, SUB_D2

    if ((w2vb_sim is not None and w2vb_sim < 0.25) or (nt_ratio_1s >= 0.50)) and (
        mect_cos is not None and mect_cos < 0.35
    ):
        return TIER_DROP, SUB_D3

    if (
        (not clip_mis)
        and (clip_sim is not None and clip_sim < 0.35)
        and (mect_cos is not None and mect_cos < 0.20)
        and (w2vb_sim is None or w2vb_sim < 0.30)
    ):
        return TIER_DROP, SUB_D4

    if (overlap_ratio >= 0.25) and (not sv_tiger_rescued):
        return TIER_DROP, SUB_D5

    # ---- TIER-S (clean spoken core) ----
    if (
        channel == "spoken"
        and (not clip_mis)
        and n3_num_speakers == 1
        and overlap_ratio < 0.15
        and len(nt_spans_1s) == 0
        and len(raw_nt_spans) == 0
        and (clip_sim is not None)
        and (mect_cos is None or mect_cos >= 0.30)
        and (w2vb_sim is None or w2vb_sim >= 0.30)
    ):
        return TIER_S, SUB_S

    # ---- TIER-A (hard positives & safe sub-spans) ----
    # A3: #020-type two-tone rescue (n3==1 & !mis & raw_nt!=[] & strong whole-clip SV)
    if (
        channel in ("spoken", "spoken_heavy_bgm")
        and n3_num_speakers == 1
        and (not clip_mis)
        and len(raw_nt_spans) > 0
        and len(nt_spans_1s) == 0
        and (
            (clip_sim is not None and clip_sim >= 0.35)
            or (mect_cos is not None and mect_cos >= 0.30)
        )
    ):
        return TIER_A, SUB_A3

    # A4: heavy BGM valid spoken
    if (
        channel == "spoken_heavy_bgm"
        and (not clip_mis)
        and n3_num_speakers == 1
        and len(nt_spans_1s) == 0
        and (clip_sim is not None)
        and (mect_cos is None or mect_cos >= 0.25)
    ):
        return TIER_A, SUB_A4

    # A1: n3 >= 2 safe sub-span candidate (crop out overlap +/- 0.15s & nt_1s +/- 0.20s)
    if channel in ("spoken", "spoken_heavy_bgm") and n3_num_speakers >= 2 and (not clip_mis):
        return TIER_A, SUB_A1

    # A2: w2vb/mect hard positive or tiger-rescued overlap
    if (
        channel in ("spoken", "spoken_heavy_bgm")
        and (
            sv_tiger_rescued
            or (w2vb_sim is not None and w2vb_sim >= 0.35)
            or (mect_cos is not None and mect_cos >= 0.40)
        )
    ):
        return TIER_A, SUB_A2

    # ---- TIER-B (guarded pool) ----
    if channel in ("spoken", "spoken_heavy_bgm") and (clip_sim is None) and (not clip_mis):
        return TIER_B, SUB_B1

    if "singing" in channel and (not clip_mis):
        return TIER_B, SUB_B2

    return TIER_B, SUB_B3


def extract_gap_aware_word_islands(
    words_raw: Optional[str],
    iso_lang: str,
    median_disag_ms: Optional[float],
    dur_s: float,
    safe_spans: Sequence[Tuple[float, float]],
    nvv_spans: Sequence[Tuple[float, float]],
    max_islands: int = 8,
) -> List[Tuple[int, int, int]]:
    """Extract up to max_islands clean 1..4 word/char islands as (start_ms, end_ms, flags).

    Flags bitmask:
      bit 0 (1): left edge tight (<15ms neighbor gap -> apply 5-10ms Hann fade-in)
      bit 1 (2): right edge tight (<15ms neighbor gap -> apply 5-10ms Hann fade-out)
    """
    if not words_raw or words_raw == "[]" or words_raw == "null":
        return []
    if median_disag_ms is not None and (math.isnan(median_disag_ms) or median_disag_ms > 35.0):
        return []
    if not safe_spans:
        return []
    try:
        words = json.loads(words_raw)
    except Exception:
        return []
    if not words:
        return []

    is_cjk = (iso_lang or "").lower() in CJK_LANGS
    k_min = 2 if is_cjk else 1
    k_max = 10 if is_cjk else 4
    min_dur = 0.25 if is_cjk else 0.28

    # Parse clean word list with timestamps
    parsed: List[Tuple[float, float, str, float, float, float]] = []
    for w in words:
        s = float(w.get("s", 0.0))
        e = float(w.get("e", 0.0))
        if e <= s:
            continue
        tok = str(w.get("w", "")).strip().lower()
        ds = float(w.get("ds_ms", 0.0) or 0.0)
        de = float(w.get("de_ms", 0.0) or 0.0)
        pr = float(w.get("pr", 1.0) if w.get("pr") is not None else 1.0)
        parsed.append((s, e, tok, ds, de, pr))
    n = len(parsed)
    if n < k_min:
        return []

    def _inside_safe(ts: float, te: float) -> bool:
        for ss, se in safe_spans:
            if ts >= ss - 1e-3 and te <= se + 1e-3:
                return True
        return False

    def _nvv_dist_left(ts: float) -> float:
        best = ts  # distance to 0.0
        for ns, ne in nvv_spans:
            if ne <= ts:
                d = ts - ne
                if d < best:
                    best = d
            elif ns < ts < ne:
                return 0.0
        return best

    def _nvv_dist_right(te: float) -> float:
        best = max(0.0, dur_s - te)
        for ns, ne in nvv_spans:
            if ns >= te:
                d = ns - te
                if d < best:
                    best = d
            elif ns < te < ne:
                return 0.0
        return best

    candidates: List[Tuple[int, int, int, float]] = []  # (s_ms, e_ms, flags, score)
    # Stride across clip to maximize diversity across k=k_min..k_max up to max_islands
    for k in range(k_min, min(k_max + 1, n + 1)):
        k_cands = 0
        for i in range(0, n - k + 1):
            ws, _, tok0, ds0, _, _ = parsed[i]
            _, we, _, _, de_last, _ = parsed[i + k - 1]
            span_dur = we - ws
            if span_dur < min_dur or span_dur > 2.0:
                continue
            if max(ds0, de_last) > 60.0:
                continue
            # Check internal gap <= 0.30s, min pr >= 0.50, and fillers on k==1
            ok = True
            min_pr = 1.0
            for j in range(i, i + k):
                _, _, tj, _, _, prj = parsed[j]
                if prj < min_pr:
                    min_pr = prj
                if j > i and (parsed[j][0] - parsed[j - 1][1]) > 0.30:
                    ok = False
                    break
            if not ok or min_pr < 0.50:
                continue
            if k == 1 and (tok0 in EN_FILLERS or tok0 in ZH_FILLERS):
                continue
            if not _inside_safe(ws, we):
                continue

            # Gap-aware + NVV-guarded asymmetric padding
            gap_l = (ws - parsed[i - 1][1]) if i > 0 else ws
            gap_r = (parsed[i + k][0] - we) if (i + k) < n else max(0.0, dur_s - we)
            nvv_l = _nvv_dist_left(ws)
            nvv_r = _nvv_dist_right(we)

            tight_l = gap_l < 0.015
            tight_r = gap_r < 0.015
            pad_l = 0.0 if tight_l else min(0.015, max(0.0, gap_l - 0.005), nvv_l, ws)
            pad_r = 0.0 if tight_r else min(0.015, max(0.0, gap_r - 0.005), nvv_r, max(0.0, dur_s - we))

            s_adj = max(0.0, ws - pad_l)
            e_adj = min(dur_s, we + pad_r)
            if (e_adj - s_adj) < 0.25:
                continue
            flags = (1 if tight_l else 0) | (2 if tight_r else 0)
            # Score prefers lower boundary disagreement and higher pr
            score = min_pr - 0.005 * max(ds0, de_last)
            s_ms_clamped = min(0xFFFFFFFF, max(0, int(round(s_adj * 1000))))
            e_ms_clamped = min(0xFFFFFFFF, max(0, int(round(e_adj * 1000))))
            candidates.append((s_ms_clamped, e_ms_clamped, flags, score))
            k_cands += 1
            if k_cands >= 32 or len(candidates) >= 256:
                break
        if len(candidates) >= 256:
            break

    if not candidates:
        return []
    # Select up to max_islands evenly distributed across duration buckets
    candidates.sort(key=lambda x: (-x[3], x[0]))
    selected: List[Tuple[int, int, int]] = []
    seen_intervals: List[Tuple[int, int]] = []
    for s_ms, e_ms, fl, _ in candidates:
        # Avoid near-duplicate windows (>75% overlap with already selected)
        dup = False
        for ps, pe in seen_intervals:
            inter = min(e_ms, pe) - max(s_ms, ps)
            union = max(e_ms, pe) - min(s_ms, ps)
            if union > 0 and (inter / union) > 0.75:
                dup = True
                break
        if not dup:
            selected.append((s_ms, e_ms, fl))
            seen_intervals.append((s_ms, e_ms))
            if len(selected) >= max_islands:
                break
    return selected


def compute_bucket_mask(vad_spans_ms: Sequence[Tuple[int, int]], word_islands: Sequence[Tuple[int, int, int]]) -> int:
    mask = 0
    max_vad = max(((e - s) / 1000.0 for s, e in vad_spans_ms), default=0.0)
    # Any VAD span of length L can supply crops in all buckets whose lower bound <= L
    for b_idx, (lo, hi) in enumerate(BUCKET_EDGES):
        if max_vad >= lo:
            mask |= (1 << b_idx)
    for s_ms, e_ms, _ in word_islands:
        d = (e_ms - s_ms) / 1000.0
        for b_idx, (lo, hi) in enumerate(BUCKET_EDGES):
            if lo <= d <= hi:
                mask |= (1 << b_idx)
                break
    return mask


# Worker global context (set once per process)
_G_VOX1_VIDS: Set[str] = set()
_G_DUP_B_SPKS: Set[str] = set()


def _init_worker(vox1_vids: Set[str], dup_b_spks: Set[str]):
    global _G_VOX1_VIDS, _G_DUP_B_SPKS
    _G_VOX1_VIDS = vox1_vids
    _G_DUP_B_SPKS = dup_b_spks


NEEDED_COLS = [
    "dataset", "speaker_id", "audio_path", "audio_ok", "dur_s", "rms_db", "snr_est_db",
    "voice_spans_json", "active_voice_ratio", "overlap_spans_json", "overlap_ratio",
    "n3_num_speakers", "channel", "is_choir_suspect",
    "clip_speaker_sim", "clip_speaker_mismatch", "sv_mect_cos", "w2vb_speaker_sim",
    "sv_tiger_rescued", "non_target_spans_json", "iso_lang", "words_json",
    "median_disag_ms", "nvv_events_json",
]


def _process_one_shard(shard_path_str: str) -> Dict[str, Any]:
    shard_path = Path(shard_path_str)
    table = pq.read_table(shard_path, columns=NEEDED_COLS)
    d = table.to_pydict()
    n = table.num_rows

    kept_rows = {
        "speaker_id": [],
        "dataset_id": [],
        "audio_path": [],
        "rec_key": [],
        "tier": [],
        "sub_tier": [],
        "dur_ms": [],
        "rms_db": [],
        "snr_db": [],
        "mect_cos": [],
        "clip_sim": [],
        "iso_lang": [],
        "vad_starts_ms": [],
        "vad_ends_ms": [],
        "word_starts_ms": [],
        "word_ends_ms": [],
        "word_flags": [],
        "bucket_mask": [],
    }

    counts = Counter()
    ds_tier_counts = Counter()
    spk_total = Counter()
    spk_bad_id = Counter()  # D2 + D3 + D4
    word_island_clips = 0
    total_word_islands = 0

    for i in range(n):
        ds = d["dataset"][i] or ""
        spk = d["speaker_id"][i] or ""
        path = d["audio_path"][i] or ""
        spk_total[spk] += 1

        rec_key, yt_id = parse_recording_key(ds, path)
        if yt_id is not None and yt_id in _G_VOX1_VIDS:
            counts[SUB_D6_VOX1] += 1
            ds_tier_counts[(ds, TIER_DROP)] += 1
            continue
        if spk in _G_DUP_B_SPKS:
            counts[SUB_D7_DUP] += 1
            ds_tier_counts[(ds, TIER_DROP)] += 1
            continue

        audio_ok = bool(d["audio_ok"][i])
        dur_s = float(d["dur_s"][i] or 0.0)
        avr = float(d["active_voice_ratio"][i] or 0.0)
        is_choir = bool(d["is_choir_suspect"][i])
        channel = d["channel"][i] or ""
        clip_sim = d["clip_speaker_sim"][i]
        if clip_sim is not None and math.isnan(clip_sim):
            clip_sim = None
        clip_mis = bool(d["clip_speaker_mismatch"][i])
        mect_cos = d["sv_mect_cos"][i]
        if mect_cos is not None and math.isnan(mect_cos):
            mect_cos = None
        w2vb_sim = d["w2vb_speaker_sim"][i]
        if w2vb_sim is not None and math.isnan(w2vb_sim):
            w2vb_sim = None
        tiger = bool(d["sv_tiger_rescued"][i])
        ovl_ratio = float(d["overlap_ratio"][i] or 0.0)
        n3 = int(d["n3_num_speakers"][i] or 0)

        raw_nt = _parse_spans(d["non_target_spans_json"][i])
        nt_1s = [(s, e) for s, e in raw_nt if (e - s) >= 1.0]

        tier, sub = classify_row(
            audio_ok, channel, dur_s, avr, is_choir,
            clip_sim, clip_mis, mect_cos, w2vb_sim, tiger,
            ovl_ratio, n3, raw_nt, nt_1s,
        )
        counts[sub] += 1
        ds_tier_counts[(ds, tier)] += 1
        if sub in (SUB_D2, SUB_D3, SUB_D4):
            spk_bad_id[spk] += 1
        if tier == TIER_DROP:
            continue

        # Build safe VAD spans
        voice_spans = merge_intervals(_parse_spans(d["voice_spans_json"][i]), gap=0.40)
        if not voice_spans and dur_s >= 0.25:
            voice_spans = [(0.0, dur_s)]
        excludes: List[Tuple[float, float]] = []
        ovl_spans = _parse_spans(d["overlap_spans_json"][i])
        for s, e in ovl_spans:
            excludes.append((max(0.0, s - 0.15), min(dur_s, e + 0.15)))
        for s, e in nt_1s:
            excludes.append((max(0.0, s - 0.20), min(dur_s, e + 0.20)))
        safe_spans = subtract_intervals(voice_spans, excludes, min_dur=0.25)
        if not safe_spans:
            # For A1 multi-speaker clips with zero remaining safe span, drop cleanly
            if sub == SUB_A1:
                counts[sub] -= 1
                counts[SUB_D5] += 1
                ds_tier_counts[(ds, tier)] -= 1
                ds_tier_counts[(ds, TIER_DROP)] += 1
                continue
            safe_spans = [(0.0, dur_s)]

        # Keep top-4 longest safe VAD spans
        safe_top4 = sorted(safe_spans, key=lambda x: -(x[1] - x[0]))[:4]
        safe_top4.sort()
        vad_s_ms = [min(0xFFFFFFFF, max(0, int(round(s * 1000)))) for s, _ in safe_top4]
        vad_e_ms = [min(0xFFFFFFFF, max(0, int(round(e * 1000)))) for _, e in safe_top4]

        # Extract gap-aware word islands only for eligible non-singing spoken tiers
        iso_lang = d["iso_lang"][i] or ""
        w_islands: List[Tuple[int, int, int]] = []
        if sub in (SUB_S, SUB_A3, SUB_A1, SUB_A4, SUB_A2, SUB_B1):
            nvv_spans = _parse_spans(d["nvv_events_json"][i])
            w_islands = extract_gap_aware_word_islands(
                d["words_json"][i],
                iso_lang,
                d["median_disag_ms"][i],
                dur_s,
                safe_top4,
                nvv_spans,
                max_islands=8,
            )
        if w_islands:
            word_island_clips += 1
            total_word_islands += len(w_islands)

        bmask = compute_bucket_mask(list(zip(vad_s_ms, vad_e_ms)), w_islands)

        kept_rows["speaker_id"].append(spk)
        kept_rows["dataset_id"].append(DATASET_TO_ID.get(ds, 255))
        kept_rows["audio_path"].append(path)
        kept_rows["rec_key"].append(rec_key)
        kept_rows["tier"].append(tier)
        kept_rows["sub_tier"].append(sub)
        kept_rows["dur_ms"].append(min(0xFFFFFFFF, max(0, int(round(dur_s * 1000)))))
        kept_rows["rms_db"].append(float(d["rms_db"][i] if d["rms_db"][i] is not None else -30.0))
        kept_rows["snr_db"].append(float(d["snr_est_db"][i] if d["snr_est_db"][i] is not None else 15.0))
        kept_rows["mect_cos"].append(float(mect_cos if mect_cos is not None else -1.0))
        kept_rows["clip_sim"].append(float(clip_sim if clip_sim is not None else -1.0))
        kept_rows["iso_lang"].append(iso_lang)
        kept_rows["vad_starts_ms"].append(vad_s_ms)
        kept_rows["vad_ends_ms"].append(vad_e_ms)
        kept_rows["word_starts_ms"].append([x[0] for x in w_islands])
        kept_rows["word_ends_ms"].append([x[1] for x in w_islands])
        kept_rows["word_flags"].append([x[2] for x in w_islands])
        kept_rows["bucket_mask"].append(bmask)

    schema = pa.schema([
        ("speaker_id", pa.string()),
        ("dataset_id", pa.uint8()),
        ("audio_path", pa.string()),
        ("rec_key", pa.string()),
        ("tier", pa.uint8()),
        ("sub_tier", pa.uint8()),
        ("dur_ms", pa.uint32()),
        ("rms_db", pa.float32()),
        ("snr_db", pa.float32()),
        ("mect_cos", pa.float32()),
        ("clip_sim", pa.float32()),
        ("iso_lang", pa.string()),
        ("vad_starts_ms", pa.list_(pa.uint32())),
        ("vad_ends_ms", pa.list_(pa.uint32())),
        ("word_starts_ms", pa.list_(pa.uint32())),
        ("word_ends_ms", pa.list_(pa.uint32())),
        ("word_flags", pa.list_(pa.uint8())),
        ("bucket_mask", pa.uint16()),
    ])
    pa_tbl = pa.table(kept_rows, schema=schema)
    return {
        "shard": shard_path.name,
        "n_in": n,
        "table": pa_tbl,
        "counts": dict(counts),
        "ds_tier_counts": {f"{k[0]}:{k[1]}": v for k, v in ds_tier_counts.items()},
        "spk_total": dict(spk_total),
        "spk_bad_id": dict(spk_bad_id),
        "word_island_clips": word_island_clips,
        "total_word_islands": total_word_islands,
    }


def detect_cross_corpus_duplicates(
    shard_paths: Sequence[Path],
    ptn_ckpt_path: Path,
    ptn_spk2id_path: Path,
    video_cos_thresh: float = 0.55,
) -> Tuple[Set[str], Dict[str, Any]]:
    """Detect VoxCeleb2 ∩ VoxBlink2 colliding YouTube videos and verify identity via PTN-115 W0."""
    import torch

    vox2_vid_to_spks: Dict[str, Set[str]] = defaultdict(set)
    vb2_vid_to_spks: Dict[str, Set[str]] = defaultdict(set)

    # Fast columnar scan of only (dataset, speaker_id, audio_path)
    for sp in shard_paths:
        tbl = pq.read_table(sp, columns=["dataset", "speaker_id", "audio_path"])
        ds_col = tbl["dataset"].to_pylist()
        if not ds_col:
            continue
        ds0 = ds_col[0]
        if ds0 == "cnceleb2":
            continue
        spk_col = tbl["speaker_id"].to_pylist()
        path_col = tbl["audio_path"].to_pylist()
        target = vox2_vid_to_spks if ds0 == "voxceleb2" else vb2_vid_to_spks
        for s, p in zip(spk_col, path_col):
            _, yt = parse_recording_key(ds0, p)
            if yt:
                target[yt].add(s)

    shared_vids = sorted(set(vox2_vid_to_spks.keys()) & set(vb2_vid_to_spks.keys()))
    pair_vids: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for v in shared_vids:
        for a in vox2_vid_to_spks[v]:
            for b in vb2_vid_to_spks[v]:
                pair_vids[(a, b)].append(v)

    with open(ptn_spk2id_path, "r", encoding="utf-8") as f:
        spk2id = json.load(f)
    ckpt = torch.load(ptn_ckpt_path, map_location="cpu", weights_only=False)
    W = ckpt["model"]["projection.weight"].float()
    N = len(spk2id)
    W0 = torch.nn.functional.normalize(W[:N], dim=1)

    dup_b_spks: Set[str] = set()
    confirmed_pairs = []
    interview_pairs = []
    for (a, b), vids in sorted(pair_vids.items()):
        ia = spk2id.get(a)
        ib = spk2id.get(b)
        cos_val = float((W0[ia] * W0[ib]).sum().item()) if (ia is not None and ib is not None) else -1.0
        rec = {"vox2_spk": a, "vb2_spk": b, "n_shared_videos": len(vids), "ptn_w0_cos": round(cos_val, 4)}
        if cos_val >= video_cos_thresh:
            dup_b_spks.add(b)
            confirmed_pairs.append(rec)
        else:
            interview_pairs.append(rec)

    report = {
        "shared_youtube_videos": len(shared_vids),
        "total_colliding_pairs": len(pair_vids),
        "confirmed_same_speaker_pairs": len(confirmed_pairs),
        "dropped_vb2_duplicate_speakers": len(dup_b_spks),
        "kept_different_speaker_interview_pairs": len(interview_pairs),
        "threshold": video_cos_thresh,
        "confirmed_examples": confirmed_pairs[:10],
        "interview_examples": interview_pairs[:10],
    }
    return dup_b_spks, report


def main():
    ap = argparse.ArgumentParser(description="Build debiased varlen Arrow/Parquet training index (CPU)")
    ap.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    ap.add_argument("--vox1-protocols", type=Path, default=DEFAULT_VOX1_PROTOCOLS)
    ap.add_argument("--ptn-ckpt", type=Path, default=DEFAULT_PTN115_CKPT)
    ap.add_argument("--ptn-spk2id", type=Path, default=DEFAULT_PTN115_SPK2ID)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument(
        "--min-utts-per-spk",
        "--min-spk-clips",
        dest="min_utts_per_spk",
        type=int,
        default=4,
        help="Minimum trainable spoken clips per speaker (drops dead classes < N)",
    )
    ap.add_argument("--limit-shards", type=int, default=0, help="For smoke tests only (0 = all 232 shards)")
    args = ap.parse_args()

    t0 = time.time()
    shard_paths = sorted(args.shards_dir.glob("shard_*_v7_final.parquet"))
    if args.limit_shards > 0:
        shard_paths = shard_paths[: args.limit_shards]
    assert shard_paths, f"No shards found under {args.shards_dir}"
    print(f"[1/5] Found {len(shard_paths)} shards under {args.shards_dir}")

    vox1_vids = load_vox1_video_ids(args.vox1_protocols)
    print(f"[2/5] Loaded {len(vox1_vids)} VoxCeleb1 YouTube video IDs for leakage exclusion")

    dup_b_spks, dedup_report = detect_cross_corpus_duplicates(
        shard_paths, args.ptn_ckpt, args.ptn_spk2id, video_cos_thresh=0.55
    )
    print(
        f"[3/5] Cross-corpus dedup: {dedup_report['shared_youtube_videos']} shared videos, "
        f"{dedup_report['confirmed_same_speaker_pairs']} same-speaker pairs -> dropping "
        f"{len(dup_b_spks)} duplicate VB2 speakers (keeping {dedup_report['kept_different_speaker_interview_pairs']} interview pairs)"
    )

    print(f"[4/5] Processing {len(shard_paths)} shards with {args.workers} CPU workers...")
    shard_tables: List[pa.Table] = []
    agg_counts = Counter()
    agg_ds_tier = Counter()
    agg_spk_total = Counter()
    agg_spk_bad = Counter()
    total_in = 0
    total_w_clips = 0
    total_w_islands = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(vox1_vids, dup_b_spks),
    ) as ex:
        futs = [ex.submit(_process_one_shard, str(p)) for p in shard_paths]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            total_in += res["n_in"]
            shard_tables.append(res["table"])
            agg_counts.update(res["counts"])
            agg_ds_tier.update(res["ds_tier_counts"])
            agg_spk_total.update(res["spk_total"])
            agg_spk_bad.update(res["spk_bad_id"])
            total_w_clips += res["word_island_clips"]
            total_w_islands += res["total_word_islands"]
            if done % 40 == 0 or done == len(shard_paths):
                print(f"  completed {done}/{len(shard_paths)} shards ({time.time() - t0:.1f}s)")

    full_tbl = pa.concat_tables(shard_tables)
    del shard_tables

    # Speaker-level guardrails: polluted speakers (>30% D2+D3+D4 & >=5 clips -> TIER-S only) + min-spk-clips floor
    polluted_spks = {
        s for s, tot in agg_spk_total.items()
        if tot >= 5 and (agg_spk_bad.get(s, 0) / tot) > 0.30
    }
    spk_col = full_tbl["speaker_id"].to_pylist()
    tier_col = full_tbl["tier"].to_pylist()
    sub_col = full_tbl["sub_tier"].to_pylist()

    keep_after_polluted = [
        (t == TIER_S) if (s in polluted_spks) else True
        for s, t in zip(spk_col, tier_col)
    ]
    # Count trainable spoken clips (excluding singing B2 and gray B3) so dead classes (<min_utts_per_spk) are pruned
    all_surviving_spks = {s for s, k in zip(spk_col, keep_after_polluted) if k}
    spk_trainable = Counter()
    for s, sub, k in zip(spk_col, sub_col, keep_after_polluted):
        if k and sub not in (SUB_B2, SUB_B3):
            spk_trainable[s] += 1

    dropped_thin_spks = {s for s in all_surviving_spks if spk_trainable.get(s, 0) < args.min_utts_per_spk}
    final_mask = pa.array([
        k and (s not in dropped_thin_spks)
        for s, k in zip(spk_col, keep_after_polluted)
    ])
    final_tbl = full_tbl.filter(final_mask)
    del full_tbl

    # Compute exact post-filter word-island counts from final_tbl
    final_w_lens = [len(x) for x in final_tbl["word_starts_ms"].to_pylist()]
    final_w_clips = sum(1 for ln in final_w_lens if ln > 0)
    final_w_islands = sum(final_w_lens)

    # Build contiguous speaker_id -> class_id + PTN-115 source index mapping
    with open(args.ptn_spk2id, "r", encoding="utf-8") as f:
        ptn_spk2id = json.load(f)
    final_spks = sorted(set(final_tbl["speaker_id"].to_pylist()))
    spk_to_cls = {s: idx for idx, s in enumerate(final_spks)}
    cls_col = pa.array([spk_to_cls[s] for s in final_tbl["speaker_id"].to_pylist()], type=pa.int32())
    final_tbl = final_tbl.append_column("class_id", cls_col)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pq_out = args.out_dir / "varlen_index.parquet"
    ipc_out = args.out_dir / "varlen_index.arrow"
    spk_out = args.out_dir / "spk2idx.json"
    sum_out = args.out_dir / "build_summary.json"

    print(f"[5/5] Writing {final_tbl.num_rows:,} rows / {len(final_spks):,} speakers to {args.out_dir} ...")
    pq.write_table(final_tbl, pq_out, compression="zstd", compression_level=3)
    with pa.OSFile(str(ipc_out), "wb") as sink:
        with pa_ipc.new_file(sink, final_tbl.schema) as writer:
            writer.write_table(final_tbl)

    spk_meta = {
        "num_classes": len(final_spks),
        "spk2class": spk_to_cls,
        "class_to_ptn115_idx": [int(ptn_spk2id[s]) for s in final_spks],
    }
    with open(spk_out, "w", encoding="utf-8") as f:
        json.dump(spk_meta, f)

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "shards_processed": len(shard_paths),
        "total_input_rows": total_in,
        "final_kept_rows": final_tbl.num_rows,
        "final_kept_speakers": len(final_spks),
        "polluted_speakers_restricted_to_tier_s": len(polluted_spks),
        "dropped_thin_speakers_lt_min_clips": len(dropped_thin_spks),
        "min_utts_per_spk": args.min_utts_per_spk,
        "min_spk_clips": args.min_utts_per_spk,
        "clips_with_word_islands": final_w_clips,
        "total_word_islands": final_w_islands,
        "pre_filter_clips_with_word_islands": total_w_clips,
        "pre_filter_total_word_islands": total_w_islands,
        "sub_tier_counts": {SUB_ID_TO_NAME.get(k, str(k)): v for k, v in sorted(agg_counts.items())},
        "dataset_tier_counts": dict(sorted(agg_ds_tier.items())),
        "cross_corpus_dedup": dedup_report,
        "files": {
            "parquet_bytes": pq_out.stat().st_size,
            "arrow_ipc_bytes": ipc_out.stat().st_size,
        },
    }
    with open(sum_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
