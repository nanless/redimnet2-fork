#!/usr/bin/env python3
"""Build V4 Clean Metadata Overlay: Elem C1 RTTM Purification, 2,236 Dup-PCM Purge,
187k ASR Hallucination Mask, Tightened <=25ms Word Islands, & Global 153k Acoustic Dedup
+ VOICES / All-11-Eval Zero-Leakage Audit.

Never copies raw audio (vePFS-safe: writes compact Parquet/NPY/JSON overlays < 100 MB).
Uses CPU multiprocessing + single GPU (set CUDA_VISIBLE_DEVICES=1 on dev_a800_2gpus).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import soundfile as sf
from scipy import signal
import torch
import torch.nn.functional as F
import yaml

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.varlen_data.build_varlen_index import CJK_LANGS, EN_FILLERS, ZH_FILLERS, merge_intervals

# Default server paths
DEFAULT_V3_INDEX_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index")
DEFAULT_V2_CENTROID_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/lm1_loo_centroids")
DEFAULT_ELEM_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/elementary_classroom_v3")
DEFAULT_LEGACY_PARQUET_DIR = Path("/root/group-shared/voiceprint/annotation_v2_20261125/legacy_compact_parquet")
DEFAULT_OUT_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v4_clean")
DEFAULT_SOUP50_CKPT = Path(
    "/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e4_candidates/soup_50_e1_e4.pt"
)
DEFAULT_B6_CFG = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/lm_config.yaml")
DATA_SV = Path("/root/group-shared/voiceprint/data/speech/speaker_verification")
DATA_SE = Path("/root/group-shared/voiceprint/data/speech/speech_enhancement")
ELEM_CROSS_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/elem_crosslesson_v1")
ONLINE_50KIDS_ROOT = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_verification/online_data_20250530_50kids/downloaded_audio"
)

# Exact ASR hallucination detectors (matching audit_11m_qwen3_asr_transcripts.py)
RE_BOILERPLATE = re.compile(
    r"(?:thank you for watching|thanks for watching|please subscribe|like and subscribe|don't forget to subscribe|"
    r"subtitles by|amara\.org|captioned by|copyright|all rights reserved|"
    r"感谢观看|谢谢观看|谢谢收看|请不吝点赞|订阅|转发|打赏|字幕由|优酷|腾讯视频|哔哩哔哩|欢迎订阅|点赞关注)",
    re.I,
)
RE_WORD_TOK = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|"
    r"[A-Za-z0-9'\u00c0-\u024f\u0400-\u04ff\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f]+"
)


# ---------------------------------------------------------------------------
# 1. Pure-Python testable helpers (A-P0-3 & A-P1-3)
# ---------------------------------------------------------------------------
def is_asr_hallucination_text(raw_text: Optional[str]) -> bool:
    """Detect upstream ASR hallucination loops (3x token repeat, 3x 2..5-gram loop, >900B, boilerplate)."""
    if not raw_text:
        return False
    s = raw_text.strip()
    if not s:
        return False
    if len(s.encode("utf-8")) > 900:
        return True
    if RE_BOILERPLATE.search(s):
        return True
    toks = RE_WORD_TOK.findall(s)
    n = len(toks)
    if n < 3:
        return False
    low = [t.lower() for t in toks]
    # 3+ consecutive identical tokens
    run = 1
    for i in range(1, n):
        if low[i] == low[i - 1]:
            run += 1
            if run >= 3:
                return True
        else:
            run = 1
    # 3+ consecutive identical 2..5-gram phrases
    if n >= 6:
        for g in (2, 3, 4, 5):
            if n < g * 3:
                continue
            for i in range(0, n - g * 3 + 1):
                pat = low[i : i + g]
                if low[i + g : i + 2 * g] == pat and low[i + 2 * g : i + 3 * g] == pat:
                    return True
    return False


def extract_gap_aware_word_islands_v4(
    words_raw: Optional[str],
    iso_lang: str,
    median_disag_ms: Optional[float],
    dur_s: float,
    safe_spans: Sequence[Tuple[float, float]],
    nvv_spans: Sequence[Tuple[float, float]],
    raw_text: Optional[str] = None,
    max_boundary_err_ms: float = 25.0,
    max_islands: int = 8,
) -> List[Tuple[int, int, int]]:
    """V4 word-island extractor (A-P1-3): rejects ASR hallucination loops & tightens boundary error <= 25ms."""
    if is_asr_hallucination_text(raw_text):
        return []
    if not words_raw or words_raw == "[]" or words_raw == "null":
        return []
    if median_disag_ms is not None and (math.isnan(median_disag_ms) or median_disag_ms > max_boundary_err_ms):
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
        best = ts
        for ns, ne in nvv_spans:
            if ne <= ts:
                best = min(best, ts - ne)
            elif ns < ts < ne:
                return 0.0
        return best

    def _nvv_dist_right(te: float) -> float:
        best = max(0.0, dur_s - te)
        for ns, ne in nvv_spans:
            if ns >= te:
                best = min(best, ns - te)
            elif ns < te < ne:
                return 0.0
        return best

    candidates: List[Tuple[int, int, int, float]] = []
    for k in range(k_min, min(k_max + 1, n + 1)):
        for i in range(0, n - k + 1):
            ws, _, tok0, ds0, _, _ = parsed[i]
            _, we, _, _, de_last, _ = parsed[i + k - 1]
            span_dur = we - ws
            if span_dur < min_dur or span_dur > 2.0:
                continue
            # A-P1-3: tightened boundary error tolerance <= 25ms (was 60ms!)
            if max(ds0, de_last) > max_boundary_err_ms:
                continue
            ok = True
            min_pr = 1.0
            for j in range(i, i + k):
                _, _, _, _, _, prj = parsed[j]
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

            gap_l = (ws - parsed[i - 1][1]) if i > 0 else ws
            gap_r = (parsed[i + k][0] - we) if (i + k) < n else max(0.0, dur_s - we)
            nvv_l = _nvv_dist_left(ws)
            nvv_r = _nvv_dist_right(we)
            pad_l = min(0.025, 0.4 * min(gap_l, nvv_l))
            pad_r = min(0.025, 0.4 * min(gap_r, nvv_r))
            s_ms = max(0, int(round((ws - pad_l) * 1000.0)))
            e_ms = min(int(round(dur_s * 1000.0)), int(round((we + pad_r) * 1000.0)))
            if e_ms - s_ms < int(round(min_dur * 1000.0)):
                continue
            flags = (1 if gap_l < 0.015 else 0) | (2 if gap_r < 0.015 else 0)
            score = min_pr - 0.01 * max(ds0, de_last) - (0.15 if flags == 3 else 0.0)
            candidates.append((s_ms, e_ms, flags, score))

    candidates.sort(key=lambda x: (-x[3], x[0]))
    out: List[Tuple[int, int, int]] = []
    for s_ms, e_ms, fl, _ in candidates:
        if any(abs(s_ms - os_) < 120 and abs(e_ms - oe_) < 120 for os_, oe_, _ in out):
            continue
        out.append((s_ms, e_ms, fl))
        if len(out) >= max_islands:
            break
    return out



def _merge_spans(spans: Sequence[Tuple[float, float]], gap_s: float = 0.0) -> List[Tuple[float, float]]:
    if not spans:
        return []
    ordered = sorted((float(s), float(e)) for s, e in spans if float(e) > float(s))
    if not ordered:
        return []
    out = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = out[-1]
        if s <= pe + gap_s:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out

def purify_elem_c1_rttm_intervals(
    vad_intervals: Sequence[Sequence[float]],
    rttm_segments: Sequence[Sequence[Any]],
    target_speaker_id: int,
    min_dur_s: float = 0.35,
) -> Tuple[List[List[float]], float, bool]:
    """Intersect VAD intervals with pure non-overlapping target-speaker RTTM intervals (A-P0-3).

    Returns (purified_intervals_sec, total_pure_dur_s, kept).
    """
    if target_speaker_id is None or int(target_speaker_id) < 0:
        return [], 0.0, False
    tgt_str = str(int(target_speaker_id))

    tgt_spans: List[Tuple[float, float]] = []
    other_spans: List[Tuple[float, float]] = []
    for seg in rttm_segments:
        if len(seg) < 3:
            continue
        s, e, spk = float(seg[0]), float(seg[1]), str(seg[2])
        if e <= s:
            continue
        if spk == tgt_str:
            tgt_spans.append((s, e))
        else:
            other_spans.append((s, e))

    if not tgt_spans:
        return [], 0.0, False

    tgt_merged = _merge_spans(tgt_spans, gap_s=0.0)
    other_merged = _merge_spans(other_spans, gap_s=0.0)

    # Subtract all non-target speaker intervals from target intervals
    pure_tgt: List[Tuple[float, float]] = []
    for ts, te in tgt_merged:
        rem = [(ts, te)]
        for os_, oe_ in other_merged:
            nxt: List[Tuple[float, float]] = []
            for a, b in rem:
                if oe_ <= a or os_ >= b:
                    nxt.append((a, b))
                else:
                    if os_ > a:
                        nxt.append((a, os_))
                    if oe_ < b:
                        nxt.append((oe_, b))
            rem = nxt
        pure_tgt.extend(rem)

    vad_clean = _merge_spans(
        [(float(v[0]), float(v[1])) for v in vad_intervals if len(v) >= 2 and float(v[1]) > float(v[0])],
        gap_s=0.0,
    )
    if not vad_clean or not pure_tgt:
        return [], 0.0, False

    inter: List[Tuple[float, float]] = []
    for a, b in pure_tgt:
        for vs, ve in vad_clean:
            lo, hi = max(a, vs), min(b, ve)
            if hi - lo >= 0.05:
                inter.append((lo, hi))
    inter = _merge_spans(inter, gap_s=0.05)
    tot_dur = float(sum(e - s for s, e in inter))
    if tot_dur < float(min_dur_s):
        return [], round(tot_dur, 4), False
    return [[round(s, 4), round(e, 4)] for s, e in inter], round(tot_dur, 4), True


def purify_elementary_c1_table(
    scores_parquet: Path,
    out_parquet: Path,
    min_elt300: float = 0.08,
    max_clip_age: float = 22.0,
    max_spk_median_age: float = 20.0,
    min_pure_dur_s: float = 0.35,
    min_utts_per_spk: int = 4,
) -> Dict[str, Any]:
    """Produce purified V4 Elementary Tier-C1 Parquet (A-P0-3)."""
    df = pq.read_table(scores_parquet).to_pandas()
    c1 = df[df["tier"] == "Tier-C1"].copy().reset_index(drop=True)
    n_in = len(c1)
    n_spks_in = int(c1["student_id"].nunique())

    multi_total = 0
    multi_rescued = 0
    multi_dropped = 0
    echo_dropped = 0
    age_clip_dropped = 0

    purified_vads: List[str] = []
    purified_durs: List[float] = []
    keep_rttm_echo = np.zeros(n_in, dtype=bool)
    keep_clip = np.zeros(n_in, dtype=bool)
    drop_reasons: List[str] = []

    for i, row in c1.iterrows():
        n_spk = int(row.get("rttm_num_speakers", 1) or 1)
        vad_raw = row.get("vad_intervals_json") or "[]"
        vads = json.loads(vad_raw) if isinstance(vad_raw, str) else list(vad_raw)
        e_lt = float(row.get("e_lt300", 0.0) if pd.notna(row.get("e_lt300")) else 0.0)
        p_age = float(row.get("pred_age", 99.0) if pd.notna(row.get("pred_age")) else 99.0)

        if n_spk > 1:
            multi_total += 1
            rttm_raw = row.get("rttm_segments_json") or "[]"
            rttm_segs = json.loads(rttm_raw) if isinstance(rttm_raw, str) else list(rttm_raw)
            tgt = int(row.get("tse_target_speaker_id", -1) if pd.notna(row.get("tse_target_speaker_id")) else -1)
            p_spans, p_dur, ok_rttm = purify_elem_c1_rttm_intervals(vads, rttm_segs, tgt, min_dur_s=min_pure_dur_s)
            if not ok_rttm:
                multi_dropped += 1
                purified_vads.append("[]")
                purified_durs.append(p_dur)
                drop_reasons.append("multi_spk_rttm_insufficient_pure_target")
                continue
            multi_rescued += 1
            purified_vads.append(json.dumps(p_spans, separators=(",", ":")))
            purified_durs.append(p_dur)
        else:
            p_dur = float(row.get("vad_speech_sec", 0.0) or 0.0)
            if p_dur < min_pure_dur_s:
                purified_vads.append("[]")
                purified_durs.append(p_dur)
                drop_reasons.append("short_vad_lt_min")
                continue
            purified_vads.append(vad_raw if isinstance(vad_raw, str) else json.dumps(vads, separators=(",", ":")))
            purified_durs.append(p_dur)

        # Tighten loud-echo filter regardless of rms_db >= -28dB
        if e_lt < min_elt300:
            echo_dropped += 1
            drop_reasons.append(f"loud_echo_elt300_lt_{min_elt300:.2f}")
            continue

        keep_rttm_echo[i] = True
        if p_age > max_clip_age:
            age_clip_dropped += 1
            drop_reasons.append(f"adult_clip_age_gt_{max_clip_age:.1f}")
            continue

        keep_clip[i] = True
        drop_reasons.append("")

    c1["v4_vad_intervals_json"] = purified_vads
    c1["v4_pure_speech_sec"] = purified_durs
    c1["v4_drop_reason"] = drop_reasons

    # Per-speaker median age on clean non-echo pure clips
    clean_for_med = c1[keep_rttm_echo]
    spk_med_age = clean_for_med.groupby("student_id")["pred_age"].median()
    valid_age_spks = set(spk_med_age[spk_med_age <= max_spk_median_age].index.tolist())
    spks_dropped_med_age = int((spk_med_age > max_spk_median_age).sum())

    kept_df = c1[keep_clip & c1["student_id"].isin(valid_age_spks)].copy()
    spk_counts = kept_df.groupby("student_id").size()
    final_spks = set(spk_counts[spk_counts >= min_utts_per_spk].index.tolist())
    spks_dropped_thin = int((spk_counts < min_utts_per_spk).sum())

    final_df = kept_df[kept_df["student_id"].isin(final_spks)].copy()
    final_df["vad_intervals_json"] = final_df["v4_vad_intervals_json"]
    final_df["vad_speech_sec"] = final_df["v4_pure_speech_sec"]
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(final_df, preserve_index=False), out_parquet, compression="zstd")

    return {
        "input_c1_clips": n_in,
        "input_c1_speakers": n_spks_in,
        "multi_spk_input": multi_total,
        "multi_spk_rescued_with_pure_rttm": multi_rescued,
        "multi_spk_dropped": multi_dropped,
        "echo_dropped_elt300_lt": echo_dropped,
        "min_elt300_threshold": min_elt300,
        "age_clip_dropped": age_clip_dropped,
        "max_clip_age": max_clip_age,
        "max_spk_median_age": max_spk_median_age,
        "spks_dropped_median_age": spks_dropped_med_age,
        "spks_dropped_lt_min_utts": spks_dropped_thin,
        "kept_v4_clips": int(len(final_df)),
        "kept_v4_speakers": int(len(final_spks)),
        "kept_clip_ratio": round(len(final_df) / max(n_in, 1), 4),
        "out_parquet": str(out_parquet),
    }


# ---------------------------------------------------------------------------
# 2. Legacy 256-shard scanners (Dup-PCM & 187k ASR Hallucination Loops)
# ---------------------------------------------------------------------------
def _scan_one_legacy_shard(path_str: str) -> Tuple[List[Tuple[str, str, str]], List[str]]:
    tbl = pq.read_table(path_str, columns=["audio_path", "speaker_id", "pcm_sha256", "raw_text"])
    ap = tbl["audio_path"].to_pylist()
    sp = tbl["speaker_id"].to_pylist()
    sh = tbl["pcm_sha256"].to_pylist()
    rt = tbl["raw_text"].to_pylist()
    pcm_rows: List[Tuple[str, str, str]] = []
    halluc_paths: List[str] = []
    for a, s, h, t in zip(ap, sp, sh, rt):
        if h and a and s:
            pcm_rows.append((h, s, a))
        if t and a and is_asr_hallucination_text(t):
            halluc_paths.append(a)
    return pcm_rows, halluc_paths


def scan_legacy_dup_pcm_and_hallucinations(
    legacy_dir: Path,
    workers: int = 16,
) -> Tuple[Set[str], Set[str], Dict[str, Any]]:
    shards = sorted(str(p) for p in legacy_dir.glob("part-*.parquet"))
    t0 = time.time()
    pcm_to_spks: Dict[str, Set[str]] = defaultdict(set)
    pcm_to_paths: Dict[str, List[str]] = defaultdict(list)
    halluc_paths: Set[str] = set()
    total_rows = 0

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for pcm_rows, h_paths in ex.map(_scan_one_legacy_shard, shards):
            total_rows += len(pcm_rows)
            for h, s, a in pcm_rows:
                pcm_to_spks[h].add(s)
                pcm_to_paths[h].append(a)
            halluc_paths.update(h_paths)

    dup_diff_spk_hashes = 0
    dup_diff_spk_extra_rows = 0
    dup_pcm_conflict_paths: Set[str] = set()
    for h, spks in pcm_to_spks.items():
        if len(spks) >= 2:
            dup_diff_spk_hashes += 1
            paths_h = pcm_to_paths[h]
            dup_diff_spk_extra_rows += max(0, len(paths_h) - 1)
            dup_pcm_conflict_paths.update(paths_h)

    stats = {
        "scanned_shards": len(shards),
        "scanned_rows": total_rows,
        "dup_pcm_diff_spk_unique_hashes": dup_diff_spk_hashes,
        "dup_pcm_diff_spk_extra_rows": dup_diff_spk_extra_rows,
        "dup_pcm_conflict_total_paths": len(dup_pcm_conflict_paths),
        "asr_hallucination_loop_paths": len(halluc_paths),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return dup_pcm_conflict_paths, halluc_paths, stats


# ---------------------------------------------------------------------------
# 3. All 11 Public Eval Sets + VOICES Centroid Extractor & Global 153k Dedup
# ---------------------------------------------------------------------------
def collect_all_eval_speakers_and_wavs(max_wavs_per_spk: int = 4) -> Dict[str, Dict[str, List[str]]]:
    """Collect (eval_set_name -> {spk_id -> [wav_paths]}) for VOICES + all 11 public/classroom eval sets."""
    out: Dict[str, Dict[str, List[str]]] = {}

    def _cap(d: Dict[str, List[str]]) -> Dict[str, List[str]]:
        res = {}
        for k, v in d.items():
            existing = [p for p in v if os.path.exists(p)]
            if existing:
                res[k] = existing[:max_wavs_per_spk]
        return res

    # 1. VOICES (326 eval enroll speakers!)
    voices_base = DATA_SV / "voices/extracted/VOiCES_Box_unzip/Speaker_Recognition"
    voices_enroll = voices_base / "sid_eval_lists/eval-enroll.lst"
    if voices_enroll.exists():
        d: Dict[str, List[str]] = defaultdict(list)
        for ln in voices_enroll.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                spk = parts[0]
                wav_p = voices_base / "sid_eval" / Path(parts[1]).name
                d[spk].append(str(wav_p))
        out["VOICES"] = _cap(d)

    # 2. Vox1 (O/E/H/B - 1,251 speakers)
    vox1_wav = DATA_SV / "voxceleb1/wav"
    if vox1_wav.exists():
        d = defaultdict(list)
        for spk_e in sorted(os.scandir(vox1_wav), key=lambda x: x.name):
            if not spk_e.is_dir():
                continue
            wavs = []
            for vid_e in sorted(os.scandir(spk_e.path), key=lambda x: x.name):
                if vid_e.is_dir():
                    for f in sorted(os.scandir(vid_e.path), key=lambda x: x.name):
                        if f.name.endswith(".wav"):
                            wavs.append(f.path)
                            break
                if len(wavs) >= max_wavs_per_spk:
                    break
            if wavs:
                d[spk_e.name] = wavs
        out["Vox1"] = _cap(d)

    # 3. CN-Celeb.E (200 eval speakers)
    cnc_eval = DATA_SV / "cnceleb/CN-Celeb_flac/eval"
    if (cnc_eval / "lists/enroll.lst").exists():
        d = defaultdict(list)
        for ln in (cnc_eval / "lists/enroll.lst").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                spk = parts[0].split("-")[0]
                cand = cnc_eval / parts[1]
                if not cand.exists(): cand = cnc_eval / parts[1].replace('.wav', '.flac')
                d[spk].append(str(cand))
        out["CN-Celeb.E"] = _cap(d)

    # 4. 3DSpeaker test (240 speakers)
    td_root = DATA_SV / "3dspeaker"
    if (td_root / "files/test_utt2spk").exists() and (td_root / "files/test_wav.scp").exists():
        u2p = {}
        for ln in (td_root / "files/test_wav.scp").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) == 2:
                u2p[parts[0]] = str(td_root / parts[1])
        d = defaultdict(list)
        for ln in (td_root / "files/test_utt2spk").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2 and parts[0] in u2p and len(d[parts[1]]) < max_wavs_per_spk:
                d[parts[1]].append(u2p[parts[0]])
        out["3DSpeaker_test"] = _cap(d)

    # 5. KeSpeech test (SpeakerVeri eval + ASR test)
    ks_root = DATA_SV / "KeSpeech/KeSpeech.splits/KeSpeech"
    if ks_root.exists():
        d = defaultdict(list)
        for ev_dir in [ks_root / "Tasks/ASR/test"] + sorted((ks_root / "Tasks/SpeakerVeri").glob("eval_*/*")):
            u2s_p = ev_dir / "utt2spk"
            w_p = ev_dir / "wav.scp"
            if not (u2s_p.exists() and w_p.exists()):
                continue
            u2p = {}
            for ln in w_p.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split(None, 1)
                if len(parts) == 2:
                    p_str = parts[1]
                    u2p[parts[0]] = p_str if os.path.isabs(p_str) else str(ks_root / p_str)
            for ln in u2s_p.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) >= 2 and parts[0] in u2p and len(d[parts[1]]) < max_wavs_per_spk:
                    d[parts[1]].append(u2p[parts[0]])
        out["KeSpeech_test"] = _cap(d)

    # 6. BAAI dev + test (80 child speakers)
    baai_root = DATA_SV / "BAAI-ChildMandarin41.25H"
    d = defaultdict(list)
    for split in ("dev", "test"):
        sdir = baai_root / split
        if sdir.exists():
            for spk_e in sorted(os.scandir(sdir), key=lambda x: x.name):
                if spk_e.is_dir():
                    wavs = sorted(f.path for f in os.scandir(spk_e.path) if f.name.endswith(".wav"))
                    d[spk_e.name].extend(wavs[:max_wavs_per_spk])
    if d:
        out["BAAI_dev_test"] = _cap(d)

    # 7. King eval300
    king_root = DATA_SV / "King-ASR-EN-Kid"
    prep_dir = king_root / "kaldi_files/prepared_data"
    if prep_dir.exists():
        train_spks = set()
        pub_pq = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_public/tier1_public_manifest.parquet")
        if pub_pq.exists():
            pt = pq.read_table(pub_pq, columns=["corpus", "raw_speaker_id"]).to_pandas()
            train_spks = set(pt[pt["corpus"] == "king_asr_en_kid"]["raw_speaker_id"].unique().tolist())
        u2p = {}
        for ln in (prep_dir / "wav.scp").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) == 2:
                u2p[parts[0]] = parts[1]
        d = defaultdict(list)
        for ln in (prep_dir / "utt2spk").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2 and parts[1] not in train_spks and parts[0] in u2p and len(d[parts[1]]) < max_wavs_per_spk:
                d[parts[1]].append(u2p[parts[0]])
        if d:
            out["King_eval300"] = _cap(d)

    # 8. Samromur dev/test
    sam_root = DATA_SE / "samromur_children/corpus"
    if sam_root.exists():
        d = defaultdict(list)
        for split in ("dev", "test"):
            sdir = sam_root / "speech" / split
            if not sdir.exists():
                sdir = sam_root / split
            if sdir.exists():
                for spk_e in sorted(os.scandir(sdir), key=lambda x: x.name):
                    if spk_e.is_dir():
                        wavs = sorted(f.path for f in os.scandir(spk_e.path) if f.name.endswith((".flac", ".wav")))
                        d[spk_e.name].extend(wavs[:max_wavs_per_spk])
        if d:
            out["Samromur_eval"] = _cap(d)

    # 9. SpeechOcean762 test (125 speakers)
    so_root = DATA_SV / "speechocean762"
    if (so_root / "test/utt2spk").exists():
        u2p = {}
        for ln in (so_root / "test/wav.scp").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) == 2:
                u2p[parts[0]] = str(so_root / parts[1])
        d = defaultdict(list)
        for ln in (so_root / "test/utt2spk").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2 and parts[0] in u2p and len(d[parts[1]]) < max_wavs_per_spk:
                d[parts[1]].append(u2p[parts[0]])
        out["SpeechOcean762_test"] = _cap(d)

    # 10. 50kids
    if ONLINE_50KIDS_ROOT.exists():
        d = defaultdict(list)
        for spk_e in sorted(os.scandir(ONLINE_50KIDS_ROOT), key=lambda x: x.name):
            if spk_e.is_dir():
                wavs = sorted(str(p) for p in Path(spk_e.path).rglob("*.wav"))
                if wavs:
                    d[spk_e.name] = wavs[:max_wavs_per_spk]
        if d:
            out["50kids"] = _cap(d)

    # 11. Elem-CrossLesson-v1 (track_a enroll + track_b enroll + track_c parent)
    if ELEM_CROSS_DIR.exists():
        d = defaultdict(list)
        for fn, col in [
            ("track_a_enroll.parquet", "student_id"),
            ("track_b_enroll.parquet", "student_id"),
            ("track_c_parent.parquet", "student_id"),
        ]:
            fp = ELEM_CROSS_DIR / fn
            if fp.exists():
                tdf = pq.read_table(fp).to_pandas()
                pcol = "audio_path" if "audio_path" in tdf.columns else ("wav_path" if "wav_path" in tdf.columns else None)
                if pcol and col in tdf.columns:
                    for _, r in tdf.iterrows():
                        k = f"{fn.split('.')[0]}:{r[col]}"
                        if len(d[k]) < max_wavs_per_spk:
                            d[k].append(str(r[pcol]))
        if d:
            out["Elem_CrossLesson_v1"] = _cap(d)

    return out


def _load_redimnet2_model(ckpt_path: Path, cfg_path: Path, device: torch.device):
    from redimnet2.redimnet2 import ReDimNet2Wrap

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    margs = dict(cfg["model_args"])
    model = ReDimNet2Wrap(**margs)
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = raw.get("model", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw
    model_keys = set(model.state_dict().keys())
    clean_sd = {}
    for k, v in sd.items():
        nk = k[len("module.") :] if k.startswith("module.") else k
        if nk.startswith("projection.") or nk.startswith("classifier."):
            continue
        if nk not in model_keys and nk.startswith("backbone."):
            nk = nk[len("backbone.") :]
        if nk in model_keys:
            clean_sd[nk] = v
    missing, _ = model.load_state_dict(clean_sd, strict=False)
    if missing:
        raise RuntimeError(f"Missing backbone keys loading {ckpt_path}: {missing[:5]}")
    model.eval().to(device)
    return model


def _read_wav_16k_mono(path: str, max_s: float = 6.0) -> Optional[np.ndarray]:
    try:
        w, sr = sf.read(path, dtype="float32", always_2d=False)
        if w.ndim > 1:
            w = w[:, 0]
        if sr != 16000:
            if sr <= 0:
                return None
            g = math.gcd(int(sr), 16000)
            w = signal.resample_poly(w, 16000 // g, int(sr) // g).astype(np.float32, copy=False)
        max_n = int(round(max_s * 16000))
        if len(w) > max_n:
            w = w[:max_n]
        if len(w) < 4000 or not np.isfinite(w).all():
            return None
        return np.ascontiguousarray(w, dtype=np.float32)
    except Exception:
        return None


def extract_eval_centroids_single_gpu(
    eval_sets: Dict[str, Dict[str, List[str]]],
    ckpt_path: Path,
    cfg_path: Path,
    out_npz: Path,
    device: torch.device,
    batch_size: int = 6,
) -> Tuple[np.ndarray, List[str], List[str], Dict[str, int]]:
    """Extract unit-norm speaker centroids across VOICES + all 11 eval sets on 1 GPU."""
    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=True)
        embs = z["centroids"].astype(np.float32)
        sets = z["eval_sets"].tolist()
        spks = z["speaker_ids"].tolist()
        return embs, sets, spks, dict(Counter(sets))

    model = _load_redimnet2_model(ckpt_path, cfg_path, device)
    spk_items: List[Tuple[str, str, List[str]]] = []
    wav_to_idx: Dict[str, int] = {}
    uniq_wavs: List[str] = []
    for ev_name, spk_map in sorted(eval_sets.items()):
        for spk_id, paths in sorted(spk_map.items()):
            spk_items.append((ev_name, spk_id, paths))
            for p in paths:
                if p not in wav_to_idx:
                    wav_to_idx[p] = len(uniq_wavs)
                    uniq_wavs.append(p)

    print(f"[eval-centroids] Extracting {len(uniq_wavs):,} wavs across {len(spk_items):,} speakers ({len(eval_sets)} eval sets) ...", flush=True)
    t0 = time.time()
    wav_embs: Dict[str, np.ndarray] = {}
    buf_w: List[np.ndarray] = []
    buf_p: List[str] = []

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
        for p, vec in zip(buf_p, e):
            wav_embs[p] = vec
        buf_w.clear()
        buf_p.clear()

    for p in uniq_wavs:
        w = _read_wav_16k_mono(p)
        if w is None:
            continue
        buf_w.append(w)
        buf_p.append(p)
        if len(buf_w) >= batch_size:
            _flush()
    _flush()

    centroids: List[np.ndarray] = []
    ev_names: List[str] = []
    spk_ids: List[str] = []
    for ev_name, spk_id, paths in spk_items:
        vecs = [wav_embs[p] for p in paths if p in wav_embs]
        if not vecs:
            continue
        m = np.mean(np.stack(vecs, axis=0), axis=0)
        nrm = float(np.linalg.norm(m))
        if nrm > 1e-6:
            centroids.append((m / nrm).astype(np.float32))
            ev_names.append(ev_name)
            spk_ids.append(f"{ev_name}:{spk_id}")

    emb_mat = np.stack(centroids, axis=0).astype(np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        centroids=emb_mat,
        eval_sets=np.asarray(ev_names, dtype=object),
        speaker_ids=np.asarray(spk_ids, dtype=object),
    )
    print(f"[eval-centroids] Saved {emb_mat.shape} in {time.time()-t0:.1f}s -> {out_npz}", flush=True)
    return emb_mat, ev_names, spk_ids, dict(Counter(ev_names))


def run_global_153k_acoustic_dedup_and_zeroleak(
    v3_index_dir: Path,
    v2_centroid_dir: Path,
    elem_dir: Path,
    eval_centroids_mat: np.ndarray,
    eval_sets_list: List[str],
    eval_spk_ids: List[str],
    out_dir: Path,
    device: torch.device,
    new_dup_thr: float = 0.85,
    new_vs_base_thr: float = 0.80,
    eval_leak_thr: float = 0.80,
) -> Dict[str, Any]:
    """Run global 153k-class acoustic dedup + VOICES / all-11-eval zero-leakage filtering."""
    nc = torch.load(v3_index_dir / "newclass_centroids.pt", map_location="cpu", weights_only=False)
    spk_meta = json.loads((v3_index_dir / "spk2idx.json").read_text(encoding="utf-8"))
    cls2spk = {int(v): k for k, v in spk_meta["spk2class"].items()}
    old_excl_data = json.loads((v3_index_dir / "excluded_dup_classes.json").read_text(encoding="utf-8"))
    old_excl: Set[int] = set(int(x) for x in old_excl_data.get("excluded_class_ids", []))

    mm = pa.memory_map(str(v3_index_dir / "varlen_index.arrow"), "r")
    tbl = pa_ipc.open_file(mm).read_all()
    c_arr = tbl["class_id"].to_numpy(zero_copy_only=False)
    u_c, u_cnt = np.unique(c_arr, return_counts=True)
    cls_row_cnt = {int(k): int(v) for k, v in zip(u_c.tolist(), u_cnt.tolist())}

    new_start = int(nc["new_class_start"])
    C_new = nc["centroids"].float()
    C_new = F.normalize(C_new, dim=-1).to(device)
    n_new = C_new.shape[0]

    active_new_local = [i for i in range(n_new) if (new_start + i) not in old_excl]
    A_new = C_new[torch.tensor(active_new_local, device=device)]

    # 1) New-vs-New acoustic dedup (cos >= 0.85)
    parent: Dict[int, int] = {}

    def _find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    new_dup_pairs = []
    bsz = 1024
    for s in range(0, A_new.shape[0], bsz):
        e = min(A_new.shape[0], s + bsz)
        sim = A_new[s:e] @ A_new.T
        rows, cols = torch.where(sim >= new_dup_thr)
        for r, c in zip(rows.tolist(), cols.tolist()):
            gi, gj = s + r, c
            if gi < gj:
                ci = new_start + active_new_local[gi]
                cj = new_start + active_new_local[gj]
                sc = float(sim[r, c].item())
                new_dup_pairs.append((ci, cj, sc))
                _union(ci, cj)

    comps: Dict[int, List[int]] = defaultdict(list)
    for ci, cj, _ in new_dup_pairs:
        comps[_find(ci)].append(ci)
        comps[_find(cj)].append(cj)

    excl_new_vs_new: Set[int] = set()
    for _, members in comps.items():
        uniq_m = sorted(set(members), key=lambda cid: (-cls_row_cnt.get(cid, 0), cid))
        for cid in uniq_m[1:]:
            excl_new_vs_new.add(cid)

    # 2) New-vs-Base acoustic dedup (cos >= 0.80 -> catches all 15 CNC1 <-> Vox2/VB2 celebrity dups!)
    base_sum = np.load(v2_centroid_dir / "spk_total_sum.npy")
    base_cnt = np.load(v2_centroid_dir / "spk_total_cnt.npy")
    active_base = np.flatnonzero((base_cnt > 0) & (~np.isin(np.arange(len(base_cnt)), list(old_excl))))
    B_base = torch.from_numpy(base_sum[active_base].astype(np.float32)).to(device)
    B_base = F.normalize(B_base, dim=-1)

    excl_new_vs_base: Set[int] = set()
    new_vs_base_hits = []
    for s in range(0, A_new.shape[0], bsz):
        e = min(A_new.shape[0], s + bsz)
        sim = A_new[s:e] @ B_base.T
        mv, mi = sim.max(dim=1)
        for r in torch.where(mv >= new_vs_base_thr)[0].tolist():
            cid_new = new_start + active_new_local[s + r]
            cid_base = int(active_base[int(mi[r].item())])
            sc = float(mv[r].item())
            excl_new_vs_base.add(cid_new)
            new_vs_base_hits.append({
                "new_class_id": cid_new,
                "new_spk": cls2spk.get(cid_new),
                "base_class_id": cid_base,
                "base_spk": cls2spk.get(cid_base),
                "cos": round(sc, 4),
            })

    # 3) Global zero-leakage across ALL 153k classes vs VOICES + ALL 11 eval sets!
    E_eval = torch.from_numpy(eval_centroids_mat.astype(np.float32)).to(device)
    E_eval = F.normalize(E_eval, dim=-1)

    excl_eval_leak: Set[int] = set()
    eval_leak_hits = []
    eval_borderline_75_80 = []

    def _scan_vs_eval(mat: torch.Tensor, class_ids: List[int], group_name: str) -> None:
        for s in range(0, mat.shape[0], bsz):
            e = min(mat.shape[0], s + bsz)
            sim = mat[s:e] @ E_eval.T
            mv, mi = sim.max(dim=1)
            for r in torch.where(mv >= 0.75)[0].tolist():
                cid = int(class_ids[s + r])
                eidx = int(mi[r].item())
                sc = float(mv[r].item())
                rec = {
                    "group": group_name,
                    "class_id": cid,
                    "spk": cls2spk.get(cid),
                    "eval_set": eval_sets_list[eidx],
                    "eval_spk": eval_spk_ids[eidx],
                    "cos": round(sc, 4),
                }
                if sc >= eval_leak_thr:
                    excl_eval_leak.add(cid)
                    eval_leak_hits.append(rec)
                else:
                    eval_borderline_75_80.append(rec)

    _scan_vs_eval(B_base, active_base.tolist(), "base_109k")
    _scan_vs_eval(A_new, [new_start + i for i in active_new_local], "new_44k")

    # 4) Audit the 101 ELEM classes with raw soup50 >= 0.75 against classroom eval_centroids.npz!
    elem_eval_audit: Dict[str, Any] = {}
    excl_elem_eval_leak: Set[int] = set()
    ev_npz_p = elem_dir / "eval_centroids.npz"
    cm_npz_p = elem_dir / "elementary_child_mean.npz"
    if ev_npz_p.exists():
        ev_npz = np.load(ev_npz_p)
        ev_s = torch.from_numpy(ev_npz["soup50"].astype(np.float32)).to(device)
        ev_s = F.normalize(ev_s, dim=-1)
        ev_meta = json.loads((elem_dir / "eval_centroids_meta.json").read_text(encoding="utf-8"))
        ev_spks_cls = ev_meta.get("eval_spks", ev_meta.get("speakers", []))

        elem_local = [i for i in range(n_new) if str(cls2spk.get(new_start + i, "")).startswith("ELEM_")]
        E_elem = C_new[torch.tensor(elem_local, device=device)]
        raw_sim = E_elem @ ev_s.T
        raw_mv, raw_mi = raw_sim.max(dim=1)

        ctr_mv = None
        if cm_npz_p.exists():
            mu = torch.from_numpy(np.load(cm_npz_p)["mu_soup50"].astype(np.float32)).to(device)
            el_c = F.normalize(E_elem - mu, dim=-1)
            ev_c = F.normalize(ev_s - mu, dim=-1)
            ctr_mv, _ = (el_c @ ev_c.T).max(dim=1)

        raw_ge_75 = []
        for idx_i, loc_i in enumerate(elem_local):
            rs = float(raw_mv[idx_i].item())
            cs = float(ctr_mv[idx_i].item()) if ctr_mv is not None else 0.0
            if rs >= 0.75:
                cid = new_start + loc_i
                ev_i = int(raw_mi[idx_i].item())
                rec = {
                    "class_id": cid,
                    "spk": cls2spk.get(cid),
                    "raw_soup50_cos": round(rs, 4),
                    "centered_soup50_cos": round(cs, 4),
                    "matched_eval_idx": ev_i,
                    "matched_eval_spk": ev_spks_cls[ev_i] if ev_i < len(ev_spks_cls) else str(ev_i),
                }
                raw_ge_75.append(rec)
                if rs >= 0.80 or cs >= 0.65:
                    excl_elem_eval_leak.add(cid)

        elem_eval_audit = {
            "total_elem_classes": len(elem_local),
            "raw_soup50_ge_075_count": len(raw_ge_75),
            "raw_soup50_ge_080_count": sum(1 for x in raw_ge_75 if x["raw_soup50_cos"] >= 0.80),
            "centered_soup50_ge_065_count": sum(1 for x in raw_ge_75 if x["centered_soup50_cos"] >= 0.65),
            "excluded_elem_eval_leak_count": len(excl_elem_eval_leak),
            "top_20_raw_hits": sorted(raw_ge_75, key=lambda x: -x["raw_soup50_cos"])[:20],
        }

    all_excl = sorted(old_excl | excl_new_vs_new | excl_new_vs_base | excl_eval_leak | excl_elem_eval_leak)
    eval_leak_by_set = dict(Counter(x["eval_set"] for x in eval_leak_hits))
    voices_hits = [x for x in eval_leak_hits if x["eval_set"] == "VOICES"]
    voices_borderline = [x for x in eval_borderline_75_80 if x["eval_set"] == "VOICES"]

    excl_payload = {
        "schema_version": "v4_excluded_dup_and_eval_leak_classes",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_excluded": len(all_excl),
        "v3_existing_excluded": len(old_excl),
        "v4_added_new_vs_new_dup": len(excl_new_vs_new),
        "v4_added_new_vs_base_dup": len(excl_new_vs_base),
        "v4_added_global_eval_leak_ge_080": len(excl_eval_leak),
        "v4_added_elem_eval_leak": len(excl_elem_eval_leak),
        "eval_leak_by_set": eval_leak_by_set,
        "voices_leaks_ge_080": len(voices_hits),
        "voices_borderline_075_080": len(voices_borderline),
        "excluded_class_ids": all_excl,
        "excluded_vb2_class_ids": all_excl,
    }
    (out_dir / "excluded_dup_classes_v4.json").write_text(
        json.dumps(excl_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (v3_index_dir / "excluded_dup_classes_v4.json").write_text(
        json.dumps(excl_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    audit_report = {
        "new_vs_new_pairs_ge_085": len(new_dup_pairs),
        "new_vs_new_excluded_classes": len(excl_new_vs_new),
        "new_vs_base_hits_ge_080": sorted(new_vs_base_hits, key=lambda x: -x["cos"]),
        "global_eval_leaks_ge_080_count": len(eval_leak_hits),
        "global_eval_leaks_by_set": eval_leak_by_set,
        "global_eval_leaks_top30": sorted(eval_leak_hits, key=lambda x: -x["cos"])[:30],
        "voices_leaks_ge_080": voices_hits,
        "voices_borderline_075_080": sorted(voices_borderline, key=lambda x: -x["cos"])[:20],
        "elem_eval_audit": elem_eval_audit,
        "total_excluded_classes_v4": len(all_excl),
    }
    (out_dir / "global_acoustic_dedup_and_eval_zeroleak_v4.json").write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return audit_report


def map_paths_to_v3_row_indices(
    v3_arrow: Path,
    dup_pcm_paths: Set[str],
    halluc_paths: Set[str],
    out_dir: Path,
) -> Dict[str, int]:
    """Map dup-PCM conflict paths and ASR hallucination paths to exact row indices in varlen_v3_index."""
    mm = pa.memory_map(str(v3_arrow), "r")
    tbl = pa_ipc.open_file(mm).read_all()
    ap_col = tbl["audio_path"]
    dom_col = tbl["domain_id"].to_numpy(zero_copy_only=False)

    dup_rows: List[int] = []
    halluc_rows: List[int] = []
    n_base = int((dom_col <= 2).sum())
    base_paths = ap_col.slice(0, n_base).to_pylist()
    for i, p in enumerate(base_paths):
        if p in dup_pcm_paths:
            dup_rows.append(i)
        if p in halluc_paths:
            halluc_rows.append(i)

    dup_arr = np.asarray(dup_rows, dtype=np.int64)
    hal_arr = np.asarray(halluc_rows, dtype=np.int64)
    np.save(out_dir / "dup_pcm_excluded_rows_v4.npy", dup_arr)
    np.save(out_dir / "asr_hallucination_rows_v4.npy", hal_arr)
    return {
        "base_rows_checked": n_base,
        "dup_pcm_rows_matched_in_v3": int(dup_arr.size),
        "asr_hallucination_rows_matched_in_v3": int(hal_arr.size),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build V4 Clean Metadata Overlay (A-P0-3, A-P1-1, A-P1-3)")
    ap.add_argument("--v3-index-dir", type=Path, default=DEFAULT_V3_INDEX_DIR)
    ap.add_argument("--v2-centroid-dir", type=Path, default=DEFAULT_V2_CENTROID_DIR)
    ap.add_argument("--elem-dir", type=Path, default=DEFAULT_ELEM_DIR)
    ap.add_argument("--legacy-parquet-dir", type=Path, default=DEFAULT_LEGACY_PARQUET_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--eval-ckpt", type=Path, default=DEFAULT_SOUP50_CKPT)
    ap.add_argument("--b6-cfg", type=Path, default=DEFAULT_B6_CFG)
    ap.add_argument("--elem-min-elt300", type=float, default=0.08)
    ap.add_argument("--elem-max-clip-age", type=float, default=22.0)
    ap.add_argument("--elem-max-spk-median-age", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip-legacy-scan", action="store_true")
    ap.add_argument("--skip-eval-dedup", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "schema_version": "varlen_v4_clean_overlay_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    # Step 1: Elem Tier-C1 RTTM + Echo + Age purification (A-P0-3)
    print("[1/4] Purifying Elementary Tier-C1 (RTTM intersection + echo + age) ...", flush=True)
    summary["elem_c1_purification"] = purify_elementary_c1_table(
        scores_parquet=args.elem_dir / "stage2_clip_scores.parquet",
        out_parquet=args.out_dir / "elem_c1_purified_v4.parquet",
        min_elt300=args.elem_min_elt300,
        max_clip_age=args.elem_max_clip_age,
        max_spk_median_age=args.elem_max_spk_median_age,
    )
    print("  -> Elem C1:", json.dumps(summary["elem_c1_purification"], ensure_ascii=False), flush=True)

    # Step 2: 2,236 Dup-PCM diff-speaker conflicts + 187k ASR hallucination rows (A-P1-1, A-P1-3)
    if not args.skip_legacy_scan:
        print("[2/4] Scanning 256 legacy shards for Dup-PCM conflicts & ASR hallucination loops ...", flush=True)
        dup_paths, halluc_paths, legacy_stats = scan_legacy_dup_pcm_and_hallucinations(
            args.legacy_parquet_dir, workers=args.workers
        )
        map_stats = map_paths_to_v3_row_indices(
            args.v3_index_dir / "varlen_index.arrow", dup_paths, halluc_paths, args.out_dir
        )
        summary["legacy_forensics"] = {**legacy_stats, **map_stats}
        print("  -> Legacy forensics:", json.dumps(summary["legacy_forensics"], ensure_ascii=False), flush=True)

    # Step 3 & 4: Extract VOICES + all 11 public eval set centroids + Global 153k acoustic dedup & zero-leak
    if not args.skip_eval_dedup:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[3/4] Collecting & extracting VOICES + all 11 eval set centroids on {device} ...", flush=True)
        eval_sets = collect_all_eval_speakers_and_wavs(max_wavs_per_spk=4)
        ev_mat, ev_names, ev_spks, ev_counts = extract_eval_centroids_single_gpu(
            eval_sets=eval_sets,
            ckpt_path=args.eval_ckpt,
            cfg_path=args.b6_cfg,
            out_npz=args.out_dir / "all_eval_centroids_soup50.npz",
            device=device,
        )
        summary["eval_centroids_extracted"] = {
            "total_eval_speakers": int(ev_mat.shape[0]),
            "per_eval_set_speakers": ev_counts,
        }
        print("  -> Eval centroids:", json.dumps(summary["eval_centroids_extracted"], ensure_ascii=False), flush=True)

        print("[4/4] Running Global 153k-class Acoustic Dedup & Zero-Leakage Audit ...", flush=True)
        dedup_report = run_global_153k_acoustic_dedup_and_zeroleak(
            v3_index_dir=args.v3_index_dir,
            v2_centroid_dir=args.v2_centroid_dir,
            elem_dir=args.elem_dir,
            eval_centroids_mat=ev_mat,
            eval_sets_list=ev_names,
            eval_spk_ids=ev_spks,
            out_dir=args.out_dir,
            device=device,
        )
        summary["global_dedup_and_zeroleak"] = {
            k: v
            for k, v in dedup_report.items()
            if k not in ("new_vs_base_hits_ge_080", "global_eval_leaks_top30", "voices_leaks_ge_080", "voices_borderline_075_080")
        }
        summary["global_dedup_and_zeroleak"]["new_vs_base_hits_count"] = len(dedup_report["new_vs_base_hits_ge_080"])
        summary["global_dedup_and_zeroleak"]["voices_leaks_ge_080_count"] = len(dedup_report["voices_leaks_ge_080"])
        summary["global_dedup_and_zeroleak"]["voices_borderline_075_080_count"] = len(dedup_report["voices_borderline_075_080"])

    summary["elapsed_total_sec"] = round(time.time() - t_all, 2)
    out_sum = args.out_dir / "v4_clean_overlay_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== V4 CLEAN OVERLAY COMPLETE ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
