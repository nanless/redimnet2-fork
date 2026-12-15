#!/usr/bin/env python3
"""Phase 1 Elementary Classroom (20260429 U 20260526) Tier-C1/C2 Cleaning & Listening Demo Pipeline.

Three-stage zero-leakage pipeline:
  1. stage1_metadata (CPU-only):
     - Unifies 20260429 (yw/yy) and 20260526 (sx/yw/yy) manifests.
     - Explicitly verifies & skips all 43,476 yw_tiyan/yw_zhengjia hardlinks;
       deduplicates by real (st_dev, st_ino), realpath, and unique wav_hex.
     - Dynamically enforces mandatory ID quarantine against 20260910 (uid 30138)
       and 20260318 (50 overlapping student_ids) and asserts count == 51.
     - Joins pre-existing RTTM, 20260526 with_vad CSVs, 20260429 tse_targets.jsonl,
       and per-clip .meta.json (records 判断结果 as metadata without hard-filtering).
     - Verifies 0 missing files on disk and writes stage1_manifest.parquet.

  2. stage2_gpu_score (Multi-GPU torchrun DDP, 0 network calls):
     - Extracts soup_50_e1_e4 + MECT-B2 (fs84_cn) centroids for ALL 6 eval sets
       (50kids, 9.13, 9.23, 9.28, 20260910, 20260318) for acoustic cross-dedup.
     - Runs unified offline noncausal Conformer VAD (100% matched to 20260526),
       <0.1 ms DSP echo features (e_lt300, whole_rms_db), audeering wav2vec2
       age-gender, soup_50_e1_e4, and MECT-B2 (fs84_cn) on every candidate clip.
     - Drops any student with lesson/student centroid cos >= 0.65 against any eval speaker.
     - Classifies surviving clips into Tier-C1, Tier-C2, or Drop (with explicit drop_reason).

  3. stage3_build_listening_demo (CPU-only):
     - Builds a self-contained single-file HTML listening audit demo with 350
       stratified random clips (200 Tier-C1 + 100 Tier-C2 + 50 Dropped), inline
       audio players, waveforms with VAD shading, acoustic/model stats, and
       interactive Pass/Fail audit controls + live <1% parent contamination tracker.
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime
import html as html_lib
import io
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import soundfile as sf

# ---------------------------------------------------------------------------
# Canonical paths (all on vePFS /root or /root/group-shared)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
ANTSPEAKER_REPO = Path("/root/code/github_repos/AntSpeaker-fork")
SPEAKER_DIARIZE_REPO = Path("/root/code/gitlab_repos/speaker_diarize_infer")

DEFAULT_COL_20260429 = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_diarization/"
    "xiaoxue_yuwen_yingyu_largescale_online_data_20260429_collections"
)
DEFAULT_COL_20260526 = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_diarization/"
    "xiaoxue_yuwen_yingyu_shuxue_largescale_online_data_20260526_collections"
)
DEFAULT_QUARANTINE_20260910 = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_diarization/"
    "xiaoxue_zhaosheng_class_audios_20260910/audio_uid_map.tsv"
)
DEFAULT_QUARANTINE_20260318 = Path(
    "/root/group-shared/voiceprint/data/test_data/voice_activity_detection/"
    "xiaoxueyuwen_online_annotated_test_data_20260318_collections/"
    "for_爱莲_export_20260310_20260313_2.csv"
)

DEFAULT_OUT_DIR = Path(
    "/root/group-shared/voiceprint/artifacts/redimnet2/elementary_classroom_v3"
)
DEFAULT_MODEL_DIR = DEFAULT_OUT_DIR / "models"

DEFAULT_SOUP50_CKPT = Path(
    "/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e4_candidates/soup_50_e1_e4.pt"
)
DEFAULT_SOUP50_CFG = Path(
    "/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/lm_config.yaml"
)
DEFAULT_MECT_CKPT = DEFAULT_MODEL_DIR / "mect_b2_fs84_cn.pt"
DEFAULT_AGE_GENDER_DIR = DEFAULT_MODEL_DIR / "wav2vec2-large-robust-24-ft-age-gender"
DEFAULT_VAD_ONNX = DEFAULT_MODEL_DIR / "conformer_vad_noncausal_12m.sim.onnx"
DEFAULT_VAD_TOML = DEFAULT_MODEL_DIR / "conformer_vad_noncausal.toml"

# Eval sets for acoustic cross-dedup
DEFAULT_EVAL_50KIDS = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_verification/"
    "online_data_20250530_50kids/downloaded_audio"
)
DEFAULT_EVAL_913 = Path(
    "/root/dsh-workspaces-mac/01_正式产物档案/04_其他语音实验/02_家庭课堂多模型与声纹实验/"
    "按日期或任务分隔的实验_nf_0913_sv/音频"
)
DEFAULT_EVAL_923 = Path(
    "/root/dsh-workspaces-mac/01_正式产物档案/04_其他语音实验/02_家庭课堂多模型与声纹实验/"
    "按日期或任务分隔的实验_nf_0923_parent_speech/9 月业务课堂声纹与家长讲话的对照材料_audio-root"
)
DEFAULT_EVAL_928 = Path(
    "/root/dsh-workspaces-mac/01_正式产物档案/04_其他语音实验/02_家庭课堂多模型与声纹实验/"
    "按日期或任务分隔的实验_nf_0928_sv_20260930/音频"
)
DEFAULT_EVAL_20260910 = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_diarization/"
    "xiaoxue_zhaosheng_class_audios_20260910/wavs"
)
DEFAULT_EVAL_20260318 = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_diarization/"
    "xiaoxueyuwen_online_annotated_test_data_20260318_collections/"
    "xiaoxueyuwen_online_annotated_test_data_20260318"
)

GENDER_LABELS = ["female", "male", "child"]


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Interval & RTTM utilities
# ---------------------------------------------------------------------------
def merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    clean = [(float(s), float(e)) for s, e in intervals if float(e) > float(s)]
    if not clean:
        return []
    clean.sort(key=lambda x: (x[0], x[1]))
    merged: List[Tuple[float, float]] = [clean[0]]
    for s, e in clean[1:]:
        ps, pe = merged[-1]
        if s <= pe + 1e-6:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def total_interval_duration(intervals: Sequence[Tuple[float, float]]) -> float:
    return float(sum(e - s for s, e in merge_intervals(intervals)))


def interval_overlap_with_union(
    start: float, end: float, union_intervals: Sequence[Tuple[float, float]]
) -> float:
    if end <= start or not union_intervals:
        return 0.0
    ov = 0.0
    for s, e in union_intervals:
        if e <= start:
            continue
        if s >= end:
            break
        lo = max(start, s)
        hi = min(end, e)
        if hi > lo:
            ov += hi - lo
    return float(ov)


def parse_rttm_file(rttm_path: str) -> Tuple[List[List[Any]], int, bool, float, float]:
    """Parse RTTM into [[start, end, spk], ...], num_spks, has_overlap, overlap_sec, speech_sec."""
    if not rttm_path or not os.path.isfile(rttm_path):
        return [], 0, False, 0.0, 0.0
    segs: List[List[Any]] = []
    with open(rttm_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or not line.startswith("SPEAKER"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            try:
                start = float(parts[3])
                dur = float(parts[4])
                spk = str(parts[7])
            except ValueError:
                continue
            if dur <= 0:
                continue
            segs.append([round(start, 4), round(start + dur, 4), spk])
    return summarize_rttm_segments(segs)


def summarize_rttm_segments(
    segs: List[List[Any]],
) -> Tuple[List[List[Any]], int, bool, float, float]:
    if not segs:
        return [], 0, False, 0.0, 0.0
    spks = sorted({str(x[2]) for x in segs})
    all_iv = merge_intervals([(float(x[0]), float(x[1])) for x in segs])
    speech_sec = float(sum(e - s for s, e in all_iv))
    if len(spks) <= 1:
        return segs, len(spks), False, 0.0, round(speech_sec, 4)

    # Sweep-line exact overlap duration across distinct speakers
    events: List[Tuple[float, int, str]] = []
    for s, e, spk in segs:
        s_f, e_f = float(s), float(e)
        if e_f > s_f:
            events.append((s_f, 1, str(spk)))
            events.append((e_f, -1, str(spk)))
    events.sort(key=lambda x: (x[0], x[1]))
    active: Counter = Counter()
    overlap_sec = 0.0
    prev_t = None
    for t, delta, spk in events:
        if prev_t is not None and t > prev_t:
            n_active_spks = sum(1 for v in active.values() if v > 0)
            if n_active_spks >= 2:
                overlap_sec += t - prev_t
        active[spk] += delta
        prev_t = t
    has_ov = overlap_sec > 1e-3
    return segs, len(spks), has_ov, round(overlap_sec, 4), round(speech_sec, 4)


def apply_vad_prune_to_rttm(
    rttm_segs: List[List[Any]],
    vad_intervals: Sequence[Tuple[float, float]],
    min_speech_ratio: float = 0.30,
) -> Dict[str, Any]:
    """Apply exact 20260526 VAD speaker-pruning (ratio >= 0.30) to RTTM segments."""
    merged_vad = merge_intervals(vad_intervals)
    vad_speech_sec = float(sum(e - s for s, e in merged_vad))
    if not rttm_segs:
        return {
            "vad_speech_sec": round(vad_speech_sec, 4),
            "vad_num_segments": len(merged_vad),
            "vad_speakers_before": 0,
            "vad_speakers_after": 0,
            "vad_dropped_speakers": 0,
            "vad_has_overlap": False,
            "vad_overlap_sec": 0.0,
            "vad_rttm_speech_sec": 0.0,
        }
    spks_before = {str(x[2]) for x in rttm_segs}
    kept: List[List[Any]] = []
    for s, e, spk in rttm_segs:
        dur = float(e) - float(s)
        if dur <= 1e-6:
            continue
        ov = interval_overlap_with_union(float(s), float(e), merged_vad)
        if (ov / dur) >= min_speech_ratio:
            kept.append([float(s), float(e), str(spk)])
    _, n_after, has_ov, ov_sec, kept_speech = summarize_rttm_segments(kept)
    return {
        "vad_speech_sec": round(vad_speech_sec, 4),
        "vad_num_segments": len(merged_vad),
        "vad_speakers_before": len(spks_before),
        "vad_speakers_after": n_after,
        "vad_dropped_speakers": len(spks_before) - n_after,
        "vad_has_overlap": bool(has_ov),
        "vad_overlap_sec": round(ov_sec, 4),
        "vad_rttm_speech_sec": round(kept_speech, 4),
    }


# ---------------------------------------------------------------------------
# Stage 1: CPU-only Metadata Unification & Mandatory Quarantine
# ---------------------------------------------------------------------------
def _scan_hardlink_dir(root_dir: Path) -> List[Tuple[str, int, int]]:
    out: List[Tuple[str, int, int]] = []
    if not root_dir.is_dir():
        return out
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if fn.endswith(".wav"):
                full = os.path.join(dirpath, fn)
                st = os.stat(full)
                out.append((full, int(st.st_dev), int(st.st_ino)))
    return out


def _extract_url_wav_stem(url_or_name: str) -> str:
    s = str(url_or_name or "").strip()
    if not s:
        return ""
    base = s.split("?")[0].rstrip("/").split("/")[-1]
    if base.lower().endswith(".wav"):
        base = base[:-4]
    return base


def run_stage1_metadata(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    col29 = Path(args.col_20260429)
    col26 = Path(args.col_20260526)

    print(f"[stage1] Start at {utc_now_iso()}", flush=True)
    print(f"[stage1] 20260429: {col29}", flush=True)
    print(f"[stage1] 20260526: {col26}", flush=True)

    # 1. Load raw manifests
    m29_path = col29 / "original_audios" / "manifest_scheme_b.csv"
    m26_path = col26 / "original_audio" / "manifest_scheme_b.csv"
    df29 = pd.read_csv(m29_path, dtype=str).fillna("")
    df26 = pd.read_csv(m26_path, dtype=str).fillna("")
    df29["collection"] = "20260429"
    df29["audio_root"] = str(col29 / "original_audios")
    df26["collection"] = "20260526"
    df26["audio_root"] = str(col26 / "original_audio")

    raw_29_count = len(df29)
    raw_26_count = len(df26)
    print(f"[stage1] Raw manifest rows: 20260429={raw_29_count:,}, 20260526={raw_26_count:,}, sum={raw_29_count + raw_26_count:,}", flush=True)

    # Ensure manifest does not include yw_tiyan / yw_zhengjia rows
    df26_bad_tracks = df26["track"].isin(["yw_tiyan", "yw_zhengjia"]).sum()
    if df26_bad_tracks > 0:
        df26 = df26[~df26["track"].isin(["yw_tiyan", "yw_zhengjia"])].copy()

    # 2. Explicitly verify & skip all 43,476 yw_tiyan/yw_zhengjia hardlinks on disk
    print("[stage1] Verifying 20260526 yw_tiyan / yw_zhengjia hardlinks against yw/ ...", flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        fut_tiyan = ex.submit(_scan_hardlink_dir, col26 / "original_audio" / "yw_tiyan")
        fut_zhengjia = ex.submit(_scan_hardlink_dir, col26 / "original_audio" / "yw_zhengjia")
        fut_yw = ex.submit(_scan_hardlink_dir, col26 / "original_audio" / "yw")
        hl_tiyan = fut_tiyan.result()
        hl_zhengjia = fut_zhengjia.result()
        yw_files = fut_yw.result()

    yw_inodes = {(d, i) for _, d, i in yw_files}
    hl_all = hl_tiyan + hl_zhengjia
    hl_confirmed = sum(1 for _, d, i in hl_all if (d, i) in yw_inodes)
    hl_unmatched = len(hl_all) - hl_confirmed
    print(
        f"[stage1] Hardlinks skipped: yw_tiyan={len(hl_tiyan):,} + yw_zhengjia={len(hl_zhengjia):,} "
        f"= {len(hl_all):,} (confirmed inode match with yw/ ({len(yw_files):,}): {hl_confirmed:,}, unmatched: {hl_unmatched})",
        flush=True,
    )
    if hl_unmatched != 0:
        raise RuntimeError(f"Expected 0 unmatched files in yw_tiyan/yw_zhengjia, found {hl_unmatched}")

    # 3. Combine raw manifests & normalize columns
    df = pd.concat([df29, df26], ignore_index=True)
    df["student_id"] = df["student_id"].astype(str).str.strip()
    df["track"] = df["track"].astype(str).str.strip()
    df["date"] = df["date"].astype(str).str.strip()
    df["lesson"] = df["lesson"].astype(str).str.strip()
    df["session_id"] = df["session_id"].astype(str).str.strip()
    df["question_id"] = df["question_id"].astype(str).str.strip()
    df["wav_hex"] = df["local_path"].map(lambda p: Path(p).stem)
    df["audio_path"] = [
        os.path.join(r, lp) for r, lp in zip(df["audio_root"].tolist(), df["local_path"].tolist())
    ]

    # 4. Mandatory ID Quarantine (dynamic load & cross-verify == 51)
    q910_path = Path(args.quarantine_20260910)
    q318_path = Path(args.quarantine_20260318)
    df_q910 = pd.read_csv(q910_path, sep="\t", dtype=str).fillna("")
    df_q318 = pd.read_csv(q318_path, dtype=str).fillna("")

    q910_uids = set(df_q910["uid"].astype(str).str.strip()) - {""}
    q910_stems = set(df_q910["filename"].map(_extract_url_wav_stem)) - {""}
    q318_uids = set(df_q318["学生ID"].astype(str).str.strip()) - {""}
    q318_stems = set(df_q318["用户回答-音频"].map(_extract_url_wav_stem)) - {""}

    corpus_sids_before = set(df["student_id"]) - {""}
    ov_910 = sorted(corpus_sids_before & q910_uids)
    ov_318 = sorted(corpus_sids_before & q318_uids)
    ov_union = sorted(set(ov_910) | set(ov_318))

    print(
        f"[stage1] Quarantine check: corpus_sids_before={len(corpus_sids_before):,}, "
        f"ov_20260910={len(ov_910)} ({ov_910}), ov_20260318={len(ov_318)}, union={len(ov_union)}",
        flush=True,
    )
    if len(ov_910) != 1 or ov_910[0] != "30138":
        raise AssertionError(f"Expected 20260910 overlap == ['30138'], got {ov_910}")
    if len(ov_318) != 50:
        raise AssertionError(f"Expected 20260318 overlap == 50, got {len(ov_318)}")
    if len(ov_union) != 51:
        raise AssertionError(f"Expected total quarantined student_ids == 51, got {len(ov_union)}")

    quarantine_uid_set = q910_uids | q318_uids
    quarantine_stem_set = q910_stems | q318_stems

    mask_q_uid = df["student_id"].isin(quarantine_uid_set)
    mask_q_stem = (~mask_q_uid) & df["wav_hex"].isin(quarantine_stem_set)
    n_q_uid_clips = int(mask_q_uid.sum())
    n_q_stem_clips = int(mask_q_stem.sum())

    quarantine_audit = {
        "generated_at": utc_now_iso(),
        "source_20260910": str(q910_path),
        "source_20260318": str(q318_path),
        "total_20260910_uids": len(q910_uids),
        "total_20260318_uids": len(q318_uids),
        "overlap_20260910_uids": ov_910,
        "overlap_20260318_uids": ov_318,
        "overlap_union_count": len(ov_union),
        "overlap_union_uids": ov_union,
        "dropped_clips_by_uid": n_q_uid_clips,
        "dropped_clips_by_extra_stem": n_q_stem_clips,
    }
    (out_dir / "stage1_quarantine_audit.json").write_text(
        json.dumps(quarantine_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    df = df[~(mask_q_uid | mask_q_stem)].copy().reset_index(drop=True)
    print(
        f"[stage1] After quarantine: {len(df):,} rows (dropped {n_q_uid_clips:,} by uid + {n_q_stem_clips:,} by extra stem)",
        flush=True,
    )

    # 5. Load pre-existing 20260526 with_vad CSVs
    print("[stage1] Loading 20260526 with_vad CSVs ...", flush=True)
    vad26_map: Dict[str, Dict[str, Any]] = {}
    for subname in ["sx", "yw_tiyan", "yw_zhengjia", "yy"]:
        csv_path = col26 / f"speaker_analysis_{subname}_with_vad_20260526" / "per_audio_analysis.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing with_vad CSV: {csv_path}")
        cdf = pd.read_csv(csv_path, dtype=str).fillna("")
        for row in cdf.to_dict(orient="records"):
            stem = Path(row["rel_path"]).stem
            vad26_map[stem] = {
                "subtrack": subname,
                "pre_status": row.get("status", ""),
                "pre_num_speakers": row.get("num_speakers", ""),
                "pre_multi_speaker": row.get("multi_speaker", ""),
                "pre_has_overlap": row.get("has_overlap", ""),
                "pre_overlap_sec": row.get("overlap_timeline_sec", ""),
                "pre_speech_sec": row.get("total_speech_duration_sec", ""),
                "pre_audio_dur_sec": row.get("audio_duration_sec", ""),
                "pre_vad_applied": row.get("vad_applied", ""),
                "pre_vad_speakers_before": row.get("vad_speakers_before", ""),
                "pre_vad_speakers_after": row.get("vad_speakers_after", ""),
                "pre_vad_dropped_speakers": row.get("vad_dropped_speakers", ""),
                "pre_rttm_path": row.get("rttm", ""),
                "pre_midinfo_dir": row.get("mid_info_dir", ""),
            }
    print(f"[stage1] Loaded {len(vad26_map):,} 20260526 with_vad records", flush=True)

    # 6. Load pre-existing 20260429 summary.json & tse_targets.jsonl
    print("[stage1] Loading 20260429 summary.json & tse_targets.jsonl ...", flush=True)
    sum29_path = col29 / "original_audios_speaker_diarize_infer_processed_20260509" / "summary.json"
    sum29_list = json.loads(sum29_path.read_text(encoding="utf-8"))
    sum29_map: Dict[str, Dict[str, Any]] = {}
    for item in sum29_list:
        ap = item.get("audio", "")
        if not ap:
            continue
        stem = Path(ap).stem
        sum29_map[stem] = {
            "pre_audio_dur_sec": item.get("duration"),
            "pre_num_speakers": item.get("num_speakers_active"),
            "pre_num_segments": item.get("num_segments"),
            "pre_rttm_path": item.get("rttm", ""),
        }
    print(f"[stage1] Loaded {len(sum29_map):,} 20260429 summary.json records", flush=True)

    tse29_path = col29 / "tse_dataset_total_20250512" / "tse_targets.jsonl"
    tse29_list = json.loads(tse29_path.read_text(encoding="utf-8"))
    tse29_map: Dict[str, Dict[str, Any]] = {}
    for item in tse29_list:
        lk = str(item.get("lesson_key", "")).strip()
        if lk:
            tse29_map[lk] = {
                "tse_target_speaker_id": item.get("target_speaker_id"),
                "tse_target_speech_duration_sec": item.get("target_speech_duration_sec"),
                "tse_target_audio_count": item.get("target_audio_count"),
                "tse_quality": str(item.get("quality", "")),
                "tse_student_target_similarity": item.get("student_target_similarity"),
                "tse_prev_target_cosine": item.get("prev_target_cosine"),
                "tse_next_target_cosine": item.get("next_target_cosine"),
            }
    print(f"[stage1] Loaded {len(tse29_map):,} 20260429 tse_targets lesson records", flush=True)

    # 7. Parallel stat + .meta.json + .rttm + soundfile.info fallback + vad_json check
    vad26_root = col26 / "offline_noncausal_vad_results"
    diar29_root = col29 / "original_audios_speaker_diarize_infer_processed_20260509"
    diar26_root = col26 / "original_audio_speaker_diarize_infer_processed_20260526_with_midinfo"

    rows_in = df.to_dict(orient="records")

    def _inspect_row(idx: int, rec: Dict[str, Any]) -> Dict[str, Any]:
        col = rec["collection"]
        lp = rec["local_path"]
        ap = rec["audio_path"]
        stem = rec["wav_hex"]
        track = rec["track"]
        sid = rec["student_id"]
        date = rec["date"]
        lesson = rec["lesson"]

        # Stat audio file
        exists = False
        file_size = -1
        st_dev = -1
        st_ino = -1
        real_path = ""
        try:
            st = os.stat(ap)
            exists = True
            file_size = int(st.st_size)
            st_dev = int(st.st_dev)
            st_ino = int(st.st_ino)
            real_path = os.path.realpath(ap)
        except OSError:
            pass

        # Read sibling .meta.json (stem.meta.json)
        meta_path = ap[:-4] + ".meta.json" if ap.endswith(".wav") else ap + ".meta.json"
        judge_result = ""
        question_type = ""
        module_name = ""
        happened_at = ""
        end_status = ""
        mic_close_type = ""
        asr_text = ""
        has_meta = False
        if os.path.isfile(meta_path):
            try:
                m = json.loads(Path(meta_path).read_text(encoding="utf-8"))
                has_meta = True
                er = m.get("export_row") or {}
                lb = m.get("labels") or {}
                judge_result = str(er.get("判断结果", "") or "").strip()
                question_type = str(er.get("题目类型", "") or "").strip()
                module_name = str(er.get("模块名称", "") or "").strip()
                happened_at = str(er.get("发生时间", "") or lb.get("happened_at", "") or "").strip()
                end_status = str(er.get("结束状态", "") or "").strip()
                mic_close_type = str(er.get("关麦类型", "") or "").strip()
                asr_text = str(er.get("用户回答-文本", "") or "").strip()
            except Exception:
                pass

        # Pre-existing diarization / VAD / TSE metadata
        subtrack = track
        pre_rttm_path = ""
        pre_vad_json_path = ""
        pre_status = ""
        pre_audio_dur = float("nan")
        pre_vad_applied = False
        pre_vad_spk_before = -1
        pre_vad_spk_after = -1
        pre_vad_dropped = -1
        pre_has_ov = False

        tse_target_spk = -1
        tse_quality = ""
        tse_stu_sim = float("nan")
        tse_prev_cos = float("nan")
        tse_next_cos = float("nan")

        if col == "20260526":
            v = vad26_map.get(stem)
            if v is not None:
                subtrack = v["subtrack"]
                pre_status = v["pre_status"]
                pre_rttm_path = v["pre_rttm_path"]
                try:
                    pre_audio_dur = float(v["pre_audio_dur_sec"])
                except (ValueError, TypeError):
                    pass
                pre_vad_applied = str(v["pre_vad_applied"]).lower() == "true"
                try:
                    pre_vad_spk_before = int(float(v["pre_vad_speakers_before"]))
                except (ValueError, TypeError):
                    pass
                try:
                    pre_vad_spk_after = int(float(v["pre_vad_speakers_after"]))
                except (ValueError, TypeError):
                    pass
                try:
                    pre_vad_dropped = int(float(v["pre_vad_dropped_speakers"]))
                except (ValueError, TypeError):
                    pass
                pre_has_ov = str(v["pre_has_overlap"]).lower() == "true"
            # Check precomputed offline noncausal VAD JSON
            cand_vad = str(vad26_root / (lp[:-4] + ".json"))
            if os.path.isfile(cand_vad):
                pre_vad_json_path = cand_vad
            if not pre_rttm_path:
                cand_rttm = str(diar26_root / (lp[:-4] + ".rttm"))
                if os.path.isfile(cand_rttm):
                    pre_rttm_path = cand_rttm
        else:
            s29 = sum29_map.get(stem)
            if s29 is not None:
                pre_rttm_path = str(s29.get("pre_rttm_path") or "")
                try:
                    pre_audio_dur = float(s29["pre_audio_dur_sec"])
                except (ValueError, TypeError):
                    pass
                pre_status = "ok"
            if not pre_rttm_path:
                cand_rttm = str(diar29_root / (lp[:-4] + ".rttm"))
                if os.path.isfile(cand_rttm):
                    pre_rttm_path = cand_rttm
            lkey = f"{track}/{sid}/{date}/{lesson}"
            t29 = tse29_map.get(lkey)
            if t29 is not None:
                if t29["tse_target_speaker_id"] is not None:
                    tse_target_spk = int(t29["tse_target_speaker_id"])
                tse_quality = t29["tse_quality"]
                if t29["tse_student_target_similarity"] is not None:
                    tse_stu_sim = float(t29["tse_student_target_similarity"])
                if t29["tse_prev_target_cosine"] is not None:
                    tse_prev_cos = float(t29["tse_prev_target_cosine"])
                if t29["tse_next_target_cosine"] is not None:
                    tse_next_cos = float(t29["tse_next_target_cosine"])

        # Parse RTTM uniformly for both collections
        has_rttm = bool(pre_rttm_path and os.path.isfile(pre_rttm_path))
        if has_rttm:
            segs, r_nspk, r_ov, r_ov_sec, r_sp_sec = parse_rttm_file(pre_rttm_path)
            rttm_segs_json = json.dumps(segs, separators=(",", ":"))
        else:
            r_nspk, r_ov, r_ov_sec, r_sp_sec = 0, False, 0.0, 0.0
            rttm_segs_json = "[]"

        # Ensure duration is always populated from soundfile.info if missing
        audio_dur = pre_audio_dur
        samplerate = 16000
        if exists and (math.isnan(audio_dur) or audio_dur <= 0):
            try:
                info = sf.info(ap)
                audio_dur = float(info.duration)
                samplerate = int(info.samplerate)
            except Exception:
                audio_dur = float("nan")

        return {
            "_idx": idx,
            "file_exists": exists,
            "file_size_bytes": file_size,
            "st_dev": st_dev,
            "st_ino": st_ino,
            "real_path": real_path,
            "audio_duration_sec": round(audio_dur, 4) if not math.isnan(audio_dur) else float("nan"),
            "samplerate": samplerate,
            "subtrack": subtrack,
            "has_meta_json": has_meta,
            "judge_result": judge_result,
            "question_type": question_type,
            "module_name": module_name,
            "happened_at": happened_at,
            "end_status": end_status,
            "mic_close_type": mic_close_type,
            "asr_text": asr_text,
            "has_rttm": has_rttm,
            "pre_rttm_path": pre_rttm_path if has_rttm else "",
            "pre_vad_json_path": pre_vad_json_path,
            "pre_status": pre_status,
            "pre_vad_applied": pre_vad_applied,
            "pre_vad_speakers_before": pre_vad_spk_before,
            "pre_vad_speakers_after": pre_vad_spk_after,
            "pre_vad_dropped_speakers": pre_vad_dropped,
            "pre_has_overlap": pre_has_ov,
            "rttm_num_speakers": r_nspk,
            "rttm_has_overlap": r_ov,
            "rttm_overlap_sec": r_ov_sec,
            "rttm_total_speech_sec": r_sp_sec,
            "rttm_segments_json": rttm_segs_json,
            "tse_target_speaker_id": tse_target_spk,
            "tse_quality": tse_quality,
            "tse_student_target_similarity": tse_stu_sim,
            "tse_prev_target_cosine": tse_prev_cos,
            "tse_next_target_cosine": tse_next_cos,
        }

    n_total = len(rows_in)
    print(f"[stage1] Inspecting {n_total:,} files (.wav stat, .meta.json, .rttm) with {args.workers} threads ...", flush=True)
    enriched: List[Optional[Dict[str, Any]]] = [None] * n_total
    done = 0
    t_insp = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_inspect_row, i, r): i for i, r in enumerate(rows_in)}
        for fut in as_completed(futs):
            res = fut.result()
            enriched[res["_idx"]] = res
            done += 1
            if done % 25000 == 0 or done == n_total:
                el = time.time() - t_insp
                print(f"[stage1] Inspected {done:,}/{n_total:,} ({done / max(el, 1e-3):.0f} files/s)", flush=True)

    edf = pd.DataFrame(enriched).drop(columns=["_idx"])
    full_df = pd.concat([df, edf], axis=1)

    # Check missing files
    n_missing = int((~full_df["file_exists"]).sum())
    print(f"[stage1] Missing audio files: {n_missing}", flush=True)
    if n_missing > 0:
        raise RuntimeError(f"Found {n_missing} missing audio files on disk!")

    # Deduplicate by (st_dev, st_ino), real_path, and wav_hex
    before_dedup = len(full_df)
    full_df = full_df.drop_duplicates(subset=["st_dev", "st_ino"], keep="first")
    after_inode = len(full_df)
    full_df = full_df.drop_duplicates(subset=["real_path"], keep="first")
    after_realpath = len(full_df)
    full_df = full_df.drop_duplicates(subset=["wav_hex"], keep="first").reset_index(drop=True)
    after_hex = len(full_df)

    # Canonical lesson identifiers
    full_df["lesson_id"] = (
        full_df["collection"]
        + ":"
        + full_df["track"]
        + ":"
        + full_df["student_id"]
        + ":"
        + full_df["date"]
        + ":"
        + full_df["lesson"]
    )
    full_df["student_lesson_key"] = full_df["date"] + ":" + full_df["lesson"]

    # Compute student lesson count across the unified 20260429 U 20260526 corpus
    stu_n_lessons = full_df.groupby("student_id")["student_lesson_key"].nunique()
    full_df["student_n_lessons_stage1"] = full_df["student_id"].map(stu_n_lessons).astype(np.int32)
    full_df["clip_id"] = full_df["collection"] + ":" + full_df["wav_hex"]

    # Drop temporary internal path columns
    drop_cols = ["audio_root", "status", "error", "file_exists"]
    full_df = full_df.drop(columns=[c for c in drop_cols if c in full_df.columns])

    manifest_path = out_dir / "stage1_manifest.parquet"
    full_df.to_parquet(manifest_path, index=False)

    # Build exact summary
    n_students = int(full_df["student_id"].nunique())
    n_multi_stu = int((stu_n_lessons >= 2).sum())
    n_single_stu = int((stu_n_lessons == 1).sum())
    multi_clips = int((full_df["student_n_lessons_stage1"] >= 2).sum())
    single_clips = int((full_df["student_n_lessons_stage1"] == 1).sum())

    per_subject = {}
    for subj, grp in full_df.groupby("track"):
        per_subject[str(subj)] = {
            "clips": int(len(grp)),
            "unique_students": int(grp["student_id"].nunique()),
            "unique_lessons": int(grp["lesson_id"].nunique()),
            "total_hours": round(float(grp["audio_duration_sec"].sum(skipna=True) / 3600.0), 2),
            "judge_result_blank": int((grp["judge_result"] == "").sum()),
            "judge_result_nonblank": int((grp["judge_result"] != "").sum()),
            "has_rttm": int(grp["has_rttm"].sum()),
            "has_pre_vad_json": int((grp["pre_vad_json_path"] != "").sum()),
        }

    per_collection = {}
    for cname, grp in full_df.groupby("collection"):
        per_collection[str(cname)] = {
            "clips": int(len(grp)),
            "unique_students": int(grp["student_id"].nunique()),
            "unique_lessons": int(grp["lesson_id"].nunique()),
            "total_hours": round(float(grp["audio_duration_sec"].sum(skipna=True) / 3600.0), 2),
            "tracks": {str(k): int(v) for k, v in grp["track"].value_counts().items()},
        }

    judge_top = {
        (k if k != "" else "<BLANK>"): int(v)
        for k, v in full_df["judge_result"].value_counts().head(15).items()
    }

    summary = {
        "generated_at": utc_now_iso(),
        "elapsed_sec": round(time.time() - t0, 2),
        "manifest_path": str(manifest_path),
        "raw_manifest_rows": {
            "20260429": raw_29_count,
            "20260526": raw_26_count,
            "total": raw_29_count + raw_26_count,
        },
        "hardlinks_skipped": {
            "yw_tiyan": len(hl_tiyan),
            "yw_zhengjia": len(hl_zhengjia),
            "total_skipped": len(hl_all),
            "confirmed_inode_match_with_yw": hl_confirmed,
            "unmatched": hl_unmatched,
        },
        "quarantine": {
            "overlap_20260910_count": len(ov_910),
            "overlap_20260910_uids": ov_910,
            "overlap_20260318_count": len(ov_318),
            "total_quarantined_student_ids": len(ov_union),
            "dropped_clips_by_uid": n_q_uid_clips,
            "dropped_clips_by_extra_stem": n_q_stem_clips,
        },
        "dedup": {
            "before_dedup": before_dedup,
            "after_inode_dedup": after_inode,
            "after_realpath_dedup": after_realpath,
            "after_wav_hex_dedup": after_hex,
            "duplicates_removed": before_dedup - after_hex,
        },
        "surviving": {
            "total_unique_wavs": int(len(full_df)),
            "missing_files": n_missing,
            "unique_students": n_students,
            "total_hours": round(float(full_df["audio_duration_sec"].sum(skipna=True) / 3600.0), 2),
            "multi_lesson_students": n_multi_stu,
            "single_lesson_students": n_single_stu,
            "multi_lesson_clips": multi_clips,
            "single_lesson_clips": single_clips,
            "has_meta_json": int(full_df["has_meta_json"].sum()),
            "has_rttm": int(full_df["has_rttm"].sum()),
            "has_pre_vad_json": int((full_df["pre_vad_json_path"] != "").sum()),
        },
        "per_collection": per_collection,
        "per_subject": per_subject,
        "judge_result_top15": judge_top,
    }
    summary_path = out_dir / "stage1_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stage1] DONE in {summary['elapsed_sec']}s -> {manifest_path}", flush=True)
    print(json.dumps(summary["surviving"], ensure_ascii=False, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Stage 2: DSP Echo + Unified Offline Noncausal VAD + Age-Gender + Dual SV + Eval Dedup
# ---------------------------------------------------------------------------
def compute_dsp_echo_features(wav: np.ndarray, sr: int = 16000) -> Tuple[float, float, bool]:
    """<0.1 ms DSP echo features: e_lt300, whole_rms_db, is_echo."""
    if wav.size == 0:
        return 0.0, -120.0, True
    w = np.asarray(wav, dtype=np.float32)
    rms = float(np.sqrt(np.mean(w * w) + 1e-12))
    whole_rms_db = float(20.0 * math.log10(max(rms, 1e-12)))
    spec = np.abs(np.fft.rfft(w)) ** 2
    total_energy = float(spec.sum())
    if total_energy <= 1e-20:
        e_lt300 = 0.0
    else:
        n = len(w)
        # Index cutoff for freq < 300 Hz: k * sr / n < 300 => k < 300 * n / sr
        k_cut = int(math.ceil(300.0 * n / float(sr)))
        e_lt300 = float(spec[:k_cut].sum() / total_energy)
    is_echo = (e_lt300 < 0.10) and (whole_rms_db < -28.0)
    return round(e_lt300, 6), round(whole_rms_db, 4), bool(is_echo)


def load_mono_16k(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load mono float32 waveform (channel 0 if multi-channel, matching diarization/VAD)."""
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav[:, 0]
    wav = np.ascontiguousarray(wav, dtype=np.float32)
    if sr != target_sr and wav.size > 0:
        from scipy.signal import resample_poly
        g = math.gcd(int(sr), int(target_sr))
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    return wav


def extract_speech_waveform(
    wav: np.ndarray,
    intervals: Sequence[Tuple[float, float]],
    sr: int = 16000,
    max_sec: Optional[float] = None,
) -> np.ndarray:
    """Concatenate VAD-active waveform segments; cap at max_sec if set."""
    if wav.size == 0:
        return wav
    merged = merge_intervals(intervals)
    if not merged:
        out = wav
    else:
        chunks = []
        n = len(wav)
        for s, e in merged:
            i0 = max(0, min(n, int(round(s * sr))))
            i1 = max(0, min(n, int(round(e * sr))))
            if i1 > i0:
                chunks.append(wav[i0:i1])
        out = np.concatenate(chunks, axis=0) if chunks else wav
    if max_sec is not None:
        max_len = int(round(max_sec * sr))
        if len(out) > max_len:
            out = out[:max_len]
    return np.ascontiguousarray(out, dtype=np.float32)


class UnifiedOfflineVadRunner:
    """Exact 20260526 offline noncausal Conformer VAD (peak=0.7, left_shift=20ms, pad=50ms)."""

    def __init__(
        self,
        onnx_path: Path,
        toml_path: Path,
        device: str = "cuda",
        vad_threshold: float = 0.5,
        pad_sec: float = 0.05,
    ):
        if str(SPEAKER_DIARIZE_REPO) not in sys.path:
            sys.path.append(str(SPEAKER_DIARIZE_REPO))
        import onnxruntime as ort
        from speakerlab_diar.scripts.tse_dataset.tse_lib.vad.wrapper import OrtOfflineVAD

        avail = ort.get_available_providers()
        if device.startswith("cuda") and "CUDAExecutionProvider" in avail:
            dev_id = 0
            if ":" in device:
                try:
                    dev_id = int(device.split(":")[1])
                except ValueError:
                    dev_id = 0
            providers: List[Any] = [
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": dev_id,
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                ),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]

        self.model = OrtOfflineVAD(
            config_path=str(toml_path),
            onnx_path=str(onnx_path),
            engine_path="none",
            providers=providers,
            use_numpy_feat=True,
        )
        self.providers = providers
        self.vad_threshold = float(vad_threshold)
        self.pad_sec = float(pad_sec)
        self.sr = int(self.model.cfg.sampling_rate)
        hop_ms = float(getattr(self.model.cfg, "hop_ms", 10.0))
        self.frame_sec = hop_ms / 1000.0
        self.left_shift_frames = int(round(20.0 / (hop_ms if hop_ms > 0 else 10.0)))
        self.chunk_samples = int(round(60.0 * self.sr))
        self.overlap_samples = int(round(10.0 * self.sr))

    def _run_probs(self, wav_norm: np.ndarray) -> np.ndarray:
        out = self.model.infer(audio=wav_norm, vad_threshold=self.vad_threshold)
        probs = np.asarray(out.get("vad_prob", []), dtype=np.float32).reshape(-1)
        if probs.size == 0:
            return probs
        shift = self.left_shift_frames
        if shift > 0:
            if shift >= probs.size:
                return np.zeros_like(probs)
            shifted = np.zeros_like(probs)
            shifted[: probs.size - shift] = probs[shift:]
            probs = shifted
        return probs

    def get_intervals_from_waveform(self, wav: np.ndarray) -> List[Tuple[float, float]]:
        if wav.size == 0:
            return []
        dur = float(wav.size) / float(self.sr)
        # Exact peak=0.7 normalization matching 20260526
        peak = float(np.max(np.abs(wav)))
        wav_norm = wav * (0.7 / peak) if peak > 1e-8 else wav

        if wav_norm.size <= self.chunk_samples:
            probs = self._run_probs(wav_norm)
        else:
            # 60s chunks with 10s overlap, matching VadChecker._get_active_intervals_chunked
            step = self.chunk_samples - self.overlap_samples
            total_frames = int(math.ceil(dur / self.frame_sec))
            prob_sum = np.zeros(total_frames, dtype=np.float32)
            prob_cnt = np.zeros(total_frames, dtype=np.float32)
            pos = 0
            while pos < wav_norm.size:
                end = min(wav_norm.size, pos + self.chunk_samples)
                chunk = wav_norm[pos:end]
                if chunk.size < 400:
                    break
                c_probs = self._run_probs(chunk)
                f0 = int(round((pos / float(self.sr)) / self.frame_sec))
                f1 = min(total_frames, f0 + c_probs.size)
                if f1 > f0:
                    prob_sum[f0:f1] += c_probs[: f1 - f0]
                    prob_cnt[f0:f1] += 1.0
                if end >= wav_norm.size:
                    break
                pos += step
            probs = np.divide(prob_sum, np.maximum(prob_cnt, 1.0))

        mask = (probs > self.vad_threshold).astype(np.int32)
        if mask.size == 0:
            return []
        intervals: List[Tuple[float, float]] = []
        in_speech = False
        s0 = 0
        for idx, val in enumerate(mask):
            if val == 1 and not in_speech:
                in_speech = True
                s0 = idx
            elif val == 0 and in_speech:
                in_speech = False
                a = max(0.0, s0 * self.frame_sec - self.pad_sec)
                b = min(dur, idx * self.frame_sec + self.pad_sec)
                intervals.append((round(a, 4), round(b, 4)))
        if in_speech:
            a = max(0.0, s0 * self.frame_sec - self.pad_sec)
            b = min(dur, mask.size * self.frame_sec + self.pad_sec)
            intervals.append((round(a, 4), round(b, 4)))
        return intervals

    def get_intervals(
        self,
        wav: np.ndarray,
        pre_vad_json_path: str = "",
        force_live: bool = False,
    ) -> Tuple[List[Tuple[float, float]], str]:
        if (not force_live) and pre_vad_json_path and os.path.isfile(pre_vad_json_path):
            try:
                d = json.loads(Path(pre_vad_json_path).read_text(encoding="utf-8"))
                if (
                    d.get("vad_backend") == "offline_noncausal"
                    and abs(float(d.get("vad_threshold", 0.5)) - self.vad_threshold) < 1e-6
                    and (d.get("audio_normalization") or {}).get("enabled", False)
                ):
                    segs = [
                        (float(x["start_sec"]), float(x["end_sec"]))
                        for x in (d.get("speech_segments") or [])
                        if float(x["end_sec"]) > float(x["start_sec"])
                    ]
                    return segs, "cache_20260526"
            except Exception:
                pass
        return self.get_intervals_from_waveform(wav), "live_ort"


def build_models(
    soup50_ckpt: Path,
    soup50_cfg: Path,
    mect_ckpt: Path,
    age_gender_dir: Path,
    vad_onnx: Path,
    vad_toml: Path,
    device: "torch.device",
    ort_device: str = "cuda",
):
    import torch
    import torch.nn as nn
    import yaml

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # Ensure repo roots are on sys.path (redimnet2-fork first!)
    for p in (str(SPEAKER_DIARIZE_REPO), str(ANTSPEAKER_REPO)):
        if p not in sys.path:
            sys.path.append(p)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    # 1. ReDimNet2 soup_50_e1_e4
    from redimnet2.redimnet2 import ReDimNet2Wrap

    ckpt = torch.load(str(soup50_ckpt), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_config" in ckpt and "state_dict" in ckpt:
        m_soup = ReDimNet2Wrap(**ckpt["model_config"])
        sd = ckpt["state_dict"]
    else:
        cfg = yaml.safe_load(soup50_cfg.read_text(encoding="utf-8"))
        m_soup = ReDimNet2Wrap(**cfg["model_args"])
        raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        sd = {k.replace("backbone.", "", 1): v for k, v in raw.items() if k.startswith("backbone.")}
        if not sd:
            sd = raw
    res = m_soup.load_state_dict(sd, strict=True)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"soup_50 key mismatch: {res}")
    m_soup = m_soup.eval().to(device)

    # 2. AntSpeaker MECT-B2 (fs84_cn)
    import antspeaker.models  # noqa: F401
    from antspeaker.utils.registry import create_model

    mckpt = torch.load(str(mect_ckpt), map_location="cpu", weights_only=False)
    mect_feat_cfg = mckpt["config"]["feature"]
    m_mect = create_model(mckpt["config"]["model"])
    m_mect, _ = m_mect.load_model(str(mect_ckpt))
    m_mect = m_mect.eval().to(device)

    # 3. audeering/wav2vec2-large-robust-24-ft-age-gender (strictly local_files_only=True)
    from transformers import Wav2Vec2Processor
    from transformers.models.wav2vec2.modeling_wav2vec2 import (
        Wav2Vec2Model,
        Wav2Vec2PreTrainedModel,
    )

    class ModelHead(nn.Module):
        def __init__(self, config, num_labels):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, num_labels)

        def forward(self, features, **kwargs):
            x = self.dropout(features)
            x = self.dense(x)
            x = torch.tanh(x)
            x = self.dropout(x)
            return self.out_proj(x)

    class AgeGenderModel(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.config = config
            self.wav2vec2 = Wav2Vec2Model(config)
            self.age = ModelHead(config, 1)
            self.gender = ModelHead(config, 3)
            self.init_weights()

        def forward(self, input_values, attention_mask=None):
            outputs = self.wav2vec2(input_values, attention_mask=attention_mask)
            hidden_states = outputs[0]
            if attention_mask is not None:
                out_lens = self.wav2vec2._get_feat_extract_output_lengths(attention_mask.sum(dim=-1))
                max_t = hidden_states.size(1)
                idx = torch.arange(max_t, device=hidden_states.device).unsqueeze(0)
                valid = (idx < out_lens.unsqueeze(1)).unsqueeze(-1).to(hidden_states.dtype)
                pooled = (hidden_states * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            else:
                pooled = torch.mean(hidden_states, dim=1)
            logits_age = self.age(pooled)
            logits_gender = torch.softmax(self.gender(pooled), dim=1)
            return pooled, logits_age, logits_gender

    ag_proc = Wav2Vec2Processor.from_pretrained(str(age_gender_dir), local_files_only=True)
    m_ag = AgeGenderModel.from_pretrained(str(age_gender_dir), local_files_only=True).eval().to(device)

    # 4. Unified Offline Noncausal Conformer VAD
    vad_runner = UnifiedOfflineVadRunner(
        onnx_path=vad_onnx,
        toml_path=vad_toml,
        device=ort_device,
        vad_threshold=0.5,
        pad_sec=0.05,
    )

    return m_soup, m_mect, mect_feat_cfg, ag_proc, m_ag, vad_runner


def extract_dual_embeddings(
    wav_speech: np.ndarray,
    m_soup,
    m_mect,
    mect_feat_cfg: Dict[str, Any],
    device: "torch.device",
) -> Tuple[np.ndarray, np.ndarray]:
    """Return L2-normalized (192,) float32 embeddings for soup_50 and MECT-B2 (fs84_cn)."""
    import torch
    import torch.nn.functional as F
    import torchaudio.compliance.kaldi as kaldi

    # Ensure minimum length >= 0.25s (4000 samples) for stable STFT/fbank
    if wav_speech.size < 4000:
        wav_speech = np.pad(wav_speech, (0, 4000 - wav_speech.size))

    t = torch.from_numpy(wav_speech).unsqueeze(0).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        emb_s = m_soup(t)
        emb_s = F.normalize(emb_s.float(), dim=-1).squeeze(0).cpu().numpy()

        # MECT-B2 exact official Kaldi fbank (*(1<<15), 80 mel, 25ms/10ms, dither=0, hamming)
        w_cpu = torch.from_numpy(wav_speech).unsqueeze(0).float() * float(1 << 15)
        fb = kaldi.fbank(
            w_cpu,
            num_mel_bins=int(mect_feat_cfg["num_mel_bins"]),
            frame_length=float(mect_feat_cfg["frame_length"]),
            frame_shift=float(mect_feat_cfg["frame_shift"]),
            dither=float(mect_feat_cfg["dither"]),
            energy_floor=0.0,
            window_type="hamming",
            sample_frequency=float(mect_feat_cfg["sampling_rate"]),
        )
        fb = fb.unsqueeze(0).transpose(-1, -2).to(device=device, dtype=torch.float32)
        emb_m = m_mect(fb)
        emb_m = F.normalize(emb_m.float(), dim=-1).squeeze(0).cpu().numpy()
    return emb_s.astype(np.float32), emb_m.astype(np.float32)


def extract_dual_embeddings_batch(
    wavs: List[np.ndarray],
    m_soup,
    m_mect,
    mect_feat_cfg: Dict[str, Any],
    device: "torch.device",
    max_len_ratio: float = 1.08,
    max_batch: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Length-bucketed FP32 batched extraction for soup_50 + MECT-B2 (fs84_cn).

    Sorts by speech length and groups clips with max_len / min_len <= max_len_ratio
    (wrap-padded by <8%), achieving >0.9998 mean cosine parity vs single-clip FP32
    at ~14x higher GPU throughput.
    """
    import torch
    import torch.nn.functional as F
    import torchaudio.compliance.kaldi as kaldi

    n = len(wavs)
    if n == 0:
        return np.zeros((0, 192), dtype=np.float32), np.zeros((0, 192), dtype=np.float32)

    # Ensure every clip is >= 0.25s (4000 samples)
    prepped = [
        (np.pad(w, (0, 4000 - w.size)) if w.size < 4000 else w) for w in wavs
    ]
    order = sorted(range(n), key=lambda i: len(prepped[i]))

    out_s = np.zeros((n, 192), dtype=np.float32)
    out_m = np.zeros((n, 192), dtype=np.float32)

    # Partition into length-tight buckets
    buckets: List[List[int]] = []
    cur: List[int] = []
    cur_min = 0
    for idx in order:
        l_i = len(prepped[idx])
        if not cur:
            cur = [idx]
            cur_min = l_i
        elif len(cur) < max_batch and (l_i <= cur_min * max_len_ratio):
            cur.append(idx)
        else:
            buckets.append(cur)
            cur = [idx]
            cur_min = l_i
    if cur:
        buckets.append(cur)

    num_mel = int(mect_feat_cfg["num_mel_bins"])
    flen = float(mect_feat_cfg["frame_length"])
    fshift = float(mect_feat_cfg["frame_shift"])
    dither = float(mect_feat_cfg["dither"])
    sr_f = float(mect_feat_cfg["sampling_rate"])

    for b_idx in buckets:
        if len(b_idx) == 1:
            i0 = b_idx[0]
            es, em = extract_dual_embeddings(prepped[i0], m_soup, m_mect, mect_feat_cfg, device)
            out_s[i0] = es
            out_m[i0] = em
            continue

        max_w = max(len(prepped[i]) for i in b_idx)
        padded_w = []
        fbs = []
        for i in b_idx:
            w = prepped[i]
            if len(w) < max_w:
                w = np.pad(w, (0, max_w - len(w)), mode="wrap")
            padded_w.append(w)
            w_cpu = torch.from_numpy(w).unsqueeze(0).float() * float(1 << 15)
            fb = kaldi.fbank(
                w_cpu,
                num_mel_bins=num_mel,
                frame_length=flen,
                frame_shift=fshift,
                dither=dither,
                energy_floor=0.0,
                window_type="hamming",
                sample_frequency=sr_f,
            )
            fbs.append(fb.transpose(0, 1))
        bt = torch.from_numpy(np.stack(padded_w, axis=0)).to(device=device, dtype=torch.float32)
        bfb = torch.stack(fbs, dim=0).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            es_b = F.normalize(m_soup(bt).float(), dim=-1).cpu().numpy()
            em_b = F.normalize(m_mect(bfb).float(), dim=-1).cpu().numpy()
        for k, orig_i in enumerate(b_idx):
            out_s[orig_i] = es_b[k]
            out_m[orig_i] = em_b[k]

    return out_s, out_m


def predict_age_gender_batch(
    wavs: List[np.ndarray],
    ag_proc,
    m_ag,
    device: "torch.device",
    use_bf16: bool = True,
) -> List[Tuple[float, float, float, float, str]]:
    """Batched age-gender inference with exact attention-mask mean pooling."""
    import torch

    if not wavs:
        return []
    # Pad manually with exact sample-level attention_mask
    processed = ag_proc(wavs, sampling_rate=16000, return_tensors="pt", padding=True)
    input_values = processed["input_values"].to(device=device, dtype=torch.float32)
    # Build exact sample-level attention mask from original lengths
    max_len = input_values.size(1)
    attn_mask = torch.zeros((len(wavs), max_len), dtype=torch.long, device=device)
    for i, w in enumerate(wavs):
        attn_mask[i, : min(len(w), max_len)] = 1

    use_autocast = use_bf16 and device.type == "cuda"
    with torch.no_grad():
        if use_autocast:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, ages, genders = m_ag(input_values, attention_mask=attn_mask)
        else:
            _, ages, genders = m_ag(input_values, attention_mask=attn_mask)

    ages_np = ages.float().cpu().numpy().reshape(-1) * 100.0
    genders_np = genders.float().cpu().numpy()
    out: List[Tuple[float, float, float, float, str]] = []
    for i in range(len(wavs)):
        gp = genders_np[i]
        best = int(np.argmax(gp))
        out.append((
            round(float(ages_np[i]), 3),
            round(float(gp[0]), 4),
            round(float(gp[1]), 4),
            round(float(gp[2]), 4),
            GENDER_LABELS[best],
        ))
    return out


# ---------------------------------------------------------------------------
# Eval Set Inventory & Acoustic Cross-Dedup Centroids
# ---------------------------------------------------------------------------
def collect_eval_audio_inventory(args: argparse.Namespace) -> List[Dict[str, str]]:
    """Collect all eval WAVs grouped into speaker keys across all 6 eval sets."""
    items: List[Dict[str, str]] = []

    # 1. 50kids (50 folders: 32 phone-number + 18 ID folders)
    p50 = Path(args.eval_50kids)
    if p50.is_dir():
        for folder in sorted(p50.iterdir()):
            if not folder.is_dir():
                continue
            wavs = sorted(folder.glob("*.wav"))
            reg_wavs = [w for w in wavs if "_for_register_" in w.name]
            for w in reg_wavs:
                items.append({
                    "eval_set": "50kids",
                    "eval_spk": f"50kids:{folder.name}:reg",
                    "audio_path": str(w),
                })
            # Also include all-clips centroid per folder so even non-register clips are guarded
            for w in wavs:
                items.append({
                    "eval_set": "50kids",
                    "eval_spk": f"50kids:{folder.name}:all",
                    "audio_path": str(w),
                })

    # 2. 9.13 (8 sessions)
    p913 = Path(args.eval_913)
    if p913.is_dir():
        for w in sorted(p913.rglob("*.wav")):
            sess = w.parent.name
            items.append({"eval_set": "9.13", "eval_spk": f"9.13:{sess}", "audio_path": str(w)})

    # 3. 9.23 (3 sessions)
    p923 = Path(args.eval_923)
    if p923.is_dir():
        for w in sorted(p923.rglob("*.wav")):
            sess = w.parent.name
            items.append({"eval_set": "9.23", "eval_spk": f"9.23:{sess}", "audio_path": str(w)})

    # 4. 9.28 (12 sessions)
    p928 = Path(args.eval_928)
    if p928.is_dir():
        for w in sorted(p928.rglob("*.wav")):
            sess = w.parent.name
            items.append({"eval_set": "9.28", "eval_spk": f"9.28:{sess}", "audio_path": str(w)})

    # 5. 20260910 (168 uids)
    p910 = Path(args.eval_20260910)
    if p910.is_dir():
        for w in sorted(p910.rglob("*.wav")):
            uid = w.parent.name
            items.append({"eval_set": "20260910", "eval_spk": f"20260910:{uid}", "audio_path": str(w)})

    # 6. 20260318 (200 clips mapped to 学生ID via for_爱莲 CSV)
    p318 = Path(args.eval_20260318)
    q318_csv = Path(args.quarantine_20260318)
    stem_to_sid: Dict[str, str] = {}
    if q318_csv.is_file():
        df318 = pd.read_csv(q318_csv, dtype=str).fillna("")
        for row in df318.to_dict(orient="records"):
            st = _extract_url_wav_stem(row.get("用户回答-音频", ""))
            sid = str(row.get("学生ID", "")).strip()
            if st and sid:
                stem_to_sid[st] = sid
    if p318.is_dir():
        for w in sorted(p318.rglob("*.wav")):
            # Filename pattern: <qtype>_<session>_<wav_hex>.wav
            hex_part = w.stem.split("_")[-1]
            sid = stem_to_sid.get(hex_part, f"clip_{hex_part}")
            items.append({"eval_set": "20260318", "eval_spk": f"20260318:{sid}", "audio_path": str(w)})

    return items


def build_or_load_eval_centroids(
    args: argparse.Namespace,
    m_soup,
    m_mect,
    mect_feat_cfg: Dict[str, Any],
    vad_runner: UnifiedOfflineVadRunner,
    device: "torch.device",
    rank: int,
    world_size: int,
) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    """Compute or load cached eval speaker centroids (soup_50 + MECT-B2)."""
    import torch.distributed as dist

    out_dir = Path(args.out_dir)
    cache_npz = out_dir / "eval_centroids.npz"
    cache_meta = out_dir / "eval_centroids_meta.json"

    if cache_npz.is_file() and cache_meta.is_file() and not args.recompute_eval_centroids:
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        data = np.load(cache_npz)
        if rank == 0:
            print(
                f"[stage2] Loaded cached eval centroids: {len(meta['eval_spks'])} speakers "
                f"from {cache_npz}",
                flush=True,
            )
        return (
            meta["eval_sets"],
            meta["eval_spks"],
            data["soup50"].astype(np.float32),
            data["mect"].astype(np.float32),
        )

    items = collect_eval_audio_inventory(args)
    # Deduplicate audio_paths so 50kids reg+all only extracts each wav once
    unique_paths = sorted({it["audio_path"] for it in items})
    my_paths = unique_paths[rank::world_size]
    if rank == 0:
        print(
            f"[stage2] Extracting eval acoustic centroids across 6 eval sets: "
            f"{len(unique_paths):,} unique WAVs ({len(items):,} speaker-clip links) ...",
            flush=True,
        )

    local_embs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    t0 = time.time()
    buf_paths: List[str] = []
    buf_wavs: List[np.ndarray] = []

    def _flush_eval_buf():
        if not buf_wavs:
            return
        es_b, em_b = extract_dual_embeddings_batch(
            buf_wavs, m_soup, m_mect, mect_feat_cfg, device, max_batch=int(args.sv_batch_size)
        )
        for k, ap_k in enumerate(buf_paths):
            local_embs[ap_k] = (es_b[k].astype(np.float16), em_b[k].astype(np.float16))
        buf_paths.clear()
        buf_wavs.clear()

    for i, ap in enumerate(my_paths, 1):
        try:
            wav = load_mono_16k(ap)
            if wav.size < 1600:
                continue
            ivs = vad_runner.get_intervals_from_waveform(wav)
            vad_dur = total_interval_duration(ivs)
            w_use = extract_speech_waveform(wav, ivs if vad_dur >= 0.3 else [], sr=16000, max_sec=20.0)
            buf_paths.append(ap)
            buf_wavs.append(w_use)
            if len(buf_wavs) >= 64:
                _flush_eval_buf()
        except Exception:
            continue
        if rank == 0 and (i % 200 == 0 or i == len(my_paths)):
            _flush_eval_buf()
            print(
                f"[stage2][eval] rank0 {i}/{len(my_paths)} ({i / max(time.time() - t0, 1e-3):.1f} wav/s)",
                flush=True,
            )
    _flush_eval_buf()

    if world_size > 1:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(local_embs, gathered, dst=0)
        if rank == 0:
            merged_embs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for g in gathered:
                if g:
                    merged_embs.update(g)
        else:
            merged_embs = {}
    else:
        merged_embs = local_embs

    if rank == 0:
        spk_to_set: Dict[str, str] = {}
        spk_s: Dict[str, List[np.ndarray]] = defaultdict(list)
        spk_m: Dict[str, List[np.ndarray]] = defaultdict(list)
        for it in items:
            ap = it["audio_path"]
            if ap not in merged_embs:
                continue
            spk = it["eval_spk"]
            spk_to_set[spk] = it["eval_set"]
            es, em = merged_embs[ap]
            spk_s[spk].append(es.astype(np.float32))
            spk_m[spk].append(em.astype(np.float32))

        eval_spks = sorted(spk_s.keys())
        eval_sets = [spk_to_set[s] for s in eval_spks]
        mat_s = np.zeros((len(eval_spks), 192), dtype=np.float32)
        mat_m = np.zeros((len(eval_spks), 192), dtype=np.float32)
        for idx, spk in enumerate(eval_spks):
            cs = np.mean(spk_s[spk], axis=0)
            cs /= max(float(np.linalg.norm(cs)), 1e-8)
            cm = np.mean(spk_m[spk], axis=0)
            cm /= max(float(np.linalg.norm(cm)), 1e-8)
            mat_s[idx] = cs
            mat_m[idx] = cm

        np.savez_compressed(cache_npz, soup50=mat_s, mect=mat_m)
        per_set_counts = Counter(eval_sets)
        meta = {
            "generated_at": utc_now_iso(),
            "unique_eval_wavs_extracted": len(merged_embs),
            "total_eval_centroids": len(eval_spks),
            "per_eval_set_centroids": dict(per_set_counts),
            "eval_sets": eval_sets,
            "eval_spks": eval_spks,
        }
        cache_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[stage2] Saved eval centroids ({len(eval_spks)} centroids across {dict(per_set_counts)}) "
            f"in {time.time() - t0:.1f}s -> {cache_npz}",
            flush=True,
        )

    if world_size > 1:
        dist.barrier()

    meta = json.loads(cache_meta.read_text(encoding="utf-8"))
    data = np.load(cache_npz)
    return (
        meta["eval_sets"],
        meta["eval_spks"],
        data["soup50"].astype(np.float32),
        data["mect"].astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Stage 2C: Aggregation, Acoustic Cross-Dedup & Tier-C1/C2/Drop Classification
# ---------------------------------------------------------------------------
def _compute_dominant_cluster(
    embs_s: np.ndarray,
    embs_m: np.ndarray,
    clip_cos_thresh: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Medoid-seeded dominant cluster using dual-model cosine.

    Returns: (in_cluster_mask, centroid_s, centroid_m, ratio, mean_cos_s, mean_cos_m).
    """
    n = len(embs_s)
    if n == 0:
        z = np.zeros(192, dtype=np.float32)
        return np.zeros(0, dtype=bool), z, z, 0.0, 0.0, 0.0
    if n == 1:
        cs = embs_s[0] / max(float(np.linalg.norm(embs_s[0])), 1e-8)
        cm = embs_m[0] / max(float(np.linalg.norm(embs_m[0])), 1e-8)
        return np.ones(1, dtype=bool), cs, cm, 1.0, 1.0, 1.0

    sim_s = embs_s @ embs_s.T
    sim_m = embs_m @ embs_m.T
    # Dual-model neighbors for medoid selection
    nbrs = ((sim_s >= clip_cos_thresh) & (sim_m >= clip_cos_thresh)).sum(axis=1)
    avg_sim = 0.5 * (sim_s.mean(axis=1) + sim_m.mean(axis=1))
    # Pick clip with max neighbor count, breaking ties by mean dual cosine
    medoid = int(np.lexsort((avg_sim, nbrs))[-1])

    mask = (sim_s[medoid] >= clip_cos_thresh) & (sim_m[medoid] >= clip_cos_thresh)
    if not mask.any():
        mask[medoid] = True
    cs = embs_s[mask].mean(axis=0)
    cs /= max(float(np.linalg.norm(cs)), 1e-8)
    cm = embs_m[mask].mean(axis=0)
    cm /= max(float(np.linalg.norm(cm)), 1e-8)

    # One refinement pass against the refined centroid
    c_s = embs_s @ cs
    c_m = embs_m @ cm
    mask2 = (c_s >= clip_cos_thresh) & (c_m >= clip_cos_thresh)
    if mask2.any():
        mask = mask2
        cs = embs_s[mask].mean(axis=0)
        cs /= max(float(np.linalg.norm(cs)), 1e-8)
        cm = embs_m[mask].mean(axis=0)
        cm /= max(float(np.linalg.norm(cm)), 1e-8)
        c_s = embs_s @ cs
        c_m = embs_m @ cm

    ratio = float(mask.mean())
    mean_s = float(c_s[mask].mean()) if mask.any() else 0.0
    mean_m = float(c_m[mask].mean()) if mask.any() else 0.0
    return mask, cs.astype(np.float32), cm.astype(np.float32), ratio, mean_s, mean_m


def classify_students_and_clips(
    df: pd.DataFrame,
    embs_s: np.ndarray,
    embs_m: np.ndarray,
    eval_sets: List[str],
    eval_spks: List[str],
    eval_s: np.ndarray,
    eval_m: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Apply acoustic cross-dedup and Tier-C1/C2/Drop classification."""
    n = len(df)
    tiers = ["Drop"] * n
    drop_reasons = [""] * n
    clip_cos_s = np.full(n, np.nan, dtype=np.float32)
    clip_cos_m = np.full(n, np.nan, dtype=np.float32)
    stu_max_eval_s = np.full(n, np.nan, dtype=np.float32)
    stu_max_eval_m = np.full(n, np.nan, dtype=np.float32)
    stu_matched_eval = [""] * n
    stu_lesson_mean_age = np.full(n, np.nan, dtype=np.float32)
    stu_min_pair_cos_s = np.full(n, np.nan, dtype=np.float32)
    stu_min_pair_cos_m = np.full(n, np.nan, dtype=np.float32)
    stu_dom_ratio = np.full(n, np.nan, dtype=np.float32)

    student_records: List[Dict[str, Any]] = []

    eval_dedup_thresh = float(args.eval_dedup_cos)
    c1_pair_thresh = float(args.c1_pair_cos)
    c1_age_max = float(args.c1_max_age)
    c2_age_max = float(args.c2_max_age)
    c2_min_clips = int(args.c2_min_clips)
    c2_dom_ratio_min = float(args.c2_min_dom_ratio)
    c2_intra_s_min = float(args.c2_min_intra_cos_soup50)
    c2_intra_m_min = float(args.c2_min_intra_cos_mect)
    clip_cos_thresh = float(args.clip_cos_thresh)

    has_eval = len(eval_spks) > 0 and eval_s.shape[0] > 0

    for sid, sgrp in df.groupby("student_id", sort=False):
        s_indices = sgrp.index.to_numpy()
        # Identify clip-level prerequisite pass/fail per clip
        clip_prereq_fail: Dict[int, str] = {}
        lesson_clean_indices: Dict[str, List[int]] = defaultdict(list)

        for idx in s_indices:
            row = df.iloc[idx]
            if not bool(row["valid_emb"]):
                clip_prereq_fail[idx] = "vad_empty_or_too_short"
            elif bool(row["is_echo"]):
                clip_prereq_fail[idx] = "echo_clip"
            elif not bool(row["has_rttm"]):
                clip_prereq_fail[idx] = "rttm_missing"
            elif not bool(row["is_single_spk_non_ov"]):
                clip_prereq_fail[idx] = "multi_speaker_or_overlap"
            else:
                lesson_clean_indices[str(row["student_lesson_key"])].append(int(idx))

        valid_lessons = sorted(lesson_clean_indices.keys())
        n_valid_lessons = len(valid_lessons)

        # Compute per-lesson dominant centroids & ages
        lesson_centroids_s: List[np.ndarray] = []
        lesson_centroids_m: List[np.ndarray] = []
        lesson_ages: List[float] = []
        lesson_dom_ratios: List[float] = []
        lesson_intra_s: List[float] = []
        lesson_intra_m: List[float] = []
        lesson_clean_counts: List[int] = []

        for lkey in valid_lessons:
            l_idx = np.array(lesson_clean_indices[lkey], dtype=np.int64)
            es_l = embs_s[l_idx]
            em_l = embs_m[l_idx]
            dmask, cs, cm, dratio, ms, mm = _compute_dominant_cluster(
                es_l, em_l, clip_cos_thresh=clip_cos_thresh
            )
            ages_l = df.iloc[l_idx[dmask]]["pred_age"].to_numpy(dtype=np.float32)
            ages_l = ages_l[np.isfinite(ages_l)]
            mean_age_l = float(np.mean(ages_l)) if ages_l.size > 0 else float("nan")
            lesson_centroids_s.append(cs)
            lesson_centroids_m.append(cm)
            lesson_ages.append(mean_age_l)
            lesson_dom_ratios.append(dratio)
            lesson_intra_s.append(ms)
            lesson_intra_m.append(mm)
            lesson_clean_counts.append(len(l_idx))

        # Acoustic cross-dedup against ALL eval sets (check every lesson centroid + overall centroid)
        max_ev_s = -1.0
        max_ev_m = -1.0
        matched_ev = ""
        if has_eval and n_valid_lessons > 0:
            mat_ls = np.stack(lesson_centroids_s, axis=0)
            mat_lm = np.stack(lesson_centroids_m, axis=0)
            ov_s = mat_ls.mean(axis=0)
            ov_s /= max(float(np.linalg.norm(ov_s)), 1e-8)
            ov_m = mat_lm.mean(axis=0)
            ov_m /= max(float(np.linalg.norm(ov_m)), 1e-8)
            check_s = np.vstack([mat_ls, ov_s[None, :]])
            check_m = np.vstack([mat_lm, ov_m[None, :]])

            sims_s = check_s @ eval_s.T
            sims_m = check_m @ eval_m.T
            flat_s = int(np.argmax(sims_s))
            flat_m = int(np.argmax(sims_m))
            max_ev_s = float(sims_s.ravel()[flat_s])
            max_ev_m = float(sims_m.ravel()[flat_m])
            ev_idx_s = flat_s % eval_s.shape[0]
            ev_idx_m = flat_m % eval_m.shape[0]
            matched_ev = eval_spks[ev_idx_s] if max_ev_s >= max_ev_m else eval_spks[ev_idx_m]

        for idx in s_indices:
            stu_max_eval_s[idx] = max_ev_s
            stu_max_eval_m[idx] = max_ev_m
            stu_matched_eval[idx] = matched_ev

        # Decision logic
        student_tier = "Drop"
        student_drop_reason = ""
        min_pair_s = float("nan")
        min_pair_m = float("nan")
        mean_age_overall = (
            float(np.nanmean(lesson_ages)) if lesson_ages and np.any(np.isfinite(lesson_ages)) else float("nan")
        )
        dom_ratio_overall = float(np.mean(lesson_dom_ratios)) if lesson_dom_ratios else float("nan")
        cent_s_final: Optional[np.ndarray] = None
        cent_m_final: Optional[np.ndarray] = None

        if n_valid_lessons == 0:
            student_drop_reason = "no_clean_clips"
        elif has_eval and (max_ev_s >= eval_dedup_thresh or max_ev_m >= eval_dedup_thresh):
            student_drop_reason = "eval_acoustic_dedup"
        elif n_valid_lessons >= 2:
            # Tier-C1 candidate
            mat_ls = np.stack(lesson_centroids_s, axis=0)
            mat_lm = np.stack(lesson_centroids_m, axis=0)
            ps = mat_ls @ mat_ls.T
            pm = mat_lm @ mat_lm.T
            iu = np.triu_indices(n_valid_lessons, k=1)
            min_pair_s = float(ps[iu].min())
            min_pair_m = float(pm[iu].min())
            cent_s_final = mat_ls.mean(axis=0)
            cent_s_final /= max(float(np.linalg.norm(cent_s_final)), 1e-8)
            cent_m_final = mat_lm.mean(axis=0)
            cent_m_final /= max(float(np.linalg.norm(cent_m_final)), 1e-8)

            if min_pair_s < c1_pair_thresh:
                student_drop_reason = "c1_cross_lesson_cos_low"
            elif math.isnan(mean_age_overall) or mean_age_overall > c1_age_max:
                student_drop_reason = "c1_age_gt_19"
            else:
                student_tier = "Tier-C1"
        else:
            # Single valid lesson -> Tier-C2 candidate
            cent_s_final = lesson_centroids_s[0]
            cent_m_final = lesson_centroids_m[0]
            n_clean_l = lesson_clean_counts[0]
            dratio_l = lesson_dom_ratios[0]
            age_l = lesson_ages[0]
            intra_s_l = lesson_intra_s[0]
            intra_m_l = lesson_intra_m[0]

            if n_clean_l < c2_min_clips:
                student_drop_reason = "c2_too_few_clean_clips"
            elif dratio_l < c2_dom_ratio_min:
                student_drop_reason = "c2_dominant_cluster_lt_70pct"
            elif math.isnan(age_l) or age_l > c2_age_max:
                student_drop_reason = "c2_age_gt_15"
            elif intra_s_l < c2_intra_s_min or intra_m_l < c2_intra_m_min:
                student_drop_reason = "c2_intra_consistency_low"
            else:
                student_tier = "Tier-C2"

        # Assign clip-level cosine & final tier / drop_reason
        n_kept_clips = 0
        for idx in s_indices:
            stu_lesson_mean_age[idx] = mean_age_overall
            stu_min_pair_cos_s[idx] = min_pair_s
            stu_min_pair_cos_m[idx] = min_pair_m
            stu_dom_ratio[idx] = dom_ratio_overall

            if cent_s_final is not None and bool(df.iloc[idx]["valid_emb"]):
                cs_val = float(np.dot(embs_s[idx], cent_s_final))
                cm_val = float(np.dot(embs_m[idx], cent_m_final))
                clip_cos_s[idx] = cs_val
                clip_cos_m[idx] = cm_val
            else:
                cs_val = float("nan")
                cm_val = float("nan")

            if student_drop_reason == "eval_acoustic_dedup":
                tiers[idx] = "Drop"
                drop_reasons[idx] = "eval_acoustic_dedup"
                continue

            if idx in clip_prereq_fail:
                tiers[idx] = "Drop"
                drop_reasons[idx] = clip_prereq_fail[idx]
                continue

            if student_tier in ("Tier-C1", "Tier-C2"):
                if (
                    math.isfinite(cs_val)
                    and math.isfinite(cm_val)
                    and cs_val >= clip_cos_thresh
                    and cm_val >= clip_cos_thresh
                ):
                    tiers[idx] = student_tier
                    drop_reasons[idx] = ""
                    n_kept_clips += 1
                else:
                    tiers[idx] = "Drop"
                    drop_reasons[idx] = "dual_model_centroid_outlier"
            else:
                tiers[idx] = "Drop"
                drop_reasons[idx] = student_drop_reason

        # If a student passed student gate but 0 clips survived dual-model clip gate, update student summary
        eff_student_tier = student_tier if n_kept_clips > 0 else "Drop"
        eff_student_reason = (
            "" if n_kept_clips > 0 else (student_drop_reason or "all_clips_centroid_outlier")
        )
        student_records.append({
            "student_id": str(sid),
            "student_tier": eff_student_tier,
            "student_drop_reason": eff_student_reason,
            "total_clips": int(len(s_indices)),
            "clean_clips": int(sum(lesson_clean_counts)),
            "kept_clips": int(n_kept_clips),
            "n_valid_lessons": int(n_valid_lessons),
            "min_pair_cos_soup50": round(min_pair_s, 4) if math.isfinite(min_pair_s) else float("nan"),
            "min_pair_cos_mect": round(min_pair_m, 4) if math.isfinite(min_pair_m) else float("nan"),
            "dominant_cluster_ratio": round(dom_ratio_overall, 4) if math.isfinite(dom_ratio_overall) else float("nan"),
            "lesson_mean_age": round(mean_age_overall, 2) if math.isfinite(mean_age_overall) else float("nan"),
            "max_eval_cos_soup50": round(max_ev_s, 4),
            "max_eval_cos_mect": round(max_ev_m, 4),
            "matched_eval_spk": matched_ev,
        })

    df = df.copy()
    df["tier"] = tiers
    df["drop_reason"] = drop_reasons
    df["cos_soup50_centroid"] = np.round(clip_cos_s, 4)
    df["cos_mect_centroid"] = np.round(clip_cos_m, 4)
    df["student_max_eval_cos_soup50"] = np.round(stu_max_eval_s, 4)
    df["student_max_eval_cos_mect"] = np.round(stu_max_eval_m, 4)
    df["student_matched_eval_spk"] = stu_matched_eval
    df["student_lesson_mean_age"] = np.round(stu_lesson_mean_age, 2)
    df["student_min_pair_cos_soup50"] = np.round(stu_min_pair_cos_s, 4)
    df["student_min_pair_cos_mect"] = np.round(stu_min_pair_cos_m, 4)
    df["student_dominant_cluster_ratio"] = np.round(stu_dom_ratio, 4)

    stu_df = pd.DataFrame(student_records)

    tier_clip_counts = {str(k): int(v) for k, v in df["tier"].value_counts().items()}
    tier_stu_counts = {str(k): int(v) for k, v in stu_df["student_tier"].value_counts().items()}
    clip_drop_counts = {
        str(k): int(v) for k, v in df[df["tier"] == "Drop"]["drop_reason"].value_counts().items()
    }
    stu_drop_counts = {
        str(k): int(v)
        for k, v in stu_df[stu_df["student_tier"] == "Drop"]["student_drop_reason"].value_counts().items()
    }

    summary = {
        "total_clips_scored": int(len(df)),
        "total_students_scored": int(len(stu_df)),
        "tier_clips": tier_clip_counts,
        "tier_students": tier_stu_counts,
        "clip_drop_reasons": clip_drop_counts,
        "student_drop_reasons": stu_drop_counts,
        "eval_acoustic_dedup_students": int((stu_df["student_drop_reason"] == "eval_acoustic_dedup").sum()),
        "eval_acoustic_dedup_clips": int((df["drop_reason"] == "eval_acoustic_dedup").sum()),
    }
    return df, stu_df, summary


def run_stage2_gpu_score(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist

    t0_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Distributed init (works seamlessly for both torchrun 8-GPU and single-process smoke test)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=4))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        ort_device = f"cuda:{local_rank}"
    else:
        if torch.cuda.is_available() and not args.cpu_only:
            device = torch.device("cuda:0")
            ort_device = "cuda:0"
        else:
            device = torch.device("cpu")
            ort_device = "cpu"

    if rank == 0:
        print(
            f"[stage2] Start at {utc_now_iso()} | world_size={world_size} | device={device} | ort={ort_device}",
            flush=True,
        )

    # Load stage1 manifest
    manifest_path = Path(args.manifest) if args.manifest else (out_dir / "stage1_manifest.parquet")
    df = pd.read_parquet(manifest_path)

    # Optional smoke-test limit: pick complete multi-lesson + single-lesson students so Tier-C1/C2 paths are truly exercised!
    if args.limit and args.limit > 0 and args.limit < len(df):
        rng = random.Random(args.seed)
        multi_sids = df[df["student_n_lessons_stage1"] >= 2]["student_id"].unique().tolist()
        single_sids = df[df["student_n_lessons_stage1"] == 1]["student_id"].unique().tolist()
        rng.shuffle(multi_sids)
        rng.shuffle(single_sids)
        picked_idx: List[int] = []
        # Take ~65% from multi-lesson students and ~35% from single-lesson students
        target_multi = int(args.limit * 0.65)
        for sid in multi_sids:
            sub = df.index[df["student_id"] == sid].tolist()
            if len(sub) > 15:
                # Keep clips across >=2 lessons
                grp = df.loc[sub].groupby("student_lesson_key").head(4)
                sub = grp.index.tolist()
            picked_idx.extend(sub)
            if len(picked_idx) >= target_multi:
                break
        for sid in single_sids:
            sub = df.index[df["student_id"] == sid].tolist()
            if len(sub) >= 4:
                picked_idx.extend(sub[:8])
            if len(picked_idx) >= args.limit:
                break
        picked_idx = sorted(set(picked_idx))[: args.limit]
        df = df.iloc[picked_idx].copy().reset_index(drop=True)
        if rank == 0:
            print(
                f"[stage2] Smoke limit active: {len(df)} clips across {df['student_id'].nunique()} students "
                f"(20260429={(df['collection']=='20260429').sum()}, 20260526={(df['collection']=='20260526').sum()})",
                flush=True,
            )

    # Load all 4 local models (0 network calls)
    t_load = time.time()
    m_soup, m_mect, mect_feat_cfg, ag_proc, m_ag, vad_runner = build_models(
        soup50_ckpt=Path(args.soup50_ckpt),
        soup50_cfg=Path(args.soup50_cfg),
        mect_ckpt=Path(args.mect_ckpt),
        age_gender_dir=Path(args.age_gender_dir),
        vad_onnx=Path(args.vad_onnx),
        vad_toml=Path(args.vad_toml),
        device=device,
        ort_device=ort_device,
    )
    if rank == 0:
        print(f"[stage2] All 4 models loaded locally in {time.time() - t_load:.2f}s (0 network calls)", flush=True)

    # Step 2A: Eval acoustic cross-dedup centroids
    if args.skip_eval_dedup:
        eval_sets, eval_spks = [], []
        eval_s = np.zeros((0, 192), dtype=np.float32)
        eval_m = np.zeros((0, 192), dtype=np.float32)
    else:
        eval_sets, eval_spks, eval_s, eval_m = build_or_load_eval_centroids(
            args, m_soup, m_mect, mect_feat_cfg, vad_runner, device, rank, world_size
        )

    # Step 2B: Shard candidate clips across ranks (duration-sorted for tight length-bucketed batching)
    all_order = (
        df["audio_duration_sec"].fillna(0.0).argsort(kind="mergesort").tolist()
    )
    my_indices = all_order[rank::world_size]
    shard_pq = shard_dir / f"rank_{rank:02d}_clips.parquet"
    shard_npz = shard_dir / f"rank_{rank:02d}_embs.npz"

    # Resume support: skip already-completed rank shard unless --overwrite-shards
    if shard_pq.is_file() and shard_npz.is_file() and not args.overwrite_shards and not args.limit:
        existing_df = pd.read_parquet(shard_pq)
        if len(existing_df) == len(my_indices):
            print(f"[stage2][rank {rank}] Reusing completed shard ({len(existing_df):,} clips)", flush=True)
            my_indices = []

    t_score = time.time()
    if my_indices:
        n_my = len(my_indices)
        rows_out: List[Dict[str, Any]] = []
        embs_s_local = np.zeros((n_my, 192), dtype=np.float16)
        embs_m_local = np.zeros((n_my, 192), dtype=np.float16)

        # Timing accumulators
        t_io_dsp = 0.0
        t_vad = 0.0
        t_sv = 0.0
        t_ag = 0.0
        n_live_vad = 0
        n_cache_vad = 0

        # Length-bucketed staging pool for both dual SV (FP32) and Age-Gender (BF16)
        ag_batch_size = int(args.ag_batch_size)
        sv_batch_size = int(args.sv_batch_size)
        pool_size = max(64, sv_batch_size * 4)
        pool_local_idx: List[int] = []
        pool_sv_wavs: List[np.ndarray] = []
        pool_ag_wavs: List[np.ndarray] = []

        def _flush_gpu_pool():
            nonlocal t_sv, t_ag
            if not pool_local_idx:
                return
            # 1. Dual SV (soup_50 + MECT-B2) length-bucketed FP32
            ts = time.time()
            try:
                es_b, em_b = extract_dual_embeddings_batch(
                    pool_sv_wavs,
                    m_soup,
                    m_mect,
                    mect_feat_cfg,
                    device,
                    max_len_ratio=1.08,
                    max_batch=sv_batch_size,
                )
                for k, li in enumerate(pool_local_idx):
                    embs_s_local[li] = es_b[k].astype(np.float16)
                    embs_m_local[li] = em_b[k].astype(np.float16)
                    rows_out[li]["valid_emb"] = True
            except Exception as exc:
                # Fallback single-clip on unexpected batch error
                for k, li in enumerate(pool_local_idx):
                    try:
                        es, em = extract_dual_embeddings(
                            pool_sv_wavs[k], m_soup, m_mect, mect_feat_cfg, device
                        )
                        embs_s_local[li] = es.astype(np.float16)
                        embs_m_local[li] = em.astype(np.float16)
                        rows_out[li]["valid_emb"] = True
                    except Exception as exc2:
                        rows_out[li]["score_error"] = f"sv_err:{str(exc2)[:100]}"
            t_sv += time.time() - ts

            # 2. Age-Gender length-sorted batched BF16
            ts = time.time()
            ag_order = sorted(range(len(pool_ag_wavs)), key=lambda i: len(pool_ag_wavs[i]))
            for start_k in range(0, len(ag_order), ag_batch_size):
                chunk_k = ag_order[start_k : start_k + ag_batch_size]
                chunk_wavs = [pool_ag_wavs[k] for k in chunk_k]
                preds = predict_age_gender_batch(
                    chunk_wavs, ag_proc, m_ag, device, use_bf16=(not args.no_bf16)
                )
                for k_orig, (age, pf, pm, pc, gl) in zip(chunk_k, preds):
                    li = pool_local_idx[k_orig]
                    rows_out[li]["pred_age"] = age
                    rows_out[li]["p_female"] = pf
                    rows_out[li]["p_male"] = pm
                    rows_out[li]["p_child"] = pc
                    rows_out[li]["pred_gender"] = gl
            t_ag += time.time() - ts

            pool_local_idx.clear()
            pool_sv_wavs.clear()
            pool_ag_wavs.clear()

        for local_i, global_i in enumerate(my_indices):
            rec = df.iloc[global_i]
            ap = str(rec["audio_path"])
            pre_vad_json = str(rec.get("pre_vad_json_path", "") or "")
            rttm_segs = json.loads(str(rec.get("rttm_segments_json", "[]") or "[]"))
            has_rttm = bool(rec.get("has_rttm", False))

            # 1. Load audio + DSP echo (<0.1ms)
            ts = time.time()
            try:
                wav = load_mono_16k(ap)
                e_lt300, rms_db, is_echo = compute_dsp_echo_features(wav, sr=16000)
                load_err = ""
            except Exception as exc:
                wav = np.zeros(0, dtype=np.float32)
                e_lt300, rms_db, is_echo = 0.0, -120.0, True
                load_err = str(exc)[:120]
            t_io_dsp += time.time() - ts

            # 2. Unified Offline Noncausal VAD
            ts = time.time()
            if wav.size > 0:
                vad_ivs, vad_src = vad_runner.get_intervals(
                    wav, pre_vad_json_path=pre_vad_json, force_live=bool(args.force_live_vad)
                )
            else:
                vad_ivs, vad_src = [], "empty_wav"
            if vad_src == "live_ort":
                n_live_vad += 1
            elif vad_src == "cache_20260526":
                n_cache_vad += 1
            vad_stats = apply_vad_prune_to_rttm(rttm_segs, vad_ivs, min_speech_ratio=0.30)
            t_vad += time.time() - ts

            vad_speech_sec = vad_stats["vad_speech_sec"]
            is_single_non_ov = (
                has_rttm
                and vad_stats["vad_speakers_after"] == 1
                and (not vad_stats["vad_has_overlap"])
                and vad_speech_sec >= 0.5
            )

            rows_out.append({
                "global_idx": int(global_i),
                "clip_id": str(rec["clip_id"]),
                "e_lt300": e_lt300,
                "whole_rms_db": rms_db,
                "is_echo": bool(is_echo),
                "vad_source": vad_src,
                "vad_speech_sec": vad_stats["vad_speech_sec"],
                "vad_num_segments": vad_stats["vad_num_segments"],
                "vad_intervals_json": json.dumps(merge_intervals(vad_ivs), separators=(",", ":")),
                "vad_speakers_before": vad_stats["vad_speakers_before"],
                "vad_speakers_after": vad_stats["vad_speakers_after"],
                "vad_dropped_speakers": vad_stats["vad_dropped_speakers"],
                "vad_has_overlap": vad_stats["vad_has_overlap"],
                "vad_overlap_sec": vad_stats["vad_overlap_sec"],
                "is_single_spk_non_ov": bool(is_single_non_ov),
                "valid_emb": False,
                "pred_age": float("nan"),
                "p_female": float("nan"),
                "p_male": float("nan"),
                "p_child": float("nan"),
                "pred_gender": "",
                "score_error": load_err,
            })

            # 3. Queue for length-bucketed GPU SV + Age-Gender if speech >= 0.3s
            if wav.size > 0 and vad_speech_sec >= 0.3:
                w_sv = extract_speech_waveform(wav, vad_ivs, sr=16000, max_sec=20.0)
                w_ag = w_sv[: 16000 * 15] if len(w_sv) > 16000 * 15 else w_sv
                pool_local_idx.append(local_i)
                pool_sv_wavs.append(w_sv)
                pool_ag_wavs.append(w_ag)

            if len(pool_local_idx) >= pool_size:
                _flush_gpu_pool()

            if (local_i + 1) % args.log_every == 0 or (local_i + 1) == n_my:
                _flush_gpu_pool()
                el = time.time() - t_score
                cps = (local_i + 1) / max(el, 1e-3)
                eta_min = (n_my - local_i - 1) / max(cps, 1e-3) / 60.0
                print(
                    f"[stage2][rank {rank}] {local_i + 1:,}/{n_my:,} ({cps:.1f} clips/s, ETA {eta_min:.1f}m) | "
                    f"io+dsp={t_io_dsp:.1f}s vad={t_vad:.1f}s(live={n_live_vad},cache={n_cache_vad}) "
                    f"sv={t_sv:.1f}s ag={t_ag:.1f}s",
                    flush=True,
                )

        _flush_gpu_pool()
        pd.DataFrame(rows_out).to_parquet(shard_pq, index=False)
        np.savez_compressed(shard_npz, soup50=embs_s_local, mect=embs_m_local)

    if world_size > 1:
        dist.barrier()

    # Step 2C: Rank-0 Merge, Acoustic Cross-Dedup & Tier Classification
    if rank == 0:
        t_merge = time.time()
        print("[stage2] Rank 0 merging shards & running acoustic dedup + Tier-C1/C2 classification ...", flush=True)
        score_parts = []
        full_embs_s = np.zeros((len(df), 192), dtype=np.float32)
        full_embs_m = np.zeros((len(df), 192), dtype=np.float32)

        for r in range(world_size):
            spq = shard_dir / f"rank_{r:02d}_clips.parquet"
            snpz = shard_dir / f"rank_{r:02d}_embs.npz"
            sdf = pd.read_parquet(spq)
            sdata = np.load(snpz)
            gidx = sdf["global_idx"].to_numpy(dtype=np.int64)
            full_embs_s[gidx] = sdata["soup50"].astype(np.float32)
            full_embs_m[gidx] = sdata["mect"].astype(np.float32)
            score_parts.append(sdf)

        scores_df = pd.concat(score_parts, ignore_index=True).sort_values("global_idx").reset_index(drop=True)
        assert len(scores_df) == len(df), f"Merged len mismatch: {len(scores_df)} vs {len(df)}"
        scores_df = scores_df.drop(columns=["global_idx", "clip_id"])
        # Drop duplicate pre-existing columns before concat
        overlap_cols = [c for c in scores_df.columns if c in df.columns]
        if overlap_cols:
            df = df.drop(columns=overlap_cols)
        merged_df = pd.concat([df.reset_index(drop=True), scores_df], axis=1)

        final_df, stu_df, cls_summary = classify_students_and_clips(
            merged_df, full_embs_s, full_embs_m, eval_sets, eval_spks, eval_s, eval_m, args
        )

        suffix = f"_smoke{len(final_df)}" if (args.limit and args.limit > 0) else ""
        clips_out = out_dir / f"stage2_clip_scores{suffix}.parquet"
        stu_out = out_dir / f"stage2_student_summary{suffix}.parquet"
        embs_out = out_dir / f"stage2_embeddings{suffix}.npz"
        sum_out = out_dir / f"stage2_summary{suffix}.json"

        final_df.to_parquet(clips_out, index=False)
        stu_df.to_parquet(stu_out, index=False)
        np.savez_compressed(
            embs_out,
            soup50=full_embs_s.astype(np.float16),
            mect=full_embs_m.astype(np.float16),
        )

        total_elapsed = time.time() - t0_all
        score_elapsed = time.time() - t_score
        summary_full = {
            "generated_at": utc_now_iso(),
            "world_size": world_size,
            "device": str(device),
            "total_elapsed_sec": round(total_elapsed, 2),
            "scoring_elapsed_sec": round(score_elapsed, 2),
            "aggregate_clips_per_sec": round(len(final_df) / max(score_elapsed, 1e-3), 2),
            "merge_classify_sec": round(time.time() - t_merge, 2),
            "models": {
                "soup50_ckpt": str(args.soup50_ckpt),
                "mect_ckpt": str(args.mect_ckpt),
                "age_gender_dir": str(args.age_gender_dir),
                "vad_onnx": str(args.vad_onnx),
                "vad_toml": str(args.vad_toml),
            },
            "thresholds": {
                "eval_dedup_cos": args.eval_dedup_cos,
                "c1_pair_cos": args.c1_pair_cos,
                "c1_max_age": args.c1_max_age,
                "c2_max_age": args.c2_max_age,
                "c2_min_clips": args.c2_min_clips,
                "c2_min_dom_ratio": args.c2_min_dom_ratio,
                "c2_min_intra_cos_soup50": args.c2_min_intra_cos_soup50,
                "c2_min_intra_cos_mect": args.c2_min_intra_cos_mect,
                "clip_cos_thresh": args.clip_cos_thresh,
            },
            "outputs": {
                "clip_scores": str(clips_out),
                "student_summary": str(stu_out),
                "embeddings": str(embs_out),
            },
            "classification": cls_summary,
        }
        sum_out.write_text(json.dumps(summary_full, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[stage2] DONE in {total_elapsed:.1f}s -> {clips_out}", flush=True)
        print(json.dumps(cls_summary, ensure_ascii=False, indent=2), flush=True)

    if world_size > 1:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Stage 3: Self-Contained 350-Clip Listening Audit Demo (CPU-only)
# ---------------------------------------------------------------------------
def _stratified_sample_df(
    sub_df: pd.DataFrame,
    n_target: int,
    strata_cols: Sequence[str],
    max_per_student: int,
    rng: random.Random,
) -> pd.DataFrame:
    if len(sub_df) == 0 or n_target <= 0:
        return sub_df.iloc[0:0]
    if len(sub_df) <= n_target:
        return sub_df.copy()

    # Cap per student first for speaker diversity
    rows_by_stratum: Dict[Tuple, List[int]] = defaultdict(list)
    stu_counts: Counter = Counter()
    indices = sub_df.index.tolist()
    rng.shuffle(indices)
    overflow: List[int] = []
    for idx in indices:
        sid = str(sub_df.loc[idx, "student_id"])
        key = tuple(str(sub_df.loc[idx, c]) for c in strata_cols)
        if stu_counts[sid] < max_per_student:
            stu_counts[sid] += 1
            rows_by_stratum[key].append(idx)
        else:
            overflow.append(idx)

    # Round-robin proportional draw across strata
    selected: List[int] = []
    keys = sorted(rows_by_stratum.keys())
    while len(selected) < n_target:
        progressed = False
        for k in keys:
            if rows_by_stratum[k]:
                selected.append(rows_by_stratum[k].pop())
                progressed = True
                if len(selected) >= n_target:
                    break
        if not progressed:
            break
    if len(selected) < n_target and overflow:
        selected.extend(overflow[: n_target - len(selected)])
    return sub_df.loc[selected].copy()


def _encode_wav_base64_and_peaks(
    audio_path: str, max_sec: float = 12.0, n_peaks: int = 160
) -> Tuple[str, List[float], float]:
    """Read WAV, cap to max_sec for compact inline HTML, return (b64_wav, peaks, clip_dur_shown)."""
    wav = load_mono_16k(audio_path, target_sr=16000)
    max_samples = int(round(max_sec * 16000))
    if wav.size > max_samples:
        wav = wav[:max_samples]
    dur_shown = float(wav.size) / 16000.0
    # Compute normalized waveform peak envelope for crisp canvas rendering
    if wav.size == 0:
        peaks = [0.0] * n_peaks
    else:
        chunks = np.array_split(np.abs(wav), n_peaks)
        peaks = [round(float(c.max()) if c.size > 0 else 0.0, 4) for c in chunks]
        mx = max(peaks) if peaks else 1.0
        if mx > 1e-6:
            peaks = [round(p / mx, 4) for p in peaks]
    # Write PCM16 mono 16kHz WAV to memory buffer
    buf = io.BytesIO()
    sf.write(buf, wav, 16000, subtype="PCM_16", format="WAV")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, peaks, round(dur_shown, 3)


def run_stage3_build_listening_demo(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    scores_path = Path(args.scores_parquet) if args.scores_parquet else (out_dir / "stage2_clip_scores.parquet")
    df = pd.read_parquet(scores_path)
    rng = random.Random(args.seed)

    c1_df = _stratified_sample_df(
        df[df["tier"] == "Tier-C1"],
        n_target=args.n_c1,
        strata_cols=["collection", "track"],
        max_per_student=2,
        rng=rng,
    )
    c2_df = _stratified_sample_df(
        df[df["tier"] == "Tier-C2"],
        n_target=args.n_c2,
        strata_cols=["collection", "track"],
        max_per_student=1,
        rng=rng,
    )
    drop_df = _stratified_sample_df(
        df[df["tier"] == "Drop"],
        n_target=args.n_drop,
        strata_cols=["drop_reason"],
        max_per_student=1,
        rng=rng,
    )

    sample_df = pd.concat([c1_df, c2_df, drop_df], ignore_index=True)
    # Shuffle presentation order slightly within tiers or keep grouped with filter tabs
    print(
        f"[stage3] Sampled {len(sample_df)} clips: "
        f"Tier-C1={len(c1_df)}, Tier-C2={len(c2_df)}, Drop={len(drop_df)}",
        flush=True,
    )

    # Encode inline WAVs and waveform peaks in parallel
    def _prep_card(idx: int, row: Dict[str, Any]) -> Dict[str, Any]:
        b64, peaks, dur_shown = _encode_wav_base64_and_peaks(
            str(row["audio_path"]), max_sec=args.max_audio_sec
        )
        vad_ivs = json.loads(str(row.get("vad_intervals_json", "[]") or "[]"))
        return {
            "id": idx + 1,
            "clip_id": str(row["clip_id"]),
            "tier": str(row["tier"]),
            "drop_reason": str(row.get("drop_reason", "") or ""),
            "collection": str(row["collection"]),
            "track": str(row["track"]),
            "student_id": str(row["student_id"]),
            "date": str(row["date"]),
            "lesson": str(row["lesson"]),
            "judge_result": str(row.get("judge_result", "") or ""),
            "asr_text": str(row.get("asr_text", "") or "")[:120],
            "audio_path": str(row["audio_path"]),
            "duration_sec": round(float(row.get("audio_duration_sec", 0) or 0), 2),
            "shown_sec": dur_shown,
            "vad_speech_sec": round(float(row.get("vad_speech_sec", 0) or 0), 2),
            "vad_speakers_after": int(row.get("vad_speakers_after", 0) or 0),
            "vad_has_overlap": bool(row.get("vad_has_overlap", False)),
            "vad_intervals": vad_ivs,
            "pred_age": None if pd.isna(row.get("pred_age")) else round(float(row["pred_age"]), 1),
            "pred_gender": str(row.get("pred_gender", "") or ""),
            "p_child": None if pd.isna(row.get("p_child")) else round(float(row["p_child"]), 3),
            "cos_soup50": None if pd.isna(row.get("cos_soup50_centroid")) else round(float(row["cos_soup50_centroid"]), 3),
            "cos_mect": None if pd.isna(row.get("cos_mect_centroid")) else round(float(row["cos_mect_centroid"]), 3),
            "e_lt300": round(float(row.get("e_lt300", 0) or 0), 4),
            "whole_rms_db": round(float(row.get("whole_rms_db", -120) or -120), 1),
            "max_eval_s": None if pd.isna(row.get("student_max_eval_cos_soup50")) else round(float(row["student_max_eval_cos_soup50"]), 3),
            "max_eval_m": None if pd.isna(row.get("student_max_eval_cos_mect")) else round(float(row["student_max_eval_cos_mect"]), 3),
            "min_pair_s": None if pd.isna(row.get("student_min_pair_cos_soup50")) else round(float(row["student_min_pair_cos_soup50"]), 3),
            "dom_ratio": None if pd.isna(row.get("student_dominant_cluster_ratio")) else round(float(row["student_dominant_cluster_ratio"]), 2),
            "peaks": peaks,
            "audio_b64": b64,
        }

    records = sample_df.to_dict(orient="records")
    cards: List[Optional[Dict[str, Any]]] = [None] * len(records)
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(_prep_card, i, r): i for i, r in enumerate(records)}
        for fut in as_completed(futs):
            c = fut.result()
            cards[c["id"] - 1] = c

    # Save sample manifest JSONL alongside HTML for traceability
    html_out = Path(args.html_out) if args.html_out else (out_dir / "stage3_listening_demo_350.html")
    sample_manifest_out = html_out.with_suffix(".manifest.json")
    meta_only = [{k: v for k, v in c.items() if k not in ("audio_b64", "peaks")} for c in cards if c]
    sample_manifest_out.write_text(
        json.dumps(
            {
                "generated_at": utc_now_iso(),
                "source_scores": str(scores_path),
                "counts": {"Tier-C1": len(c1_df), "Tier-C2": len(c2_df), "Drop": len(drop_df), "total": len(cards)},
                "items": meta_only,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    cards_json = json.dumps(cards, ensure_ascii=False, separators=(",", ":"))
    html_doc = _render_listening_demo_html(
        cards_json=cards_json,
        n_c1=len(c1_df),
        n_c2=len(c2_df),
        n_drop=len(drop_df),
        source_label=str(scores_path),
        generated_at=utc_now_iso(),
    )
    html_out.write_text(html_doc, encoding="utf-8")
    sz_mb = html_out.stat().st_size / (1024 * 1024)
    print(f"[stage3] DONE in {time.time() - t0:.1f}s -> {html_out} ({sz_mb:.2f} MB)", flush=True)


def _render_listening_demo_html(
    cards_json: str,
    n_c1: int,
    n_c2: int,
    n_drop: int,
    source_label: str,
    generated_at: str,
) -> str:
    esc_src = html_lib.escape(source_label)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Elementary Classroom Tier-C1/C2 Listening Audit ({n_c1+n_c2+n_drop} Clips)</title>
<style>
  :root {{
    --bg:#0f172a; --panel:#1e293b; --card:#162032; --border:#334155;
    --text:#f1f5f9; --muted:#94a3b8; --c1:#10b981; --c2:#3b82f6; --drop:#ef4444; --warn:#f59e0b;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ position:sticky; top:0; z-index:20; background:rgba(15,23,42,0.96); backdrop-filter:blur(8px); border-bottom:1px solid var(--border); padding:12px 20px; }}
  .title-row {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; }}
  h1 {{ margin:0; font-size:18px; }}
  .sub {{ font-size:12px; color:var(--muted); }}
  .kpi-bar {{ display:flex; flex-wrap:wrap; gap:10px; margin-top:10px; }}
  .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:6px 12px; font-size:12px; }}
  .kpi b {{ font-size:14px; }}
  .kpi.ok {{ border-color:var(--c1); }}
  .kpi.bad {{ border-color:var(--drop); }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; align-items:center; }}
  button, select, input {{ background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:12px; cursor:pointer; }}
  button:hover {{ border-color:#64748b; }}
  button.active {{ background:#2563eb; border-color:#3b82f6; }}
  .btn-export {{ background:#0f766e; border-color:#14b8a6; }}
  main {{ max-width:1360px; margin:16px auto; padding:0 16px 60px; display:grid; grid-template-columns:repeat(auto-fill,minmax(410px,1fr)); gap:14px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; display:flex; flex-direction:column; gap:8px; }}
  .card.active-card {{ border-color:#60a5fa; box-shadow:0 0 0 1px #60a5fa; }}
  .card.verdict-pass {{ border-left:4px solid var(--c1); }}
  .card.verdict-fail {{ border-left:4px solid var(--drop); }}
  .card.verdict-unsure {{ border-left:4px solid var(--warn); }}
  .card-hdr {{ display:flex; justify-content:space-between; align-items:center; gap:6px; }}
  .badge {{ font-size:11px; font-weight:600; padding:2px 8px; border-radius:999px; }}
  .b-c1 {{ background:rgba(16,185,129,0.2); color:#34d399; border:1px solid #10b981; }}
  .b-c2 {{ background:rgba(59,130,246,0.2); color:#60a5fa; border:1px solid #3b82f6; }}
  .b-drop {{ background:rgba(239,68,68,0.2); color:#f87171; border:1px solid #ef4444; }}
  .meta-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:4px 8px; font-size:11px; color:var(--muted); }}
  .meta-grid span b {{ color:var(--text); font-weight:600; }}
  canvas.wave {{ width:100%; height:56px; background:#0b1220; border-radius:6px; display:block; cursor:pointer; }}
  audio {{ width:100%; height:32px; }}
  .asr {{ font-size:11px; color:#cbd5e1; background:#0b1220; padding:5px 8px; border-radius:5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .audit-row {{ display:flex; flex-wrap:wrap; gap:5px; }}
  .audit-row button {{ flex:1; min-width:70px; font-size:11px; padding:5px 4px; }}
  .audit-row button.sel-pass {{ background:#065f46; border-color:#10b981; color:#ecfdf5; }}
  .audit-row button.sel-fail {{ background:#7f1d1d; border-color:#ef4444; color:#fef2f2; }}
  .audit-row button.sel-warn {{ background:#78350f; border-color:#f59e0b; color:#fffbeb; }}
  .kbd-hint {{ font-size:11px; color:var(--muted); margin-left:auto; }}
</style>
</head>
<body>
<header>
  <div class="title-row">
    <div>
      <h1>Elementary Classroom Tier-C1/C2 Listening Audit ({n_c1+n_c2+n_drop} Clips)</h1>
      <div class="sub">Generated {generated_at} | Source: {esc_src} | Target Gate: &lt;1.0% Parent/Adult Contamination</div>
    </div>
    <div style="display:flex;gap:8px;">
      <button class="btn-export" onclick="exportAudit('json')">Export JSON</button>
      <button class="btn-export" onclick="exportAudit('csv')">Export CSV</button>
      <button onclick="resetAudits()">Reset</button>
    </div>
  </div>
  <div class="kpi-bar" id="kpiBar"></div>
  <div class="controls">
    <button class="active" data-filter="ALL" onclick="setFilter('ALL',this)">All ({n_c1+n_c2+n_drop})</button>
    <button data-filter="Tier-C1" onclick="setFilter('Tier-C1',this)">Tier-C1 ({n_c1})</button>
    <button data-filter="Tier-C2" onclick="setFilter('Tier-C2',this)">Tier-C2 ({n_c2})</button>
    <button data-filter="Drop" onclick="setFilter('Drop',this)">Dropped ({n_drop})</button>
    <button data-filter="UNAUDITED" onclick="setFilter('UNAUDITED',this)">Unaudited</button>
    <button data-filter="FAIL" onclick="setFilter('FAIL',this)">Failed Only</button>
    <input id="searchBox" type="text" placeholder="Filter student / lesson / drop_reason..." oninput="renderList()" style="width:220px;"/>
    <span class="kbd-hint">Keys on active card: [Space] Play/Pause | [1] Child Pass | [2] Parent Fail | [3] Multi-Spk Fail | [4] Echo/Noise | [5] Unsure | [N/P] Next/Prev</span>
  </div>
</header>
<main id="grid"></main>

<script>
const CLIPS = {cards_json};
const STORE_KEY = "elem_v3_audit_v1";
let audits = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");
let currentFilter = "ALL";
let activeClipId = CLIPS.length ? CLIPS[0].id : null;

const LABELS = [
  ["pass_child", "1 Child Pass", "sel-pass"],
  ["fail_parent", "2 Parent Fail", "sel-fail"],
  ["fail_multi", "3 Multi/Ov", "sel-fail"],
  ["fail_echo", "4 Echo/Noise", "sel-fail"],
  ["unsure", "5 Unsure", "sel-warn"],
];

function saveAudits() {{
  localStorage.setItem(STORE_KEY, JSON.stringify(audits));
  updateKPIs();
}}

function setVerdict(clipId, verdict) {{
  if (audits[clipId] === verdict) delete audits[clipId];
  else audits[clipId] = verdict;
  saveAudits();
  updateCardUI(clipId);
}}

function setFilter(f, btn) {{
  currentFilter = f;
  document.querySelectorAll('.controls button[data-filter]').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderList();
}}

function updateKPIs() {{
  const bar = document.getElementById('kpiBar');
  const tiers = ["Tier-C1", "Tier-C2", "Drop"];
  let html = "";
  for (const t of tiers) {{
    const sub = CLIPS.filter(c => c.tier === t);
    const audited = sub.filter(c => audits[c.id]);
    const pass = audited.filter(c => audits[c.id] === "pass_child").length;
    const parentFail = audited.filter(c => audits[c.id] === "fail_parent").length;
    const anyFail = audited.filter(c => audits[c.id] && audits[c.id].startsWith("fail_")).length;
    const pRate = audited.length ? (100 * parentFail / audited.length).toFixed(2) : "—";
    const cls = (t !== "Drop" && audited.length >= 10) ? (parseFloat(pRate) < 1.0 ? "ok" : "bad") : "";
    html += `<div class="kpi ${{cls}}"><b>${{t}}</b>: audited ${{audited.length}}/${{sub.length}} | Child Pass ${{pass}} | Parent Fail <b>${{parentFail}} (${{pRate}}%)</b> | All Fail ${{anyFail}}</div>`;
  }}
  bar.innerHTML = html;
}}

function drawWave(canvas, clip) {{
  const ctx = canvas.getContext('2d');
  const w = canvas.width = canvas.clientWidth * (window.devicePixelRatio || 1);
  const h = canvas.height = 56 * (window.devicePixelRatio || 1);
  ctx.clearRect(0, 0, w, h);
  // Shade VAD intervals
  const dur = Math.max(clip.shown_sec || clip.duration_sec || 1, 0.1);
  ctx.fillStyle = "rgba(16, 185, 129, 0.22)";
  for (const [s, e] of (clip.vad_intervals || [])) {{
    const x0 = Math.max(0, Math.min(1, s / dur)) * w;
    const x1 = Math.max(0, Math.min(1, e / dur)) * w;
    if (x1 > x0) ctx.fillRect(x0, 0, x1 - x0, h);
  }}
  // Draw waveform peaks
  const peaks = clip.peaks || [];
  const barW = w / Math.max(peaks.length, 1);
  ctx.fillStyle = clip.tier === "Tier-C1" ? "#34d399" : (clip.tier === "Tier-C2" ? "#60a5fa" : "#f87171");
  for (let i = 0; i < peaks.length; i++) {{
    const bh = Math.max(2, peaks[i] * (h * 0.85));
    ctx.fillRect(i * barW, (h - bh) / 2, Math.max(1, barW - 1), bh);
  }}
}}

function updateCardUI(clipId) {{
  const el = document.getElementById(`card-${{clipId}}`);
  if (!el) return;
  const v = audits[clipId] || "";
  el.classList.remove("verdict-pass", "verdict-fail", "verdict-unsure");
  if (v === "pass_child") el.classList.add("verdict-pass");
  else if (v.startsWith("fail_")) el.classList.add("verdict-fail");
  else if (v === "unsure") el.classList.add("verdict-unsure");
  el.querySelectorAll(".audit-row button").forEach(btn => {{
    btn.className = "";
    if (btn.dataset.v === v) btn.className = btn.dataset.cls;
  }});
}}

function setActiveCard(clipId) {{
  activeClipId = clipId;
  document.querySelectorAll(".card.active-card").forEach(c => c.classList.remove("active-card"));
  const el = document.getElementById(`card-${{clipId}}`);
  if (el) el.classList.add("active-card");
}}

function renderList() {{
  const q = (document.getElementById('searchBox').value || "").trim().toLowerCase();
  const grid = document.getElementById('grid');
  const filtered = CLIPS.filter(c => {{
    if (currentFilter === "Tier-C1" && c.tier !== "Tier-C1") return false;
    if (currentFilter === "Tier-C2" && c.tier !== "Tier-C2") return false;
    if (currentFilter === "Drop" && c.tier !== "Drop") return false;
    if (currentFilter === "UNAUDITED" && audits[c.id]) return false;
    if (currentFilter === "FAIL" && !(audits[c.id] && audits[c.id].startsWith("fail_"))) return false;
    if (q) {{
      const hay = `${{c.student_id}} ${{c.lesson}} ${{c.track}} ${{c.collection}} ${{c.drop_reason}} ${{c.judge_result}} ${{c.asr_text}}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  grid.innerHTML = "";
  for (const c of filtered) {{
    const card = document.createElement("div");
    card.className = "card" + (c.id === activeClipId ? " active-card" : "");
    card.id = `card-${{c.id}}`;
    card.onclick = () => setActiveCard(c.id);
    const bcls = c.tier === "Tier-C1" ? "b-c1" : (c.tier === "Tier-C2" ? "b-c2" : "b-drop");
    const dropTxt = c.drop_reason ? ` | ${{c.drop_reason}}` : "";
    card.innerHTML = `
      <div class="card-hdr">
        <div><b>#${{c.id}}</b> <span class="badge ${{bcls}}">${{c.tier}}${{dropTxt}}</span></div>
        <div class="sub">${{c.collection}} / ${{c.track}} / stu=${{c.student_id}}</div>
      </div>
      <div class="sub" title="${{c.audio_path}}">${{c.date}} · ${{c.lesson}} · judge=${{c.judge_result || "<blank>"}}</div>
      <canvas class="wave" id="wave-${{c.id}}"></canvas>
      <audio controls preload="none" id="audio-${{c.id}}" src="data:audio/wav;base64,${{c.audio_b64}}"></audio>
      <div class="meta-grid">
        <span>Age: <b>${{c.pred_age ?? "N/A"}}</b> (${{c.pred_gender || "-"}})</span>
        <span>Soup50 cos: <b>${{c.cos_soup50 ?? "N/A"}}</b></span>
        <span>MECT cos: <b>${{c.cos_mect ?? "N/A"}}</b></span>
        <span>VAD: <b>${{c.vad_speech_sec}}s</b> / ${{c.duration_sec}}s</span>
        <span>Spk/Ov: <b>${{c.vad_speakers_after}}</b> / ${{c.vad_has_overlap ? "OV" : "no-ov"}}</span>
        <span>Echo: <b>&lt;300=${{c.e_lt300}}</b>, ${{c.whole_rms_db}}dB</span>
        <span>EvalMax: <b>S=${{c.max_eval_s ?? "-"}} M=${{c.max_eval_m ?? "-"}}</b></span>
        <span>PairMinS: <b>${{c.min_pair_s ?? "-"}}</b></span>
        <span>DomRatio: <b>${{c.dom_ratio ?? "-"}}</b></span>
      </div>
      <div class="asr" title="${{c.asr_text}}">ASR: ${{c.asr_text || "(empty)"}}</div>
      <div class="audit-row">
        ${{LABELS.map(([v, txt, cls]) => `<button data-v="${{v}}" data-cls="${{cls}}" onclick="event.stopPropagation();setActiveCard(${{c.id}});setVerdict(${{c.id}},'${{v}}')">${{txt}}</button>`).join("")}}
      </div>
    `;
    grid.appendChild(card);
    updateCardUI(c.id);
    requestAnimationFrame(() => drawWave(document.getElementById(`wave-${{c.id}}`), c));
  }}
  updateKPIs();
}}

function exportAudit(fmt) {{
  const rows = CLIPS.map(c => ({{
    id: c.id, clip_id: c.clip_id, tier: c.tier, drop_reason: c.drop_reason,
    collection: c.collection, track: c.track, student_id: c.student_id,
    pred_age: c.pred_age, cos_soup50: c.cos_soup50, cos_mect: c.cos_mect,
    verdict: audits[c.id] || "", audio_path: c.audio_path
  }}));
  let content, mime, ext;
  if (fmt === "json") {{
    content = JSON.stringify({{exported_at: new Date().toISOString(), rows}}, null, 2);
    mime = "application/json"; ext = "json";
  }} else {{
    const cols = Object.keys(rows[0] || {{}});
    content = cols.join(",") + "\\n" + rows.map(r => cols.map(k => JSON.stringify(r[k] ?? "")).join(",")).join("\\n");
    mime = "text/csv"; ext = "csv";
  }}
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], {{type: mime}}));
  a.download = `elementary_v3_listening_audit.${{ext}}`;
  a.click();
}}

function resetAudits() {{
  if (confirm("Clear all saved local audit verdicts?")) {{
    audits = {{}};
    saveAudits();
    renderList();
  }}
}}

document.addEventListener("keydown", e => {{
  if (e.target.tagName === "INPUT" || !activeClipId) return;
  if (e.code === "Space") {{
    e.preventDefault();
    const aud = document.getElementById(`audio-${{activeClipId}}`);
    if (aud) aud.paused ? aud.play() : aud.pause();
  }} else if (["1","2","3","4","5"].includes(e.key)) {{
    setVerdict(activeClipId, LABELS[parseInt(e.key) - 1][0]);
  }} else if (e.key.toLowerCase() === "n" || e.key.toLowerCase() === "p") {{
    const cards = Array.from(document.querySelectorAll(".card")).map(el => parseInt(el.id.replace("card-","")));
    const idx = cards.indexOf(activeClipId);
    const nextIdx = e.key.toLowerCase() === "n" ? Math.min(cards.length - 1, idx + 1) : Math.max(0, idx - 1);
    if (cards[nextIdx]) {{
      setActiveCard(cards[nextIdx]);
      document.getElementById(`card-${{cards[nextIdx]}}`)?.scrollIntoView({{behavior:"smooth", block:"center"}});
    }}
  }}
}});

renderList();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 1 Elementary Classroom (20260429 U 20260526) Cleaning & Demo Pipeline"
    )
    sub = p.add_subparsers(dest="stage", required=True)

    # stage1_metadata
    p1 = sub.add_parser("stage1_metadata", help="CPU-only metadata unification & mandatory quarantine")
    p1.add_argument("--col-20260429", type=str, default=str(DEFAULT_COL_20260429))
    p1.add_argument("--col-20260526", type=str, default=str(DEFAULT_COL_20260526))
    p1.add_argument("--quarantine-20260910", type=str, default=str(DEFAULT_QUARANTINE_20260910))
    p1.add_argument("--quarantine-20260318", type=str, default=str(DEFAULT_QUARANTINE_20260318))
    p1.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p1.add_argument("--workers", type=int, default=32)

    # stage2_gpu_score
    p2 = sub.add_parser("stage2_gpu_score", help="Multi-GPU scoring, acoustic cross-dedup, and Tier-C1/C2 classification")
    p2.add_argument("--manifest", type=str, default="")
    p2.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p2.add_argument("--soup50-ckpt", type=str, default=str(DEFAULT_SOUP50_CKPT))
    p2.add_argument("--soup50-cfg", type=str, default=str(DEFAULT_SOUP50_CFG))
    p2.add_argument("--mect-ckpt", type=str, default=str(DEFAULT_MECT_CKPT))
    p2.add_argument("--age-gender-dir", type=str, default=str(DEFAULT_AGE_GENDER_DIR))
    p2.add_argument("--vad-onnx", type=str, default=str(DEFAULT_VAD_ONNX))
    p2.add_argument("--vad-toml", type=str, default=str(DEFAULT_VAD_TOML))
    p2.add_argument("--eval-50kids", type=str, default=str(DEFAULT_EVAL_50KIDS))
    p2.add_argument("--eval-913", type=str, default=str(DEFAULT_EVAL_913))
    p2.add_argument("--eval-923", type=str, default=str(DEFAULT_EVAL_923))
    p2.add_argument("--eval-928", type=str, default=str(DEFAULT_EVAL_928))
    p2.add_argument("--eval-20260910", type=str, default=str(DEFAULT_EVAL_20260910))
    p2.add_argument("--eval-20260318", type=str, default=str(DEFAULT_EVAL_20260318))
    p2.add_argument("--quarantine-20260318", type=str, default=str(DEFAULT_QUARANTINE_20260318))
    p2.add_argument("--eval-dedup-cos", type=float, default=0.65)
    p2.add_argument("--c1-pair-cos", type=float, default=0.80)
    p2.add_argument("--c1-max-age", type=float, default=19.0)
    p2.add_argument("--c2-max-age", type=float, default=15.0)
    p2.add_argument("--c2-min-clips", type=int, default=4)
    p2.add_argument("--c2-min-dom-ratio", type=float, default=0.70)
    p2.add_argument("--c2-min-intra-cos-soup50", type=float, default=0.65)
    p2.add_argument("--c2-min-intra-cos-mect", type=float, default=0.60)
    p2.add_argument("--clip-cos-thresh", type=float, default=0.55)
    p2.add_argument("--ag-batch-size", type=int, default=16)
    p2.add_argument("--sv-batch-size", type=int, default=16)
    p2.add_argument("--log-every", type=int, default=500)
    p2.add_argument("--limit", type=int, default=0, help="If >0, run smoke test on N clips")
    p2.add_argument("--seed", type=int, default=42)
    p2.add_argument("--cpu-only", action="store_true")
    p2.add_argument("--no-bf16", action="store_true")
    p2.add_argument("--force-live-vad", action="store_true")
    p2.add_argument("--skip-eval-dedup", action="store_true")
    p2.add_argument("--recompute-eval-centroids", action="store_true")
    p2.add_argument("--overwrite-shards", action="store_true")

    # stage3_build_listening_demo
    p3 = sub.add_parser("stage3_build_listening_demo", help="Build self-contained 350-clip HTML listening audit demo")
    p3.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p3.add_argument("--scores-parquet", type=str, default="")
    p3.add_argument("--html-out", type=str, default="")
    p3.add_argument("--n-c1", type=int, default=200)
    p3.add_argument("--n-c2", type=int, default=100)
    p3.add_argument("--n-drop", type=int, default=50)
    p3.add_argument("--max-audio-sec", type=float, default=12.0)
    p3.add_argument("--seed", type=int, default=42)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.stage == "stage1_metadata":
        run_stage1_metadata(args)
    elif args.stage == "stage2_gpu_score":
        run_stage2_gpu_score(args)
    elif args.stage == "stage3_build_listening_demo":
        run_stage3_build_listening_demo(args)
    else:
        raise ValueError(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    main()
