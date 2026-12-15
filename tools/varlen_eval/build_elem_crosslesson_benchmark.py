#!/usr/bin/env python3
"""Build the 100% Zero-Leakage Elem-CrossLesson-v1 SV Benchmark.

Creates three tracks + a mandatory fail-closed zero-leakage audit under
`/root/group-shared/voiceprint/artifacts/redimnet2/elem_crosslesson_v1/`:
  - Track A (`elem_crosslesson_track_a`): True cross-lesson / cross-month Chinese
    elementary student verification built from the 51 quarantined UIDs
    (50 from 20260318 ∩ (20260429 ∪ 20260526) + UID 30138 from 20260910).
  - Track B (`elem_withinlesson_20260910`): Within-lesson large-N natural VarLen
    elementary verification from xiaoxue_zhaosheng_class_audios_20260910 (incl. >=8s & >=16s).
  - Track C (`elem_3impostor_stress`): Unified single-threshold 3-impostor-pool stress
    (Track A enrolled students vs Child-vs-Child, 500 real Parent/Adult clips, 500 real
    tablet AI-teacher Echo clips — all 100% excluded from varlen_v3_index training).

Hard safety invariant:
  - Fail-closed zero-leakage audit asserts ZERO speaker UID overlap and ZERO
    audio path / realpath / (st_dev, st_ino) inode / wav_hex overlap between
    every clip in Track A/B/C and the varlen_v3_index training set.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

REPO_ROOT = Path("/root/code/github_repos/redimnet2-fork")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.varlen_eval.varlen_benchmark_suite import (
    NATURAL_ACTIVE_BINS,
    assign_natural_duration_bin,
)

DEFAULT_OUT_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/elem_crosslesson_v1")
DEFAULT_ELEM_V3_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/elementary_classroom_v3")
DEFAULT_V3_INDEX_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index")
DEFAULT_COL_20260429 = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_diarization/"
    "xiaoxue_yuwen_yingyu_largescale_online_data_20260429_collections"
)
DEFAULT_COL_20260526 = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_diarization/"
    "xiaoxue_yuwen_yingyu_shuxue_largescale_online_data_20260526_collections"
)
DEFAULT_DIR_20260318_WAVS = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_diarization/"
    "xiaoxueyuwen_online_annotated_test_data_20260318_collections/"
    "xiaoxueyuwen_online_annotated_test_data_20260318"
)
DEFAULT_CSV_20260318 = Path(
    "/root/group-shared/voiceprint/data/test_data/voice_activity_detection/"
    "xiaoxueyuwen_online_annotated_test_data_20260318_collections/"
    "for_爱莲_export_20260310_20260313_2.csv"
)
DEFAULT_DIR_20260910 = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_diarization/"
    "xiaoxue_zhaosheng_class_audios_20260910"
)
DEFAULT_DIAR_20260910_SUBDIR = (
    "speaker_diarize_infer_chunk16_12m_xiaoxue_offline_vad_postseg_speaker_prune50_"
    "redimnet2_b6_trt_fp16_vadprofile_min1_results"
)
DEFAULT_SOUP50_CKPT = Path(
    "/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e4_candidates/soup_50_e1_e4.pt"
)
DEFAULT_SOUP50_CFG = Path(
    "/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/lm_config.yaml"
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return arr / max(n, 1e-8)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(n, 1e-8)


def extract_url_wav_stem(url_or_name: str) -> str:
    if not url_or_name:
        return ""
    s = str(url_or_name).strip().split("?")[0]
    return Path(s).stem.strip()


def normalize_elem_uid(speaker_id: str) -> Optional[str]:
    s = str(speaker_id or "").strip()
    if not s:
        return None
    if s.startswith("ELEM_"):
        return s[len("ELEM_") :].strip() or None
    return s


def merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    pts = sorted((float(s), float(e)) for s, e in intervals if float(e) > float(s))
    if not pts:
        return []
    out: List[Tuple[float, float]] = [pts[0]]
    for s, e in pts[1:]:
        ps, pe = out[-1]
        if s <= pe:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out


def total_interval_duration(intervals: Sequence[Tuple[float, float]]) -> float:
    return float(sum(max(0.0, e - s) for s, e in merge_intervals(intervals)))


def parse_rttm_file(rttm_path: Path) -> Dict[str, Any]:
    """Parse an RTTM file into segments, speaker count, overlap, and active speech duration."""
    if not rttm_path or not rttm_path.is_file():
        return {
            "has_rttm": False,
            "num_speakers": 0,
            "has_overlap": False,
            "overlap_sec": 0.0,
            "total_speech_sec": 0.0,
            "intervals": [],
            "segments": [],
        }
    segs: List[List[Any]] = []
    by_spk: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for line in rttm_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 8 or parts[0] != "SPEAKER":
            continue
        try:
            st = float(parts[3])
            dur = float(parts[4])
        except ValueError:
            continue
        if dur <= 0:
            continue
        spk = str(parts[7]).strip()
        en = st + dur
        segs.append([round(st, 4), round(en, 4), spk])
        by_spk[spk].append((st, en))

    merged_by_spk = {spk: merge_intervals(iv) for spk, iv in by_spk.items()}
    all_iv = [iv for ivs in merged_by_spk.values() for iv in ivs]
    merged_all = merge_intervals(all_iv)
    total_speech = total_interval_duration(merged_all)

    events: List[Tuple[float, int]] = []
    for ivs in merged_by_spk.values():
        for s, e in ivs:
            events.append((s, 1))
            events.append((e, -1))
    events.sort(key=lambda x: (x[0], x[1]))
    active = 0
    ov_sec = 0.0
    prev_t: Optional[float] = None
    for t, delta in events:
        if prev_t is not None and active >= 2 and t > prev_t:
            ov_sec += t - prev_t
        active += delta
        prev_t = t

    return {
        "has_rttm": True,
        "num_speakers": len(merged_by_spk),
        "has_overlap": bool(ov_sec > 1e-4),
        "overlap_sec": round(float(ov_sec), 4),
        "total_speech_sec": round(float(total_speech), 4),
        "intervals": [[round(s, 4), round(e, 4)] for s, e in merged_all],
        "segments": segs,
    }


def compute_dsp_echo_features(wav: np.ndarray, sr: int = 16000) -> Tuple[float, float, bool]:
    """Exact DSP echo detector matching elementary_classroom_v3: e_lt300 < 0.10 and rms_db < -28."""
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
        k_cut = int(math.ceil(300.0 * n / float(sr)))
        e_lt300 = float(spec[:k_cut].sum() / total_energy)
    is_echo = (e_lt300 < 0.10) and (whole_rms_db < -28.0)
    return round(e_lt300, 6), round(whole_rms_db, 4), bool(is_echo)


def load_mono_16k(path: str, target_sr: int = 16000) -> np.ndarray:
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
    intervals: Sequence[Sequence[float]],
    sr: int = 16000,
    max_sec: Optional[float] = None,
) -> np.ndarray:
    if wav.size == 0:
        return wav
    pts = [(float(iv[0]), float(iv[1])) for iv in intervals if len(iv) >= 2 and float(iv[1]) > float(iv[0])]
    merged = merge_intervals(pts)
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


def stat_file_identity(path: str) -> Dict[str, Any]:
    try:
        st = os.stat(path)
        return {
            "exists": True,
            "file_size_bytes": int(st.st_size),
            "st_dev": int(st.st_dev),
            "st_ino": int(st.st_ino),
            "real_path": os.path.realpath(path),
        }
    except OSError:
        return {
            "exists": False,
            "file_size_bytes": -1,
            "st_dev": -1,
            "st_ino": -1,
            "real_path": "",
        }


def _normalize_date_str(val: str) -> str:
    s = re.sub(r"[^0-9]", "", str(val or "").strip())
    if len(s) >= 8:
        return s[:8]
    return s or "00000000"


def collect_track_a_raw_candidates(
    quarantine_audit_path: Path,
    col_20260429: Path,
    col_20260526: Path,
    csv_20260318: Path,
    dir_20260318_wavs: Path,
    dir_20260910: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Collect all raw candidate clips for the 51 quarantined UIDs across 20260318/0429/0526/0910."""
    qa = json.loads(quarantine_audit_path.read_text(encoding="utf-8"))
    q_uids = sorted(set(str(u).strip() for u in qa["overlap_union_uids"] if str(u).strip()))
    q_uid_set = set(q_uids)

    # 1. 20260429 + 20260526 raw manifests (the exact 7,253 quarantined clips)
    m29 = pd.read_csv(col_20260429 / "original_audios" / "manifest_scheme_b.csv", dtype=str).fillna("")
    m29["collection"] = "20260429"
    m29["audio_root"] = str(col_20260429 / "original_audios")

    m26 = pd.read_csv(col_20260526 / "original_audio" / "manifest_scheme_b.csv", dtype=str).fillna("")
    m26 = m26[~m26["track"].isin(["yw_tiyan", "yw_zhengjia"])].copy()
    m26["collection"] = "20260526"
    m26["audio_root"] = str(col_20260526 / "original_audio")

    df_0405 = pd.concat([m29, m26], ignore_index=True)
    df_0405["student_id"] = df_0405["student_id"].astype(str).str.strip()
    df_0405 = df_0405[df_0405["student_id"].isin(q_uid_set)].copy().reset_index(drop=True)

    vad26_rttm_map: Dict[str, str] = {}
    for subname in ["sx", "yw_tiyan", "yw_zhengjia", "yy"]:
        p = col_20260526 / f"speaker_analysis_{subname}_with_vad_20260526" / "per_audio_analysis.csv"
        if p.is_file():
            cdf = pd.read_csv(p, dtype=str).fillna("")
            for r in cdf.to_dict(orient="records"):
                stem = Path(r.get("rel_path", "")).stem
                rp = str(r.get("rttm", "")).strip()
                if stem and rp:
                    vad26_rttm_map[stem] = rp

    diar29_root = col_20260429 / "original_audios_speaker_diarize_infer_processed_20260509"
    diar26_root = col_20260526 / "original_audio_speaker_diarize_infer_processed_20260526_with_midinfo"

    def _stat_0405_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        col = row["collection"]
        lp = str(row["local_path"]).strip()
        ap = os.path.join(row["audio_root"], lp)
        stem = Path(lp).stem
        sid = str(row["student_id"]).strip()
        date_s = _normalize_date_str(row.get("date", ""))
        lesson = str(row.get("lesson", "")).strip() or "unknown_lesson"
        track = str(row.get("track", "")).strip()
        sess = str(row.get("session_id", "")).strip()

        rttm_path = ""
        if col == "20260429":
            cand = diar29_root / Path(lp).with_suffix(".rttm")
            if cand.is_file():
                rttm_path = str(cand)
        else:
            rp = vad26_rttm_map.get(stem, "")
            if rp and os.path.isfile(rp):
                rttm_path = rp
            else:
                cand = diar26_root / Path(lp).with_suffix(".rttm")
                if cand.is_file():
                    rttm_path = str(cand)

        st = stat_file_identity(ap)
        if not st["exists"]:
            return None
        return {
            "clip_id": f"{col}:{sid}:{stem}",
            "student_id": sid,
            "collection": col,
            "track": track,
            "date": date_s,
            "month": date_s[:6],
            "lesson": lesson,
            "lesson_key": f"{date_s}:{lesson}",
            "session_id": sess,
            "wav_hex": stem,
            "audio_path": ap,
            "real_path": st["real_path"],
            "st_dev": st["st_dev"],
            "st_ino": st["st_ino"],
            "file_size_bytes": st["file_size_bytes"],
            "pre_rttm_path": rttm_path,
        }

    with ThreadPoolExecutor(max_workers=16) as ex:
        raw_0405_recs = [r for r in ex.map(_stat_0405_row, df_0405.to_dict(orient="records")) if r is not None]

    records: List[Dict[str, Any]] = []
    seen_inodes: Set[Tuple[int, int]] = set()
    seen_wav_hex: Set[str] = set()

    for r in raw_0405_recs:
        ino_key = (r["st_dev"], r["st_ino"])
        if ino_key in seen_inodes or r["wav_hex"] in seen_wav_hex:
            continue
        seen_inodes.add(ino_key)
        seen_wav_hex.add(r["wav_hex"])
        records.append(r)

    n_0405 = len(records)

    # 2. 20260318 March clips for the 50 overlapping UIDs
    df318 = pd.read_csv(csv_20260318, dtype=str).fillna("")
    df318["student_id"] = df318["学生ID"].astype(str).str.strip()
    df318["wav_hex"] = df318["用户回答-音频"].map(extract_url_wav_stem)
    df318_q = df318[df318["student_id"].isin(q_uid_set)].copy()

    wav318_map: Dict[str, Path] = {}
    if dir_20260318_wavs.is_dir():
        for w in sorted(dir_20260318_wavs.rglob("*.wav")):
            hx = w.stem.split("_")[-1]
            wav318_map[hx] = w

    n_318_csv_rows = len(df318_q)
    n_318_added = 0
    for row in df318_q.to_dict(orient="records"):
        hx = row["wav_hex"]
        wpath = wav318_map.get(hx)
        if wpath is None:
            continue
        st = stat_file_identity(str(wpath))
        if not st["exists"]:
            continue
        ino_key = (st["st_dev"], st["st_ino"])
        if ino_key in seen_inodes or hx in seen_wav_hex:
            continue
        seen_inodes.add(ino_key)
        seen_wav_hex.add(hx)
        sid = row["student_id"]
        date_s = _normalize_date_str(row.get("发生时间", "20260311"))
        lesson = str(row.get("课节名称", "")).strip() or "20260318_yw"
        sess = str(row.get("会话ID", "")).strip()
        records.append({
            "clip_id": f"20260318:{sid}:{hx}",
            "student_id": sid,
            "collection": "20260318",
            "track": "yw",
            "date": date_s,
            "month": date_s[:6],
            "lesson": lesson,
            "lesson_key": f"{date_s}:{lesson}",
            "session_id": sess,
            "wav_hex": hx,
            "audio_path": str(wpath),
            "real_path": st["real_path"],
            "st_dev": st["st_dev"],
            "st_ino": st["st_ino"],
            "file_size_bytes": st["file_size_bytes"],
            "pre_rttm_path": "",
        })
        n_318_added += 1

    # 3. UID 30138 September clips from 20260910
    df910 = pd.read_csv(dir_20260910 / "audio_uid_map.tsv", sep="\t", dtype=str).fillna("")
    df910["uid"] = df910["uid"].astype(str).str.strip()
    df910_q = df910[df910["uid"].isin(q_uid_set)].copy()
    diar910_root = dir_20260910 / DEFAULT_DIAR_20260910_SUBDIR
    n_910_added = 0
    for row in df910_q.to_dict(orient="records"):
        sid = row["uid"]
        stem = Path(row["filename"]).stem
        wpath = dir_20260910 / row["relative_wav_path"]
        st = stat_file_identity(str(wpath))
        if not st["exists"]:
            continue
        ino_key = (st["st_dev"], st["st_ino"])
        if ino_key in seen_inodes or stem in seen_wav_hex:
            continue
        seen_inodes.add(ino_key)
        seen_wav_hex.add(stem)
        rttm_p = diar910_root / sid / f"{stem}.rttm"
        records.append({
            "clip_id": f"20260910:{sid}:{stem}",
            "student_id": sid,
            "collection": "20260910",
            "track": "zhaosheng",
            "date": "20260910",
            "month": "202609",
            "lesson": "20260910_zhaosheng",
            "lesson_key": "20260910:20260910_zhaosheng",
            "session_id": str(row.get("session", "")).strip(),
            "wav_hex": stem,
            "audio_path": str(wpath),
            "real_path": st["real_path"],
            "st_dev": st["st_dev"],
            "st_ino": st["st_ino"],
            "file_size_bytes": st["file_size_bytes"],
            "pre_rttm_path": str(rttm_p) if rttm_p.is_file() else "",
        })
        n_910_added += 1

    cand_df = pd.DataFrame(records)
    summary = {
        "quarantined_uids_total": len(q_uids),
        "raw_0429_0526_clips": n_0405,
        "raw_20260318_csv_rows_for_q_uids": n_318_csv_rows,
        "raw_20260318_on_disk_clips_added": n_318_added,
        "raw_20260910_30138_clips_added": n_910_added,
        "total_raw_candidates": len(cand_df),
        "unique_uids_in_candidates": int(cand_df["student_id"].nunique()) if len(cand_df) else 0,
    }
    return cand_df, summary


def score_track_a_candidates_gpu(
    cand_df: pd.DataFrame,
    elem_v3_dir: Path,
    soup50_ckpt: Path,
    soup50_cfg: Path,
    device_str: str = "cuda:0",
    batch_size: int = 16,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Run read-only GPU cleaning inference (VAD + DSP echo + soup50 + MECT + age-gender)."""
    import torch
    from tools.varlen_data.mine_elementary_classroom import (
        apply_vad_prune_to_rttm,
        build_models,
        extract_dual_embeddings_batch,
        predict_age_gender_batch,
    )

    models_dir = elem_v3_dir / "models"
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    ort_device = device_str if torch.cuda.is_available() else "cpu"

    print(
        f"[track_a_score] Loading cleaning models on {device} "
        f"(soup50 + mect + age-gender + conformer_vad)...",
        flush=True,
    )
    m_soup, m_mect, mect_feat_cfg, ag_proc, m_ag, vad_runner = build_models(
        soup50_ckpt=soup50_ckpt,
        soup50_cfg=soup50_cfg,
        mect_ckpt=models_dir / "mect_b2_fs84_cn.pt",
        age_gender_dir=models_dir / "wav2vec2-large-robust-24-ft-age-gender",
        vad_onnx=models_dir / "conformer_vad_noncausal_12m.sim.onnx",
        vad_toml=models_dir / "conformer_vad_noncausal.toml",
        device=device,
        ort_device=ort_device,
    )

    n = len(cand_df)
    e_lt300_arr = np.full(n, np.nan, dtype=np.float32)
    rms_db_arr = np.full(n, np.nan, dtype=np.float32)
    is_echo_arr = np.zeros(n, dtype=bool)
    wav_dur_arr = np.full(n, np.nan, dtype=np.float32)
    vad_sec_arr = np.zeros(n, dtype=np.float32)
    vad_nseg_arr = np.zeros(n, dtype=np.int32)
    vad_iv_json: List[str] = ["[]"] * n
    has_rttm_arr = np.zeros(n, dtype=bool)
    single_spk_arr = np.zeros(n, dtype=bool)
    rttm_nspk_arr = np.zeros(n, dtype=np.int32)
    rttm_ov_arr = np.zeros(n, dtype=np.float32)
    valid_emb_arr = np.zeros(n, dtype=bool)
    pred_age_arr = np.full(n, np.nan, dtype=np.float32)
    p_male_arr = np.full(n, np.nan, dtype=np.float32)
    p_child_arr = np.full(n, np.nan, dtype=np.float32)
    pred_gender_arr: List[str] = ["unknown"] * n
    score_err_arr: List[str] = [""] * n

    embs_s = np.zeros((n, 192), dtype=np.float32)
    embs_m = np.zeros((n, 192), dtype=np.float32)

    t0 = time.time()
    paths = cand_df["audio_path"].tolist()
    rttms = cand_df["pre_rttm_path"].tolist()

    def _prep_one(idx: int) -> Tuple[int, Optional[np.ndarray], Optional[Dict[str, Any]], Optional[str]]:
        try:
            w = load_mono_16k(paths[idx], target_sr=16000)
            rp = rttms[idx]
            rinfo = parse_rttm_file(Path(rp)) if (rp and os.path.isfile(rp)) else None
            return idx, w, rinfo, None
        except Exception as exc:
            return idx, None, None, f"decode_err:{type(exc).__name__}"

    chunk_sz = 256
    for start in range(0, n, chunk_sz):
        end = min(n, start + chunk_sz)
        with ThreadPoolExecutor(max_workers=24) as ex:
            loaded = list(ex.map(_prep_one, range(start, end)))

        speech_indices: List[int] = []
        speech_wavs: List[np.ndarray] = []

        for idx, wav, rinfo, err in loaded:
            if err is not None or wav is None or wav.size < 320:
                score_err_arr[idx] = err or "empty_wav"
                continue
            wav_dur_arr[idx] = float(wav.size / 16000.0)
            el, rdb, echo = compute_dsp_echo_features(wav, sr=16000)
            e_lt300_arr[idx] = el
            rms_db_arr[idx] = rdb
            is_echo_arr[idx] = echo

            try:
                vad_ivs = vad_runner.get_intervals_from_waveform(wav)
            except Exception as exc:
                score_err_arr[idx] = f"vad_err:{type(exc).__name__}"
                continue

            vad_ivs_merged = merge_intervals([(float(s), float(e)) for s, e in vad_ivs])
            vsec = total_interval_duration(vad_ivs_merged)
            vad_sec_arr[idx] = float(vsec)
            vad_nseg_arr[idx] = len(vad_ivs_merged)
            vad_iv_json[idx] = json.dumps(
                [[round(s, 3), round(e, 3)] for s, e in vad_ivs_merged],
                separators=(",", ":"),
            )

            if rinfo is not None and rinfo.get("has_rttm"):
                has_rttm_arr[idx] = True
                if vad_ivs_merged:
                    pruned = apply_vad_prune_to_rttm(rinfo["segments"], vad_ivs_merged)
                    n_after = int(pruned["vad_speakers_after"])
                    ov_sec = float(pruned["vad_overlap_sec"])
                    rttm_nspk_arr[idx] = n_after
                    rttm_ov_arr[idx] = ov_sec
                    single_spk_arr[idx] = (n_after == 1) and (ov_sec <= 1e-4)
                else:
                    rttm_nspk_arr[idx] = int(rinfo["num_speakers"])
                    rttm_ov_arr[idx] = float(rinfo["overlap_sec"])
                    single_spk_arr[idx] = (
                        int(rinfo["num_speakers"]) == 1 and float(rinfo["overlap_sec"]) <= 1e-4
                    )
            else:
                has_rttm_arr[idx] = False
                single_spk_arr[idx] = True

            # Skip GPU embedding + age-gender inference on already-rejected echo / multi-spk / empty clips
            if (not echo) and single_spk_arr[idx] and vsec >= 0.20:
                sw = extract_speech_waveform(wav, vad_ivs_merged, sr=16000, max_sec=16.0)
                if sw.size >= 1600:
                    speech_indices.append(idx)
                    speech_wavs.append(sw)

        # Length-sort speech_wavs so wav2vec2-large and ReDimNet2 have near-zero padding waste!
        if speech_indices:
            order = sorted(range(len(speech_wavs)), key=lambda j: speech_wavs[j].size)
            sorted_idx = [speech_indices[j] for j in order]
            sorted_wavs = [speech_wavs[j] for j in order]

            for b0 in range(0, len(sorted_idx), batch_size):
                b_idx = sorted_idx[b0 : b0 + batch_size]
                b_wavs = sorted_wavs[b0 : b0 + batch_size]
                ag_wavs = [w[: 16000 * 8] if w.size > 16000 * 8 else w for w in b_wavs]
                try:
                    es_b, em_b = extract_dual_embeddings_batch(
                        b_wavs, m_soup, m_mect, mect_feat_cfg, device, max_batch=16
                    )
                    ag_out = predict_age_gender_batch(
                        ag_wavs, ag_proc, m_ag, device, use_bf16=True
                    )
                    for j, orig_i in enumerate(b_idx):
                        v_s = es_b[j]
                        v_m = em_b[j]
                        if np.all(np.isfinite(v_s)) and np.all(np.isfinite(v_m)):
                            embs_s[orig_i] = l2_norm_rows(v_s)
                            embs_m[orig_i] = l2_norm_rows(v_m)
                            valid_emb_arr[orig_i] = True
                        age_j, _pf_j, pm_j, pc_j, g_j = ag_out[j]
                        pred_age_arr[orig_i] = float(age_j)
                        p_male_arr[orig_i] = float(pm_j)
                        p_child_arr[orig_i] = float(pc_j)
                        pred_gender_arr[orig_i] = str(g_j)
                except Exception as exc:
                    for orig_i in b_idx:
                        score_err_arr[orig_i] = f"gpu_err:{type(exc).__name__}"

        if end % 512 == 0 or end == n:
            el = time.time() - t0
            print(
                f"[track_a_score] {end}/{n} ({100.0 * end / max(n, 1):.1f}%) elapsed={el:.1f}s "
                f"rate={end / max(el, 1e-3):.1f} clips/s",
                flush=True,
            )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = cand_df.copy()
    out["audio_duration_sec"] = wav_dur_arr
    out["e_lt300"] = e_lt300_arr
    out["whole_rms_db"] = rms_db_arr
    out["is_echo"] = is_echo_arr
    out["vad_speech_sec"] = vad_sec_arr
    out["vad_num_segments"] = vad_nseg_arr
    out["vad_intervals_json"] = vad_iv_json
    out["has_rttm"] = has_rttm_arr
    out["rttm_num_speakers"] = rttm_nspk_arr
    out["rttm_overlap_sec"] = rttm_ov_arr
    out["is_single_spk_non_ov"] = single_spk_arr
    out["valid_emb"] = valid_emb_arr
    out["pred_age"] = pred_age_arr
    out["p_male"] = p_male_arr
    out["p_child"] = p_child_arr
    out["pred_gender"] = pred_gender_arr
    out["score_error"] = score_err_arr
    return out, embs_s, embs_m


def _dominant_student_reference(
    Ec_s: np.ndarray,
    Ec_m: np.ndarray,
    cand_idxs: Sequence[int],
    cluster_thresh: float = 0.30,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find medoid-anchored dominant child reference centroid immune to wrong-speaker outliers."""
    arr = np.asarray(cand_idxs, dtype=np.int64)
    if arr.size == 1:
        return Ec_s[arr[0]].copy(), Ec_m[arr[0]].copy()
    sub_s = Ec_s[arr]
    sub_m = Ec_m[arr]
    sim_j = 0.5 * (sub_s @ sub_s.T) + 0.5 * (sub_m @ sub_m.T)
    # Medoid maximizes count of neighbors >= cluster_thresh, tie-broken by mean sim
    nbr_counts = np.sum(sim_j >= cluster_thresh, axis=1)
    mean_sims = np.mean(sim_j, axis=1)
    medoid = int(np.lexsort((-mean_sims, -nbr_counts))[0])
    inliers = np.where(sim_j[medoid] >= cluster_thresh)[0]
    if inliers.size == 0:
        inliers = np.array([medoid], dtype=np.int64)
    ref_s = l2_norm_rows(sub_s[inliers].mean(axis=0))
    ref_m = l2_norm_rows(sub_m[inliers].mean(axis=0))
    return ref_s, ref_m


def select_track_a_enroll_and_test(
    scored_df: pd.DataFrame,
    embs_s: np.ndarray,
    embs_m: np.ndarray,
    mu_s: np.ndarray,
    mu_m: np.ndarray,
    min_enroll_clips: int = 3,
    min_enroll_speech_sec: float = 0.80,
    min_test_speech_sec: float = 0.20,
    max_student_median_age: float = 32.0,
    max_student_male_frac: float = 0.25,
    max_clip_age_long: float = 35.0,
    min_cross_lesson_cen_joint: float = 0.35,
    min_clip_outlier_long: float = 0.15,
    min_clip_outlier_short: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Select clean genuine child cross-lesson enroll & test sets for Track A.

    Design safeguards against evaluation bias:
      - Dominant child reference is medoid-anchored across >=0.8s clean clips so a single
        parent interjection in a 2-clip lesson never cancels out that lesson.
      - Enrollment ranking uses independent MECT centered cosine + duration (NOT soup50).
      - Clip wrong-speaker outlier removal only drops clips where BOTH MECT and soup50
        centered cosines fall below the conservative floor (removing parent/wrong-speaker
        interjections without cherry-picking soup50-favored clips).
      - Enrollment always uses earliest eligible lesson (>=3 clean clips >=0.8s); test clips
        strictly come from DIFFERENT lessons/dates (never same lesson_key or session_id).
    """
    df = scored_df.reset_index(drop=True).copy()
    E_s = l2_norm_rows(embs_s)
    E_m = l2_norm_rows(embs_m)
    mu_s_1d = np.asarray(mu_s, dtype=np.float32).reshape(1, -1)
    mu_m_1d = np.asarray(mu_m, dtype=np.float32).reshape(1, -1)
    Ec_s = l2_norm_rows(E_s - mu_s_1d)
    Ec_m = l2_norm_rows(E_m - mu_m_1d)

    n = len(df)
    clip_status = ["drop"] * n
    clip_reason = [""] * n
    cen_cos_s_col = np.full(n, np.nan, dtype=np.float32)
    cen_cos_m_col = np.full(n, np.nan, dtype=np.float32)

    enroll_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    student_audit: List[Dict[str, Any]] = []
    drop_student_reasons: Counter = Counter()
    drop_clip_reasons: Counter = Counter()

    for sid, grp in df.groupby("student_id", sort=True):
        idxs = grp.index.to_numpy(dtype=np.int64)
        clean_idxs: List[int] = []
        lesson_clean: Dict[str, List[int]] = defaultdict(list)

        for ii in idxs:
            row = df.iloc[ii]
            vsec = float(row["vad_speech_sec"]) if pd.notna(row["vad_speech_sec"]) else 0.0
            age = float(row["pred_age"]) if pd.notna(row["pred_age"]) else float("nan")
            gender = str(row["pred_gender"])

            if not bool(row["valid_emb"]) or vsec < min_test_speech_sec:
                clip_reason[ii] = "vad_empty_or_too_short"
            elif bool(row["is_echo"]):
                clip_reason[ii] = "echo_clip"
            elif bool(row["has_rttm"]) and (not bool(row["is_single_spk_non_ov"])):
                clip_reason[ii] = "multi_speaker_or_overlap"
            elif vsec >= 0.80 and (gender == "male" or (math.isfinite(age) and age > max_clip_age_long)):
                clip_reason[ii] = "clip_adult_or_male"
            elif vsec >= 0.50 and gender == "male":
                clip_reason[ii] = "clip_male"
            else:
                clean_idxs.append(int(ii))
                lesson_clean[str(row["lesson_key"])].append(int(ii))

        long_clean = [ii for ii in clean_idxs if float(df.iloc[ii]["vad_speech_sec"]) >= min_enroll_speech_sec]
        if len(long_clean) < min_enroll_clips or len(lesson_clean) < 2:
            reason = "too_few_clean_lessons_or_clips"
            drop_student_reasons[reason] += 1
            for ii in clean_idxs:
                clip_reason[ii] = reason
            student_audit.append({
                "student_id": sid,
                "kept": False,
                "reason": reason,
                "raw_clips": int(len(idxs)),
                "clean_clips": int(len(clean_idxs)),
                "clean_lessons": int(len(lesson_clean)),
            })
            continue

        # Student-level child check on >=0.8s clean clips
        ages_long = df.iloc[long_clean]["pred_age"].to_numpy(dtype=np.float32)
        ages_long = ages_long[np.isfinite(ages_long)]
        med_age = float(np.median(ages_long)) if ages_long.size > 0 else float("nan")
        male_frac = float(np.mean(df.iloc[long_clean]["pred_gender"].astype(str).to_numpy() == "male"))
        if (not math.isfinite(med_age)) or med_age > max_student_median_age or male_frac >= max_student_male_frac:
            reason = "student_adult_or_male"
            drop_student_reasons[reason] += 1
            for ii in clean_idxs:
                clip_reason[ii] = reason
            student_audit.append({
                "student_id": sid,
                "kept": False,
                "reason": reason,
                "raw_clips": int(len(idxs)),
                "clean_clips": int(len(clean_idxs)),
                "median_age": round(med_age, 2) if math.isfinite(med_age) else None,
                "male_frac": round(male_frac, 4),
            })
            continue

        # Medoid-anchored dominant child reference across >=0.8s clean clips
        ref_s, ref_m = _dominant_student_reference(Ec_s, Ec_m, long_clean, cluster_thresh=0.30)

        # Score every clean clip against dominant student reference
        for ii in clean_idxs:
            cen_cos_s_col[ii] = float(np.dot(Ec_s[ii], ref_s))
            cen_cos_m_col[ii] = float(np.dot(Ec_m[ii], ref_m))

        # Check per-lesson consistency using each lesson's inlier clips (immune to 1 wrong-speaker clip!)
        sorted_lessons = sorted(
            lesson_clean.keys(),
            key=lambda lk: (str(df.iloc[lesson_clean[lk][0]]["date"]), lk),
        )
        consistent_lessons: List[str] = []
        lesson_inlier_sim: Dict[str, float] = {}
        for lk in sorted_lessons:
            l_idxs = lesson_clean[lk]
            inliers = []
            for ii in l_idxs:
                vsec = float(df.iloc[ii]["vad_speech_sec"])
                thr = min_clip_outlier_long if vsec >= 0.50 else min_clip_outlier_short
                if not (float(cen_cos_s_col[ii]) < thr and float(cen_cos_m_col[ii]) < thr):
                    inliers.append(ii)
            if not inliers:
                lesson_inlier_sim[lk] = -1.0
                continue
            ls = l2_norm_rows(Ec_s[inliers].mean(axis=0))
            lm = l2_norm_rows(Ec_m[inliers].mean(axis=0))
            j_sim = 0.5 * float(np.dot(ls, ref_s)) + 0.5 * float(np.dot(lm, ref_m))
            lesson_inlier_sim[lk] = j_sim
            if j_sim >= min_cross_lesson_cen_joint:
                consistent_lessons.append(lk)

        if len(consistent_lessons) < 2:
            reason = "cross_lesson_inconsistent_identity"
            drop_student_reasons[reason] += 1
            for ii in clean_idxs:
                clip_reason[ii] = reason
            student_audit.append({
                "student_id": sid,
                "kept": False,
                "reason": reason,
                "raw_clips": int(len(idxs)),
                "clean_clips": int(len(clean_idxs)),
                "clean_lessons": int(len(sorted_lessons)),
                "consistent_lessons": int(len(consistent_lessons)),
                "lesson_sims": {k: round(v, 4) for k, v in lesson_inlier_sim.items()},
            })
            continue

        cons_set = set(consistent_lessons)
        for lk in sorted_lessons:
            if lk not in cons_set:
                for ii in lesson_clean[lk]:
                    clip_reason[ii] = "inconsistent_lesson"

        # Choose earliest consistent lesson with >=3 clean >=0.8s clips passing MECT gate
        enroll_lesson = None
        enroll_cands: List[int] = []
        for lk in consistent_lessons:
            cands = [
                ii
                for ii in lesson_clean[lk]
                if float(df.iloc[ii]["vad_speech_sec"]) >= min_enroll_speech_sec
                and float(cen_cos_m_col[ii]) >= 0.25
                and float(cen_cos_s_col[ii]) >= 0.20
            ]
            if len(cands) >= min_enroll_clips:
                enroll_lesson = lk
                enroll_cands = cands
                break

        if enroll_lesson is None:
            reason = "no_eligible_enroll_lesson"
            drop_student_reasons[reason] += 1
            for lk in consistent_lessons:
                for ii in lesson_clean[lk]:
                    clip_reason[ii] = reason
            student_audit.append({
                "student_id": sid,
                "kept": False,
                "reason": reason,
                "raw_clips": int(len(idxs)),
                "consistent_lessons": int(len(consistent_lessons)),
            })
            continue

        # Rank enrollment clips by independent MECT consistency + capped duration (zero soup50 bias)
        enroll_cands_sorted = sorted(
            enroll_cands,
            key=lambda ii: (
                -round(float(cen_cos_m_col[ii]), 4),
                -min(float(df.iloc[ii]["vad_speech_sec"]), 6.0),
                str(df.iloc[ii]["clip_id"]),
            ),
        )
        chosen_enroll = enroll_cands_sorted[:min_enroll_clips]
        chosen_enroll_set = set(chosen_enroll)
        enroll_date = str(df.iloc[chosen_enroll[0]]["date"])
        enroll_sessions = {
            str(df.iloc[ii]["session_id"]) for ii in chosen_enroll if str(df.iloc[ii]["session_id"])
        }

        for ii in lesson_clean[enroll_lesson]:
            if ii not in chosen_enroll_set:
                clip_reason[ii] = "same_lesson_as_enroll"

        # Collect test clips from all OTHER consistent lessons (strictly different lesson_key & session_id)
        stu_test_idxs: List[int] = []
        for lk in consistent_lessons:
            if lk == enroll_lesson:
                continue
            for ii in lesson_clean[lk]:
                sess_i = str(df.iloc[ii]["session_id"])
                if sess_i and sess_i in enroll_sessions:
                    clip_reason[ii] = "same_session_as_enroll"
                    continue
                vsec = float(df.iloc[ii]["vad_speech_sec"])
                cs = float(cen_cos_s_col[ii])
                cm = float(cen_cos_m_col[ii])
                thr = min_clip_outlier_long if vsec >= 0.50 else min_clip_outlier_short
                if cs < thr and cm < thr:
                    clip_reason[ii] = "dual_model_wrong_speaker_outlier"
                    continue
                stu_test_idxs.append(ii)

        if not stu_test_idxs:
            reason = "no_clean_cross_lesson_test_clips"
            drop_student_reasons[reason] += 1
            for ii in chosen_enroll:
                clip_reason[ii] = reason
            student_audit.append({
                "student_id": sid,
                "kept": False,
                "reason": reason,
                "raw_clips": int(len(idxs)),
                "consistent_lessons": int(len(consistent_lessons)),
            })
            continue

        for rank, ii in enumerate(chosen_enroll):
            clip_status[ii] = "enroll"
            clip_reason[ii] = ""
            r = df.iloc[ii].to_dict()
            r["split"] = "enroll"
            r["enroll_rank"] = rank
            r["active_dur_sec"] = round(float(r["vad_speech_sec"]), 4)
            r["dur_bin"] = assign_natural_duration_bin(float(r["vad_speech_sec"]))
            r["cen_cos_soup50"] = round(float(cen_cos_s_col[ii]), 4)
            r["cen_cos_mect"] = round(float(cen_cos_m_col[ii]), 4)
            enroll_rows.append(r)

        n_later_date = 0
        n_cross_month = 0
        for ii in stu_test_idxs:
            clip_status[ii] = "test"
            clip_reason[ii] = ""
            r = df.iloc[ii].to_dict()
            tdate = str(r["date"])
            if tdate > enroll_date:
                n_later_date += 1
            if tdate[:6] != enroll_date[:6]:
                n_cross_month += 1
            r["split"] = "test"
            r["enroll_lesson_key"] = enroll_lesson
            r["enroll_date"] = enroll_date
            r["is_later_date"] = bool(tdate > enroll_date)
            r["is_cross_month"] = bool(tdate[:6] != enroll_date[:6])
            r["active_dur_sec"] = round(float(r["vad_speech_sec"]), 4)
            r["dur_bin"] = assign_natural_duration_bin(float(r["vad_speech_sec"]))
            r["cen_cos_soup50"] = round(float(cen_cos_s_col[ii]), 4)
            r["cen_cos_mect"] = round(float(cen_cos_m_col[ii]), 4)
            test_rows.append(r)

        student_audit.append({
            "student_id": sid,
            "kept": True,
            "reason": "",
            "raw_clips": int(len(idxs)),
            "clean_clips": int(len(clean_idxs)),
            "consistent_lessons": int(len(consistent_lessons)),
            "enroll_lesson": enroll_lesson,
            "enroll_date": enroll_date,
            "n_enroll": len(chosen_enroll),
            "n_test": len(stu_test_idxs),
            "n_test_later_date": n_later_date,
            "n_test_cross_month": n_cross_month,
            "median_age": round(med_age, 2),
            "male_frac": round(male_frac, 4),
        })

    for ii in range(n):
        if clip_status[ii] == "drop":
            drop_clip_reasons[clip_reason[ii] or "dropped"] += 1

    df["track_a_status"] = clip_status
    df["track_a_drop_reason"] = clip_reason
    df["cen_cos_soup50"] = cen_cos_s_col
    df["cen_cos_mect"] = cen_cos_m_col

    enroll_df = pd.DataFrame(enroll_rows)
    test_df = pd.DataFrame(test_rows)

    bin_counts = (
        test_df["dur_bin"].value_counts().reindex([b[0] for b in NATURAL_ACTIVE_BINS], fill_value=0).to_dict()
        if len(test_df)
        else {b[0]: 0 for b in NATURAL_ACTIVE_BINS}
    )

    stats = {
        "n_students_input": int(df["student_id"].nunique()) if len(df) else 0,
        "n_students_kept": int(enroll_df["student_id"].nunique()) if len(enroll_df) else 0,
        "n_enroll_clips": int(len(enroll_df)),
        "n_test_clips": int(len(test_df)),
        "n_test_later_date": int(test_df["is_later_date"].sum()) if len(test_df) else 0,
        "n_test_cross_month": int(test_df["is_cross_month"].sum()) if len(test_df) else 0,
        "test_collections": test_df["collection"].value_counts().to_dict() if len(test_df) else {},
        "test_dur_bins": {k: int(v) for k, v in bin_counts.items()},
        "drop_student_reasons": dict(drop_student_reasons),
        "drop_clip_reasons": dict(drop_clip_reasons),
        "student_audit": student_audit,
    }
    return enroll_df, test_df, df, stats


def build_track_b_withinlesson(
    dir_20260910: Path,
    min_enroll_clips: int = 3,
    min_enroll_speech_sec: float = 0.80,
    min_test_speech_sec: float = 0.20,
    exclude_dsp_echo: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build Track B (within-lesson large-N natural VarLen) from 20260910 diarization metadata."""
    df910 = pd.read_csv(dir_20260910 / "audio_uid_map.tsv", sep="\t", dtype=str).fillna("")
    diar_dir = dir_20260910 / DEFAULT_DIAR_20260910_SUBDIR

    rows_raw = df910.to_dict(orient="records")

    def _inspect_910(rec: Dict[str, str]) -> Optional[Dict[str, Any]]:
        uid = str(rec["uid"]).strip()
        stem = Path(rec["filename"]).stem
        wpath = dir_20260910 / rec["relative_wav_path"]
        rttm_p = diar_dir / uid / f"{stem}.rttm"
        st = stat_file_identity(str(wpath))
        if not st["exists"] or not rttm_p.is_file():
            return None
        rinfo = parse_rttm_file(rttm_p)
        if not rinfo["has_rttm"] or rinfo["num_speakers"] != 1 or rinfo["has_overlap"]:
            return None
        act_dur = float(rinfo["total_speech_sec"])
        if act_dur < min_test_speech_sec:
            return None
        try:
            wav = load_mono_16k(str(wpath), target_sr=16000)
            wav_dur = float(wav.size / 16000.0)
            e_lt300, rms_db, is_echo = compute_dsp_echo_features(wav, sr=16000)
        except Exception:
            return None
        return {
            "clip_id": f"20260910:{uid}:{stem}",
            "student_id": uid,
            "uid_audio_index": int(rec.get("uid_audio_index", "0") or 0),
            "collection": "20260910",
            "protocol_type": "within_lesson",
            "session_id": str(rec.get("session", "")).strip(),
            "wav_hex": stem,
            "audio_path": str(wpath),
            "real_path": st["real_path"],
            "st_dev": st["st_dev"],
            "st_ino": st["st_ino"],
            "file_size_bytes": st["file_size_bytes"],
            "audio_duration_sec": round(wav_dur, 4),
            "active_dur_sec": round(act_dur, 4),
            "vad_speech_sec": round(act_dur, 4),
            "vad_intervals_json": json.dumps(rinfo["intervals"], separators=(",", ":")),
            "e_lt300": e_lt300,
            "whole_rms_db": rms_db,
            "is_echo": bool(is_echo),
            "dur_bin": assign_natural_duration_bin(act_dur),
        }

    with ThreadPoolExecutor(max_workers=12) as ex:
        inspected = [r for r in ex.map(_inspect_910, rows_raw) if r is not None]

    n_single_before_echo = len(inspected)
    kept_recs = [r for r in inspected if not r["is_echo"]] if exclude_dsp_echo else inspected
    n_echo_dropped = n_single_before_echo - len(kept_recs)

    by_uid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in kept_recs:
        by_uid[r["student_id"]].append(r)

    enroll_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    n_uids_dropped = 0

    for uid in sorted(by_uid.keys()):
        clips = sorted(by_uid[uid], key=lambda x: (x["uid_audio_index"], x["clip_id"]))
        elig_enroll = [c for c in clips if c["active_dur_sec"] >= min_enroll_speech_sec]
        if len(clips) < min_enroll_clips + 1 or len(elig_enroll) < min_enroll_clips:
            n_uids_dropped += 1
            continue
        mid_enroll = [c for c in elig_enroll if c["active_dur_sec"] < 8.0]
        if len(mid_enroll) >= min_enroll_clips:
            chosen = mid_enroll[:min_enroll_clips]
        else:
            extra = [c for c in elig_enroll if c not in mid_enroll]
            chosen = (mid_enroll + extra)[:min_enroll_clips]
        chosen_ids = {c["clip_id"] for c in chosen}
        for rank, c in enumerate(chosen):
            ec = dict(c)
            ec["split"] = "enroll"
            ec["enroll_rank"] = rank
            enroll_rows.append(ec)
        for c in clips:
            if c["clip_id"] not in chosen_ids:
                tc = dict(c)
                tc["split"] = "test"
                test_rows.append(tc)

    enroll_df = pd.DataFrame(enroll_rows)
    test_df = pd.DataFrame(test_rows)

    bin_counts = (
        test_df["dur_bin"].value_counts().reindex([b[0] for b in NATURAL_ACTIVE_BINS], fill_value=0).to_dict()
        if len(test_df)
        else {b[0]: 0 for b in NATURAL_ACTIVE_BINS}
    )
    n_ge_8 = int((test_df["active_dur_sec"] >= 8.0).sum()) if len(test_df) else 0
    n_ge_16 = int((test_df["active_dur_sec"] >= 16.0).sum()) if len(test_df) else 0

    stats = {
        "protocol_type": "within_lesson",
        "total_20260910_uids_raw": int(df910["uid"].nunique()),
        "single_spk_nonov_clips_before_echo": n_single_before_echo,
        "dsp_echo_dropped": n_echo_dropped,
        "n_uids_kept": int(enroll_df["student_id"].nunique()) if len(enroll_df) else 0,
        "n_uids_dropped_insufficient_clips": n_uids_dropped,
        "n_enroll_clips": int(len(enroll_df)),
        "n_test_clips": int(len(test_df)),
        "n_test_ge_8s": n_ge_8,
        "n_test_ge_16s": n_ge_16,
        "test_dur_bins": {k: int(v) for k, v in bin_counts.items()},
    }
    return enroll_df, test_df, stats


def select_track_c_impostors(
    stage2_df: pd.DataFrame,
    forbidden_uids: Set[str],
    forbidden_paths: Set[str],
    forbidden_inodes: Set[Tuple[int, int]],
    n_parent: int = 500,
    n_echo: int = 500,
    seed: int = 20261215,
    verify_files_exist: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Select diverse, zero-leakage Parent/Adult (500) and Echo (500) impostor pools."""
    rng = np.random.default_rng(seed)

    def _filter_pool(sub: pd.DataFrame, extra_forbidden_uids: Set[str]) -> pd.DataFrame:
        s = sub.copy()
        s["student_id"] = s["student_id"].astype(str).str.strip()
        all_forb_uids = forbidden_uids | extra_forbidden_uids
        mask = ~s["student_id"].isin(all_forb_uids)
        mask &= s["vad_speech_sec"].fillna(0.0).to_numpy(dtype=np.float32) >= 0.50
        mask &= ~s["audio_path"].astype(str).isin(forbidden_paths)
        if "real_path" in s.columns:
            mask &= ~s["real_path"].astype(str).isin(forbidden_paths)
        s = s[mask].copy()
        if forbidden_inodes and "st_dev" in s.columns and "st_ino" in s.columns:
            ino_ok = [
                (int(d), int(i)) not in forbidden_inodes
                for d, i in zip(s["st_dev"].to_numpy(), s["st_ino"].to_numpy())
            ]
            s = s[ino_ok].copy()
        return s.reset_index(drop=True)

    def _diverse_sample(pool: pd.DataFrame, target_n: int, pool_name: str) -> pd.DataFrame:
        uids = sorted(pool["student_id"].unique().tolist())
        rng.shuffle(uids)
        picked_rows: List[Dict[str, Any]] = []
        used_sessions: Set[str] = set()

        by_uid = {u: g for u, g in pool.groupby("student_id", sort=False)}
        for u in uids:
            if len(picked_rows) >= target_n:
                break
            g = by_uid[u]
            idxs = np.arange(len(g))
            rng.shuffle(idxs)
            for idx in idxs:
                rec = g.iloc[int(idx)].to_dict()
                sess = str(rec.get("session_id", "")).strip()
                if sess and sess in used_sessions:
                    continue
                if verify_files_exist and not os.path.isfile(str(rec["audio_path"])):
                    continue
                picked_rows.append(rec)
                if sess:
                    used_sessions.add(sess)
                break

        if len(picked_rows) < target_n:
            rem_idxs = np.arange(len(pool))
            rng.shuffle(rem_idxs)
            picked_paths = {str(r["audio_path"]) for r in picked_rows}
            for idx in rem_idxs:
                if len(picked_rows) >= target_n:
                    break
                rec = pool.iloc[int(idx)].to_dict()
                ap = str(rec["audio_path"])
                sess = str(rec.get("session_id", "")).strip()
                if ap in picked_paths or (sess and sess in used_sessions):
                    continue
                if verify_files_exist and not os.path.isfile(ap):
                    continue
                picked_rows.append(rec)
                picked_paths.add(ap)
                if sess:
                    used_sessions.add(sess)

        if len(picked_rows) < target_n:
            raise RuntimeError(
                f"Track C {pool_name}: requested {target_n} clips but only {len(picked_rows)} eligible!"
            )

        out = pd.DataFrame(picked_rows)
        out["impostor_pool"] = pool_name
        out["active_dur_sec"] = out["vad_speech_sec"].astype(float).round(4)
        out["dur_bin"] = out["active_dur_sec"].map(assign_natural_duration_bin)
        return out

    parent_cand = _filter_pool(
        stage2_df[stage2_df["drop_reason"] == "adult_age_or_male"],
        extra_forbidden_uids=set(),
    )
    parent_df = _diverse_sample(parent_cand, n_parent, "parent")

    parent_uids = set(parent_df["student_id"].astype(str))
    echo_cand = _filter_pool(
        stage2_df[(stage2_df["drop_reason"] == "echo_clip") & (stage2_df["is_echo"].fillna(False))],
        extra_forbidden_uids=parent_uids,
    )
    echo_df = _diverse_sample(echo_cand, n_echo, "echo")

    stats = {
        "parent_candidates_non_train": int(len(parent_cand)),
        "parent_selected": int(len(parent_df)),
        "parent_unique_uids": int(parent_df["student_id"].nunique()),
        "parent_unique_sessions": int(parent_df["session_id"].nunique()),
        "parent_median_age": round(float(parent_df["pred_age"].median()), 2) if "pred_age" in parent_df else None,
        "echo_candidates_non_train": int(len(echo_cand)),
        "echo_selected": int(len(echo_df)),
        "echo_unique_uids": int(echo_df["student_id"].nunique()),
        "echo_unique_sessions": int(echo_df["session_id"].nunique()),
        "echo_median_e_lt300": round(float(echo_df["e_lt300"].median()), 5) if "e_lt300" in echo_df else None,
    }
    return parent_df, echo_df, stats


def load_training_leakage_sets(
    v3_index_dir: Path,
    stage2_scores_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load all training speaker IDs, audio paths, realpaths, and elementary inodes from varlen_v3_index."""
    spk2idx_path = v3_index_dir / "spk2idx.json"
    meta = json.loads(spk2idx_path.read_text(encoding="utf-8"))
    spk2class: Dict[str, int] = meta["spk2class"]

    train_all_spks = set(spk2class.keys())
    train_elem_spks = {k for k in train_all_spks if k.startswith("ELEM_")}
    train_elem_uids = {k[len("ELEM_") :].strip() for k in train_elem_spks}

    pq_path = v3_index_dir / "varlen_index.parquet"
    tbl = pq.read_table(pq_path, columns=["domain_id", "audio_path"])
    all_paths_list = tbl["audio_path"].to_pylist()
    train_all_paths = set(all_paths_list)

    dom_arr = tbl["domain_id"].to_numpy(zero_copy_only=False)
    elem_paths = {p for p, d in zip(all_paths_list, dom_arr) if int(d) == 5}
    train_elem_wav_hexs = {Path(p).stem for p in elem_paths}
    train_elem_realpaths: Set[str] = set()
    train_elem_inodes: Set[Tuple[int, int]] = set()

    if stage2_scores_path is not None and stage2_scores_path.is_file():
        s2 = pd.read_parquet(
            stage2_scores_path,
            columns=["tier", "student_id", "audio_path", "real_path", "st_dev", "st_ino", "wav_hex"],
        )
        c1 = s2[s2["tier"] == "Tier-C1"]
        for d, i in zip(c1["st_dev"].to_numpy(), c1["st_ino"].to_numpy()):
            if int(d) >= 0 and int(i) >= 0:
                train_elem_inodes.add((int(d), int(i)))
        train_elem_realpaths.update(c1["real_path"].dropna().astype(str).tolist())
        train_elem_wav_hexs.update(c1["wav_hex"].dropna().astype(str).tolist())
        train_elem_uids.update(c1["student_id"].dropna().astype(str).str.strip().tolist())
        # Verify any elem_paths not covered by stage2 Tier-C1 via parallel stat (usually 0)
        covered_paths = set(c1["audio_path"].dropna().astype(str).tolist())
        uncovered = sorted(elem_paths - covered_paths)
        if uncovered:
            with ThreadPoolExecutor(max_workers=16) as ex:
                for st in ex.map(stat_file_identity, uncovered):
                    if st["exists"]:
                        train_elem_realpaths.add(st["real_path"])
                        train_elem_inodes.add((st["st_dev"], st["st_ino"]))
    else:
        with ThreadPoolExecutor(max_workers=16) as ex:
            for st in ex.map(stat_file_identity, sorted(elem_paths)):
                if st["exists"]:
                    train_elem_realpaths.add(st["real_path"])
                    train_elem_inodes.add((st["st_dev"], st["st_ino"]))

    return {
        "spk2idx_path": str(spk2idx_path),
        "varlen_index_path": str(pq_path),
        "active_total_speakers": len(train_all_spks),
        "train_elem_speakers_count": len(train_elem_spks),
        "train_total_rows": len(all_paths_list),
        "train_unique_paths": len(train_all_paths),
        "train_elem_paths_count": len(elem_paths),
        "train_elem_inodes_count": len(train_elem_inodes),
        "train_all_spks": train_all_spks,
        "train_elem_uids": train_elem_uids,
        "train_all_paths": train_all_paths,
        "train_elem_realpaths": train_elem_realpaths,
        "train_elem_inodes": train_elem_inodes,
        "train_elem_wav_hexs": train_elem_wav_hexs,
    }


def run_zero_leakage_audit(
    track_tables: Dict[str, pd.DataFrame],
    train_sets: Dict[str, Any],
    verify_stat: bool = True,
) -> Dict[str, Any]:
    """Fail-closed zero-leakage audit across Track A, Track B, and Track C.

    Raises RuntimeError immediately if ANY speaker UID, ELEM_<uid>, audio_path,
    real_path, (st_dev, st_ino) inode, or elementary wav_hex overlaps with training!
    """
    train_all_spks: Set[str] = train_sets["train_all_spks"]
    train_elem_uids: Set[str] = train_sets["train_elem_uids"]
    train_all_paths: Set[str] = train_sets["train_all_paths"]
    train_elem_realpaths: Set[str] = train_sets["train_elem_realpaths"]
    train_elem_inodes: Set[Tuple[int, int]] = train_sets["train_elem_inodes"]
    train_elem_wav_hexs: Set[str] = train_sets["train_elem_wav_hexs"]

    per_track: Dict[str, Any] = {}
    violations: List[str] = []

    for tname, df in track_tables.items():
        if df is None or len(df) == 0:
            per_track[tname] = {"clips": 0, "unique_uids": 0, "passed": True}
            continue

        uids = set(df["student_id"].astype(str).str.strip()) - {""}
        elem_spks = {f"ELEM_{u}" for u in uids}
        paths = set(df["audio_path"].astype(str).str.strip()) - {""}
        realpaths: Set[str] = set()
        inodes: Set[Tuple[int, int]] = set()
        wav_hexs: Set[str] = set()
        missing_files = 0

        rows_list = df.to_dict(orient="records")
        if verify_stat:
            ap_list = [str(r["audio_path"]).strip() for r in rows_list]
            with ThreadPoolExecutor(max_workers=16) as ex:
                stats_list = list(ex.map(stat_file_identity, ap_list))
            for row, st in zip(rows_list, stats_list):
                ap = str(row["audio_path"]).strip()
                hx = str(row.get("wav_hex", "")).strip() or Path(ap).stem
                wav_hexs.add(hx)
                if not st["exists"]:
                    missing_files += 1
                else:
                    realpaths.add(st["real_path"])
                    inodes.add((st["st_dev"], st["st_ino"]))
        else:
            for row in rows_list:
                ap = str(row["audio_path"]).strip()
                rp = str(row.get("real_path", "")).strip()
                hx = str(row.get("wav_hex", "")).strip() or Path(ap).stem
                wav_hexs.add(hx)
                if rp:
                    realpaths.add(rp)
                if "st_dev" in row and "st_ino" in row and int(row["st_dev"]) >= 0 and int(row["st_ino"]) >= 0:
                    inodes.add((int(row["st_dev"]), int(row["st_ino"])))

        ov_uid = sorted(uids & train_elem_uids)
        ov_spk = sorted((uids | elem_spks) & train_all_spks)
        ov_path = sorted(paths & train_all_paths)
        ov_realpath = sorted(realpaths & train_elem_realpaths)
        ov_inode = sorted(inodes & train_elem_inodes)
        ov_hex = sorted(wav_hexs & train_elem_wav_hexs)

        ok = (
            len(ov_uid) == 0
            and len(ov_spk) == 0
            and len(ov_path) == 0
            and len(ov_realpath) == 0
            and len(ov_inode) == 0
            and len(ov_hex) == 0
            and missing_files == 0
        )
        per_track[tname] = {
            "clips": int(len(df)),
            "unique_uids": int(len(uids)),
            "missing_files": int(missing_files),
            "uid_overlap_count": len(ov_uid),
            "spk2class_overlap_count": len(ov_spk),
            "audio_path_overlap_count": len(ov_path),
            "realpath_overlap_count": len(ov_realpath),
            "inode_overlap_count": len(ov_inode),
            "elem_wav_hex_overlap_count": len(ov_hex),
            "passed": ok,
        }
        if not ok:
            violations.append(
                f"{tname}: uid_ov={len(ov_uid)}, spk_ov={len(ov_spk)}, path_ov={len(ov_path)}, "
                f"realpath_ov={len(ov_realpath)}, inode_ov={len(ov_inode)}, hex_ov={len(ov_hex)}, "
                f"missing={missing_files}"
            )

    audit = {
        "generated_at": utc_now_iso(),
        "passed": len(violations) == 0,
        "training_reference": {
            "spk2idx_path": train_sets["spk2idx_path"],
            "varlen_index_path": train_sets["varlen_index_path"],
            "active_total_speakers": int(train_sets["active_total_speakers"]),
            "train_elem_speakers_count": int(train_sets["train_elem_speakers_count"]),
            "train_total_rows": int(train_sets["train_total_rows"]),
            "train_unique_paths": int(train_sets["train_unique_paths"]),
            "train_elem_paths_count": int(train_sets["train_elem_paths_count"]),
            "train_elem_inodes_count": int(train_sets["train_elem_inodes_count"]),
        },
        "tracks": per_track,
        "violations": violations,
    }
    if violations:
        raise RuntimeError(f"ZERO-LEAKAGE AUDIT FAILED (fail-closed): {violations}")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Zero-Leakage Elem-CrossLesson-v1 SV Benchmark")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--elem-v3-dir", type=Path, default=DEFAULT_ELEM_V3_DIR)
    ap.add_argument("--v3-index-dir", type=Path, default=DEFAULT_V3_INDEX_DIR)
    ap.add_argument("--col-20260429", type=Path, default=DEFAULT_COL_20260429)
    ap.add_argument("--col-20260526", type=Path, default=DEFAULT_COL_20260526)
    ap.add_argument("--csv-20260318", type=Path, default=DEFAULT_CSV_20260318)
    ap.add_argument("--dir-20260318-wavs", type=Path, default=DEFAULT_DIR_20260318_WAVS)
    ap.add_argument("--dir-20260910", type=Path, default=DEFAULT_DIR_20260910)
    ap.add_argument("--soup50-ckpt", type=Path, default=DEFAULT_SOUP50_CKPT)
    ap.add_argument("--soup50-cfg", type=Path, default=DEFAULT_SOUP50_CFG)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-parent", type=int, default=500)
    ap.add_argument("--n-echo", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument(
        "--reuse-scored-cache",
        action="store_true",
        help="Reuse existing track_a_all_candidates_scored.parquet + .npz if already computed.",
    )
    args = ap.parse_args()

    t0 = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[build] Start Elem-CrossLesson-v1 build at {utc_now_iso()} -> {out_dir}", flush=True)

    stage2_scores_path = args.elem_v3_dir / "stage2_clip_scores.parquet"
    print("[build] Loading varlen_v3_index zero-leakage reference sets...", flush=True)
    train_sets = load_training_leakage_sets(args.v3_index_dir, stage2_scores_path=stage2_scores_path)
    print(
        f"[build] Loaded training refs: active_spks={train_sets['active_total_speakers']:,}, "
        f"elem_spks={train_sets['train_elem_speakers_count']:,}, "
        f"train_paths={train_sets['train_unique_paths']:,}, "
        f"elem_inodes={train_sets['train_elem_inodes_count']:,}",
        flush=True,
    )

    cache_pq = out_dir / "track_a_all_candidates_scored.parquet"
    cache_npz = out_dir / "track_a_all_candidates_embs.npz"
    if args.reuse_scored_cache and cache_pq.is_file() and cache_npz.is_file():
        print(f"[build] Reusing cached Track A scores from {cache_pq}", flush=True)
        scored_df = pd.read_parquet(cache_pq)
        embs_npz = np.load(str(cache_npz))
        embs_s = embs_npz["soup50"]
        embs_m = embs_npz["mect"]
        raw_a_summary = {"reused_cache": True, "total_raw_candidates": len(scored_df)}
    else:
        cand_df, raw_a_summary = collect_track_a_raw_candidates(
            quarantine_audit_path=args.elem_v3_dir / "stage1_quarantine_audit.json",
            col_20260429=args.col_20260429,
            col_20260526=args.col_20260526,
            csv_20260318=args.csv_20260318,
            dir_20260318_wavs=args.dir_20260318_wavs,
            dir_20260910=args.dir_20260910,
        )
        print(f"[build] Track A raw candidates: {raw_a_summary}", flush=True)
        scored_df, embs_s, embs_m = score_track_a_candidates_gpu(
            cand_df=cand_df,
            elem_v3_dir=args.elem_v3_dir,
            soup50_ckpt=args.soup50_ckpt,
            soup50_cfg=args.soup50_cfg,
            device_str=args.device,
            batch_size=args.batch_size,
        )
        scored_df.to_parquet(cache_pq, index=False)
        np.savez_compressed(cache_npz, soup50=embs_s, mect=embs_m)

    child_mean = np.load(str(args.elem_v3_dir / "elementary_child_mean.npz"))
    mu_s = child_mean["mu_soup50"]
    mu_m = child_mean["mu_mect"]

    track_a_enroll, track_a_test, scored_annotated, track_a_stats = select_track_a_enroll_and_test(
        scored_df=scored_df,
        embs_s=embs_s,
        embs_m=embs_m,
        mu_s=mu_s,
        mu_m=mu_m,
    )
    scored_annotated.to_parquet(cache_pq, index=False)
    print(
        f"[build] Track A kept: students={track_a_stats['n_students_kept']}/{track_a_stats['n_students_input']}, "
        f"enroll={track_a_stats['n_enroll_clips']}, test={track_a_stats['n_test_clips']}, "
        f"bins={track_a_stats['test_dur_bins']}",
        flush=True,
    )

    print("[build] Building Track B (20260910 within-lesson)...", flush=True)
    track_b_enroll, track_b_test, track_b_stats = build_track_b_withinlesson(args.dir_20260910)
    print(
        f"[build] Track B kept: uids={track_b_stats['n_uids_kept']}, "
        f"enroll={track_b_stats['n_enroll_clips']}, test={track_b_stats['n_test_clips']}, "
        f">=8s={track_b_stats['n_test_ge_8s']}, >=16s={track_b_stats['n_test_ge_16s']}",
        flush=True,
    )

    print("[build] Selecting Track C Parent & Echo impostor pools...", flush=True)
    s2_cols = [
        "clip_id",
        "student_id",
        "collection",
        "track",
        "date",
        "lesson",
        "session_id",
        "wav_hex",
        "audio_path",
        "real_path",
        "st_dev",
        "st_ino",
        "audio_duration_sec",
        "e_lt300",
        "whole_rms_db",
        "is_echo",
        "vad_speech_sec",
        "vad_intervals_json",
        "pred_age",
        "p_male",
        "p_child",
        "pred_gender",
        "tier",
        "drop_reason",
    ]
    s2_df = pd.read_parquet(stage2_scores_path, columns=s2_cols)

    track_ab_uids = (
        set(track_a_enroll["student_id"].astype(str))
        | set(track_b_enroll["student_id"].astype(str))
    )
    forbidden_uids = set(train_sets["train_elem_uids"]) | track_ab_uids
    forbidden_paths = set(train_sets["train_all_paths"]) | set(train_sets["train_elem_realpaths"])
    forbidden_inodes = set(train_sets["train_elem_inodes"])

    track_c_parent, track_c_echo, track_c_stats = select_track_c_impostors(
        stage2_df=s2_df,
        forbidden_uids=forbidden_uids,
        forbidden_paths=forbidden_paths,
        forbidden_inodes=forbidden_inodes,
        n_parent=args.n_parent,
        n_echo=args.n_echo,
        seed=args.seed,
        verify_files_exist=True,
    )
    print(f"[build] Track C stats: {track_c_stats}", flush=True)

    print("[build] Running MANDATORY fail-closed zero-leakage audit...", flush=True)
    audit = run_zero_leakage_audit(
        track_tables={
            "track_a_enroll": track_a_enroll,
            "track_a_test": track_a_test,
            "track_b_enroll": track_b_enroll,
            "track_b_test": track_b_test,
            "track_c_parent": track_c_parent,
            "track_c_echo": track_c_echo,
        },
        train_sets=train_sets,
        verify_stat=True,
    )
    audit_path = out_dir / "zero_leakage_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[build] ZERO-LEAKAGE AUDIT PASSED -> {audit_path}", flush=True)

    track_a_enroll.to_parquet(out_dir / "track_a_enroll.parquet", index=False)
    track_a_test.to_parquet(out_dir / "track_a_test.parquet", index=False)
    track_b_enroll.to_parquet(out_dir / "track_b_enroll.parquet", index=False)
    track_b_test.to_parquet(out_dir / "track_b_test.parquet", index=False)
    track_c_parent.to_parquet(out_dir / "track_c_parent.parquet", index=False)
    track_c_echo.to_parquet(out_dir / "track_c_echo.parquet", index=False)

    manifest = {
        "benchmark_name": "Elem-CrossLesson-v1",
        "generated_at": utc_now_iso(),
        "elapsed_sec": round(time.time() - t0, 2),
        "zero_leakage_audit_path": str(audit_path),
        "zero_leakage_passed": True,
        "files": {
            "track_a_enroll": str(out_dir / "track_a_enroll.parquet"),
            "track_a_test": str(out_dir / "track_a_test.parquet"),
            "track_b_enroll": str(out_dir / "track_b_enroll.parquet"),
            "track_b_test": str(out_dir / "track_b_test.parquet"),
            "track_c_parent": str(out_dir / "track_c_parent.parquet"),
            "track_c_echo": str(out_dir / "track_c_echo.parquet"),
            "zero_leakage_audit": str(audit_path),
        },
        "track_a": {
            "name": "elem_crosslesson_track_a",
            "protocol_type": "cross_lesson",
            "raw_collection_summary": raw_a_summary,
            **{k: v for k, v in track_a_stats.items() if k != "student_audit"},
        },
        "track_b": {
            "name": "elem_withinlesson_20260910",
            **track_b_stats,
        },
        "track_c": {
            "name": "elem_3impostor_stress",
            "n_enrolled_students": track_a_stats["n_students_kept"],
            "n_pos_trials": track_a_stats["n_test_clips"],
            "n_child_neg_trials": max(0, (track_a_stats["n_students_kept"] - 1) * track_a_stats["n_test_clips"]),
            "n_parent_neg_trials": track_a_stats["n_students_kept"] * track_c_stats["parent_selected"],
            "n_echo_neg_trials": track_a_stats["n_students_kept"] * track_c_stats["echo_selected"],
            **track_c_stats,
        },
    }
    (out_dir / "benchmark_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "track_a_student_audit.json").write_text(
        json.dumps(track_a_stats["student_audit"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[build] Done in {time.time() - t0:.1f}s -> {out_dir / 'benchmark_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
