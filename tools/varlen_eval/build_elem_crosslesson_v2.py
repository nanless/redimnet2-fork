#!/usr/bin/env python3
"""Build and evaluate Zero-Leakage Elem-CrossLesson-v2 Stress Benchmark (C-P1-3).

Key upgrades over Elem-CrossLesson-v1:
  1. Removes circular `soup50` filtering bias in Track A: medoid anchoring, cross-lesson
     consistency, and wrong-speaker outlier filtering use strictly neutral metadata/VAD/DSP/
     age-gender + non-ReDimNet2 independent MECT embeddings (`mect`), NEVER `soup50`.
  2. Fixes `<0.5s` adult/male filter bypass: applies age & gender filters across ALL clip
     durations down to `0.20s` (including `<0.5s`) and tightens loud-echo filtering.
  3. Enforces strict two-layer zero-leakage against training data:
     - Exact speaker_id / audio_path / real_path / inode disjointness vs `varlen_v3_index`
     - Acoustic cosine zero-leakage (`cos < 0.70` in BOTH independent MECT and soup50 spaces)
       against all 1,530 Tier-C1 training speaker centroids.
  4. Adds 4 missing real-classroom pain tracks:
     - Track D (Overlap): D1 real RTTM-overlapping held-out clips (`rttm_overlap_sec >= 0.15s`)
       + D2 controlled real-speech student + parent mixtures at SIR in {0, +5, +10} dB.
     - Track E (Echo-Mixed Student): Held-out student clips mixed with real tablet/teacher
       echo clips at SIR in {0, +5, +10} dB.
     - Track F (Hard Same-Session / Same-Household Impostor): Adult/parent and echo impostors
       drawn strictly from the SAME student's OWN lessons/sessions (paired against THAT
       student's own enrollment centroid!).
     - Track G (Max Cross-Month Aging + Sub-Second Verified): Longest available inter-lesson
       gap slices (`>=30d`, `>=60d`) + verified natural `<0.5s` (with explicit `low_n_warning`
       if `n_pos < 50`) + high-N (`>=80`) pause-bounded verified `0.35s` sub-second slice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch

REPO_ROOT = Path("/root/code/github_repos/redimnet2-fork")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.varlen_eval.build_elem_crosslesson_benchmark import (
    DEFAULT_OUT_DIR as ELEM_V1_DIR,
    extract_speech_waveform,
    l2_norm_rows,
    load_mono_16k,
    load_training_leakage_sets,
    run_zero_leakage_audit,
)
from tools.varlen_eval.eval_elem_crosslesson import (
    build_enroll_centroids,
    compute_tau_at_tar,
)
from tools.varlen_eval.run_e0_four_tier_eval import DEFAULT_CFG, load_b6_any_checkpoint
from tools.varlen_eval.varlen_benchmark_suite import (
    NATURAL_ACTIVE_BINS,
    assign_natural_duration_bin,
    compute_metrics_with_tau,
    crop_vad_phrase,
)

DEFAULT_V2_OUT_DIR = Path("/root/group-shared/voiceprint/experiments/redimnet2/elem_crosslesson_v2")
DEFAULT_ELEM_V3_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/elementary_classroom_v3")
DEFAULT_RELEASE_DIR = Path("/root/group-shared/voiceprint/models/a800_2gpus/redimnet2_varlen_v32")
OFFICIAL_B6_LM_CKPT = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/official_b6_lm.pt")
ACOUSTIC_LEAK_COS_THRESHOLD = 0.70
LOW_N_POS_THRESHOLD = 50


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_date_yyyymmdd(val: Any) -> Optional[datetime]:
    s = str(val).strip()
    if len(s) >= 8 and s[:8].isdigit():
        try:
            return datetime.strptime(s[:8], "%Y%m%d")
        except ValueError:
            return None
    return None


def compute_gap_days(date_a: Any, date_b: Any) -> Optional[int]:
    da = _parse_date_yyyymmdd(date_a)
    db = _parse_date_yyyymmdd(date_b)
    if da is None or db is None:
        return None
    return int((da - db).days)


def is_loud_or_dsp_echo(row: Dict[str, Any]) -> bool:
    """Tighter echo detector catching both standard DSP echo and loud-echo bypass (e_lt300<0.06)."""
    if bool(row.get("is_echo", False)):
        return True
    e_lt300 = float(row.get("e_lt300", 1.0)) if pd.notna(row.get("e_lt300", np.nan)) else 1.0
    age = float(row.get("pred_age", np.nan)) if pd.notna(row.get("pred_age", np.nan)) else float("nan")
    if e_lt300 < 0.06 and math.isfinite(age) and age > 25.0:
        return True
    return False


def mix_at_sir_db(
    target_wav: np.ndarray,
    interferer_wav: np.ndarray,
    sir_db: float,
    seed: int = 0,
) -> np.ndarray:
    """Deterministically mix target speech and interferer speech at exact active-RMS SIR (dB)."""
    tgt = np.asarray(target_wav, dtype=np.float32).reshape(-1)
    int_w = np.asarray(interferer_wav, dtype=np.float32).reshape(-1)
    n = len(tgt)
    if n == 0 or len(int_w) == 0:
        return np.ascontiguousarray(tgt, dtype=np.float32)

    rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
    if len(int_w) < n:
        reps = int(math.ceil(float(n) / float(len(int_w))))
        int_seg = np.tile(int_w, reps)[:n]
    elif len(int_w) > n:
        off = int(rng.randint(0, len(int_w) - n + 1))
        int_seg = int_w[off : off + n]
    else:
        int_seg = int_w

    tgt_rms = float(np.sqrt(np.mean(tgt.astype(np.float64) ** 2)))
    int_rms = float(np.sqrt(np.mean(int_seg.astype(np.float64) ** 2)))
    if tgt_rms < 1e-8 or int_rms < 1e-8:
        return np.ascontiguousarray(tgt, dtype=np.float32)

    # Target/Interferer RMS ratio = 10^(sir_db / 20)
    desired_int_rms = tgt_rms / float(10.0 ** (float(sir_db) / 20.0))
    scaled_int = int_seg * np.float32(desired_int_rms / int_rms)
    mix = tgt + scaled_int
    peak = float(np.max(np.abs(mix)))
    if peak > 0.98:
        mix = mix * np.float32(0.98 / peak)
    return np.ascontiguousarray(mix, dtype=np.float32)


def _mect_medoid_reference(
    Ec_m: np.ndarray,
    idxs: Sequence[int],
    cluster_thresh: float = 0.45,
) -> np.ndarray:
    """Compute dominant child reference strictly in non-ReDimNet2 MECT space (ZERO soup50 bias!)."""
    arr = np.asarray(list(idxs), dtype=np.int64)
    if arr.size == 1:
        return Ec_m[arr[0]].copy()
    sub_m = Ec_m[arr]
    sim_m = sub_m @ sub_m.T
    nbr_counts = np.sum(sim_m >= cluster_thresh, axis=1)
    mean_sims = np.mean(sim_m, axis=1)
    medoid = int(np.lexsort((-mean_sims, -nbr_counts))[0])
    inliers = np.where(sim_m[medoid] >= cluster_thresh)[0]
    if inliers.size == 0:
        inliers = np.array([medoid], dtype=np.int64)
    return l2_norm_rows(sub_m[inliers].mean(axis=0))


def select_track_a_v2_unbiased(
    scored_df: pd.DataFrame,
    embs_m: np.ndarray,
    mu_m: np.ndarray,
    *,
    quarantined_uids: Optional[Set[str]] = None,
    min_enroll_clips: int = 3,
    min_enroll_speech_sec: float = 0.80,
    min_test_speech_sec: float = 0.20,
    max_student_median_age: float = 28.0,
    max_student_male_frac: float = 0.25,
    max_clip_age_all: float = 32.0,
    min_cross_lesson_cen_mect: float = 0.30,
    min_clip_outlier_long: float = 0.15,
    min_clip_outlier_short: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Select clean genuine child cross-lesson enroll & test sets with ZERO soup50 bias
    and NO <0.5s adult/male filter bypass.

    Notice:
      - `embs_s` (soup50) is NOT EVEN PASSED into this function!
      - Every clip down to `min_test_speech_sec` (0.20s) is filtered for adult/male/echo.
      - Any student in `quarantined_uids` (e.g. acoustic train leak >= 0.70) is strictly excluded.
    """
    df = scored_df.reset_index(drop=True).copy()
    E_m = l2_norm_rows(embs_m)
    mu_m_1d = np.asarray(mu_m, dtype=np.float32).reshape(1, -1)
    Ec_m = l2_norm_rows(E_m - mu_m_1d)
    quarantined = set(quarantined_uids or set())

    enroll_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    drop_student_reasons: Counter = Counter()
    drop_clip_reasons: Counter = Counter()

    for sid_raw, grp in df.groupby("student_id", sort=True):
        sid = str(sid_raw)
        if sid in quarantined:
            drop_student_reasons["acoustic_train_leak_quarantined"] += 1
            continue

        idxs = grp.index.to_numpy(dtype=np.int64)
        clean_idxs: List[int] = []
        lesson_clean: Dict[str, List[int]] = defaultdict(list)

        for ii in idxs:
            row = df.iloc[ii]
            vsec = float(row["vad_speech_sec"]) if pd.notna(row["vad_speech_sec"]) else 0.0
            age = float(row["pred_age"]) if pd.notna(row["pred_age"]) else float("nan")
            gender = str(row["pred_gender"])

            if not bool(row["valid_emb"]) or vsec < min_test_speech_sec:
                drop_clip_reasons["vad_empty_or_too_short"] += 1
            elif is_loud_or_dsp_echo(row.to_dict()):
                drop_clip_reasons["echo_clip"] += 1
            elif bool(row["has_rttm"]) and (not bool(row["is_single_spk_non_ov"])):
                drop_clip_reasons["multi_speaker_or_overlap"] += 1
            # FIXED C-P1-3: apply male & adult age filter to ALL durations including <0.5s!
            elif gender == "male" or (math.isfinite(age) and age > max_clip_age_all):
                drop_clip_reasons["clip_adult_or_male_all_dur"] += 1
            else:
                clean_idxs.append(int(ii))
                lesson_clean[str(row["lesson_key"])].append(int(ii))

        long_clean = [ii for ii in clean_idxs if float(df.iloc[ii]["vad_speech_sec"]) >= min_enroll_speech_sec]
        if len(long_clean) < min_enroll_clips or len(lesson_clean) < 2:
            drop_student_reasons["too_few_clean_lessons_or_clips"] += 1
            continue

        ages_long = [float(df.iloc[ii]["pred_age"]) for ii in long_clean if pd.notna(df.iloc[ii]["pred_age"])]
        med_age = float(np.median(ages_long)) if ages_long else 10.0
        male_frac = float(np.mean([str(df.iloc[ii]["pred_gender"]) == "male" for ii in long_clean]))
        if med_age > max_student_median_age or male_frac > max_student_male_frac:
            drop_student_reasons["student_adult_or_male"] += 1
            continue

        # Dominant child reference strictly in MECT space (NO soup50!)
        ref_m = _mect_medoid_reference(Ec_m, long_clean)

        # Keep lessons consistent with MECT medoid reference
        consistent_lessons: Dict[str, List[int]] = {}
        for lkey, l_idxs in lesson_clean.items():
            l_long = [ii for ii in l_idxs if float(df.iloc[ii]["vad_speech_sec"]) >= 0.50] or l_idxs
            l_cen = l2_norm_rows(Ec_m[l_long].mean(axis=0))
            if float(np.dot(l_cen, ref_m)) >= min_cross_lesson_cen_mect:
                consistent_lessons[lkey] = l_idxs
            else:
                drop_clip_reasons["inconsistent_lesson_mect"] += len(l_idxs)

        if len(consistent_lessons) < 2:
            drop_student_reasons["fewer_than_2_consistent_lessons"] += 1
            continue

        # Select earliest lesson with >= min_enroll_clips clean clips >= min_enroll_speech_sec
        elig_enroll_lessons = []
        for lkey, l_idxs in consistent_lessons.items():
            l_elig = [ii for ii in l_idxs if float(df.iloc[ii]["vad_speech_sec"]) >= min_enroll_speech_sec]
            if len(l_elig) >= min_enroll_clips:
                dates = sorted(str(df.iloc[ii]["date"]) for ii in l_elig)
                elig_enroll_lessons.append((dates[0], lkey, l_elig))

        if not elig_enroll_lessons:
            drop_student_reasons["no_eligible_enroll_lesson"] += 1
            continue
        elig_enroll_lessons.sort(key=lambda x: (x[0], x[1]))
        enroll_date, enroll_lesson, enroll_cand = elig_enroll_lessons[0]

        # Rank enrollment clips purely by MECT similarity to reference + speech duration (zero soup50!)
        enroll_scored = sorted(
            enroll_cand,
            key=lambda ii: (
                float(np.dot(Ec_m[ii], ref_m)) + 0.05 * min(float(df.iloc[ii]["vad_speech_sec"]), 6.0),
                str(df.iloc[ii]["clip_id"]),
            ),
            reverse=True,
        )
        chosen_enroll = enroll_scored[:min_enroll_clips]
        enroll_sessions = {str(df.iloc[ii]["session_id"]) for ii in chosen_enroll}

        stu_test_idxs: List[int] = []
        for lkey, l_idxs in consistent_lessons.items():
            if lkey == enroll_lesson:
                continue
            for ii in l_idxs:
                if str(df.iloc[ii]["session_id"]) in enroll_sessions:
                    continue
                vsec = float(df.iloc[ii]["vad_speech_sec"])
                cm = float(np.dot(Ec_m[ii], ref_m))
                thr = min_clip_outlier_long if vsec >= 0.50 else min_clip_outlier_short
                if cm < thr:
                    drop_clip_reasons["mect_wrong_speaker_outlier"] += 1
                    continue
                stu_test_idxs.append(ii)

        if not stu_test_idxs:
            drop_student_reasons["no_clean_cross_lesson_test_clips"] += 1
            continue

        for rank, ii in enumerate(chosen_enroll):
            r = df.iloc[ii].to_dict()
            r["split"] = "enroll"
            r["enroll_rank"] = rank
            r["active_dur_sec"] = round(float(r["vad_speech_sec"]), 4)
            r["dur_bin"] = assign_natural_duration_bin(float(r["vad_speech_sec"]))
            r["cen_cos_mect_v2"] = round(float(np.dot(Ec_m[ii], ref_m)), 4)
            enroll_rows.append(r)

        for ii in stu_test_idxs:
            r = df.iloc[ii].to_dict()
            tdate = str(r["date"])
            gap = compute_gap_days(tdate, enroll_date)
            r["split"] = "test"
            r["enroll_lesson_key"] = enroll_lesson
            r["enroll_date"] = enroll_date
            r["gap_days"] = gap if gap is not None else 0
            r["abs_gap_days"] = abs(gap) if gap is not None else 0
            r["is_later_date"] = bool(tdate > enroll_date)
            r["is_cross_month"] = bool(tdate[:6] != enroll_date[:6])
            r["active_dur_sec"] = round(float(r["vad_speech_sec"]), 4)
            r["dur_bin"] = assign_natural_duration_bin(float(r["vad_speech_sec"]))
            r["cen_cos_mect_v2"] = round(float(np.dot(Ec_m[ii], ref_m)), 4)
            test_rows.append(r)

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
        "zero_soup50_gating": True,
        "subsec_adult_male_filter_applied": True,
        "test_dur_bins": {k: int(v) for k, v in bin_counts.items()},
        "drop_student_reasons": dict(drop_student_reasons),
        "drop_clip_reasons": dict(drop_clip_reasons),
    }
    return enroll_df, test_df, stats


def audit_acoustic_zero_leak_against_train(
    cand_df: pd.DataFrame,
    cand_embs_m: np.ndarray,
    cand_embs_s: np.ndarray,
    elem_v3_dir: Path = DEFAULT_ELEM_V3_DIR,
    cos_threshold: float = ACOUSTIC_LEAK_COS_THRESHOLD,
) -> Tuple[Set[str], Dict[str, Any]]:
    """Check EVERY eval student centroid against ALL 1,530 Tier-C1 training speaker centroids
    using child-centered cosine (removing the ~0.50-norm shared child-age cone) in BOTH
    independent MECT and soup50 spaces; quarantines any student with centered_cos >= cos_threshold."""
    mu_npz = np.load(elem_v3_dir / "elementary_child_mean.npz")
    mu_m = mu_npz["mu_mect"].astype(np.float32).reshape(-1)
    mu_s = mu_npz["mu_soup50"].astype(np.float32).reshape(-1)

    s2_df = pd.read_parquet(elem_v3_dir / "stage2_clip_scores.parquet", columns=["student_id", "tier", "valid_emb"])
    s2_embs = np.load(elem_v3_dir / "stage2_embeddings.npz")
    train_mask = (s2_df["tier"] == "Tier-C1").to_numpy() & s2_df["valid_emb"].fillna(False).to_numpy()
    train_idx = np.where(train_mask)[0]
    train_sids = s2_df.iloc[train_idx]["student_id"].astype(str).tolist()
    tr_m = l2_norm_rows(s2_embs["mect"][train_idx].astype(np.float32))
    tr_s = l2_norm_rows(s2_embs["soup50"][train_idx].astype(np.float32))

    # Build per-train-speaker centroids (both raw and child-centered)
    tr_by_spk: Dict[str, List[int]] = defaultdict(list)
    for local_i, sid in enumerate(train_sids):
        tr_by_spk[sid].append(local_i)
    tr_spk_list = sorted(tr_by_spk.keys())
    tr_cen_m_raw = l2_norm_rows(np.stack([tr_m[tr_by_spk[s]].mean(axis=0) for s in tr_spk_list], axis=0))
    tr_cen_s_raw = l2_norm_rows(np.stack([tr_s[tr_by_spk[s]].mean(axis=0) for s in tr_spk_list], axis=0))
    tr_cen_m = l2_norm_rows(tr_cen_m_raw - mu_m[None, :])
    tr_cen_s = l2_norm_rows(tr_cen_s_raw - mu_s[None, :])

    # Build per-eval-student centroids from clean >=0.5s non-echo clips
    E_m = l2_norm_rows(cand_embs_m)
    E_s = l2_norm_rows(cand_embs_s)
    quarantined: Set[str] = set()
    per_student = []
    max_kept_m = -1.0
    max_kept_s = -1.0

    for sid_raw, grp in cand_df.groupby("student_id", sort=True):
        sid = str(sid_raw)
        ok = grp[(grp["valid_emb"].fillna(False)) & (~grp["is_echo"].fillna(False)) & (grp["vad_speech_sec"].fillna(0.0) >= 0.50)]
        idxs = ok.index.to_numpy(dtype=np.int64)
        if idxs.size == 0:
            idxs = grp[grp["valid_emb"].fillna(False)].index.to_numpy(dtype=np.int64)
        if idxs.size == 0:
            continue
        cm_raw = l2_norm_rows(E_m[idxs].mean(axis=0)).reshape(-1)
        cs_raw = l2_norm_rows(E_s[idxs].mean(axis=0)).reshape(-1)
        cm = l2_norm_rows((cm_raw - mu_m)[None, :]).reshape(-1)
        cs = l2_norm_rows((cs_raw - mu_s)[None, :]).reshape(-1)
        sims_m = tr_cen_m @ cm
        sims_s = tr_cen_s @ cs
        i_m = int(np.argmax(sims_m))
        i_s = int(np.argmax(sims_s))
        best_m = float(sims_m[i_m])
        best_s = float(sims_s[i_s])
        raw_m_max = float((tr_cen_m_raw @ cm_raw).max())
        raw_s_max = float((tr_cen_s_raw @ cs_raw).max())
        leaked = (best_m >= float(cos_threshold)) or (best_s >= float(cos_threshold))
        if leaked:
            quarantined.add(sid)
        else:
            max_kept_m = max(max_kept_m, best_m)
            max_kept_s = max(max_kept_s, best_s)
        per_student.append({
            "student_id": sid,
            "max_train_centered_cos_mect": round(best_m, 4),
            "nearest_train_spk_mect": tr_spk_list[i_m],
            "max_train_centered_cos_soup50": round(best_s, 4),
            "nearest_train_spk_soup50": tr_spk_list[i_s],
            "max_train_raw_cos_mect": round(raw_m_max, 4),
            "max_train_raw_cos_soup50": round(raw_s_max, 4),
            "quarantined": leaked,
        })

    report = {
        "cos_metric": "child_centered_cosine",
        "cos_threshold": float(cos_threshold),
        "n_train_c1_centroids": len(tr_spk_list),
        "n_eval_students_checked": len(per_student),
        "n_quarantined": len(quarantined),
        "quarantined_uids": sorted(quarantined),
        "max_kept_cos_mect": round(max_kept_m, 4),
        "max_kept_cos_soup50": round(max_kept_s, 4),
        "passed": (max_kept_m < float(cos_threshold)) and (max_kept_s < float(cos_threshold)),
        "per_student": per_student,
    }
    return quarantined, report


def build_tracks_d_e_f_g(
    cand_df: pd.DataFrame,
    enroll_df: pd.DataFrame,
    test_df: pd.DataFrame,
    track_c_parent: pd.DataFrame,
    track_c_echo: pd.DataFrame,
    out_dir: Path,
    embs_m: Optional[np.ndarray] = None,
    mu_m: Optional[np.ndarray] = None,
    seed: int = 20261217,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build Tracks D (Overlap), E (Echo-Mixed), F (Same-Household Impostor), and G (Aging + Sub-Sec)."""
    kept_uids = sorted(enroll_df["student_id"].astype(str).unique().tolist())
    enroll_lesson_by_sid = (
        enroll_df.groupby("student_id")["lesson_key"].first().astype(str).to_dict()
    )
    enroll_date_by_sid = (
        enroll_df.groupby("student_id")["date"].first().astype(str).to_dict()
    )
    enroll_sessions_by_sid: Dict[str, Set[str]] = defaultdict(set)
    for _, r in enroll_df.iterrows():
        enroll_sessions_by_sid[str(r["student_id"])].add(str(r["session_id"]))

    # Pre-index held-out same-student pools from cand_df
    cand_kept = cand_df[cand_df["student_id"].astype(str).isin(set(kept_uids))].copy()

    # ------------------------------------------------------------------
    # Track F: Hard Same-Session / Same-Household Impostors
    # (Adult/Parent & Echo clips from the SAME student's OWN lessons!)
    # ------------------------------------------------------------------
    track_f_rows: List[Dict[str, Any]] = []
    same_parent_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    same_echo_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    # Build independent MECT enrollment reference per student so Track F parent impostors
    # strictly exclude misclassified student clips (require MECT centered cos < 0.25!)
    enroll_cids = set(enroll_df["clip_id"].astype(str))
    mect_en_ref: Dict[str, np.ndarray] = {}
    Ec_m_all: Optional[np.ndarray] = None
    if embs_m is not None and mu_m is not None:
        Ec_m_all = l2_norm_rows(l2_norm_rows(embs_m) - np.asarray(mu_m, dtype=np.float32).reshape(1, -1))
        cid_to_idx = {str(c): i for i, c in enumerate(cand_df["clip_id"])}
        for sid_e, grp_e in enroll_df.groupby("student_id"):
            ii = [cid_to_idx[str(c)] for c in grp_e["clip_id"] if str(c) in cid_to_idx]
            if ii:
                mect_en_ref[str(sid_e)] = l2_norm_rows(Ec_m_all[ii].mean(axis=0)).reshape(-1)

    for row_idx, r in cand_kept.iterrows():
        sid = str(r["student_id"])
        vsec = float(r["vad_speech_sec"]) if pd.notna(r["vad_speech_sec"]) else 0.0
        ap = str(r["audio_path"])
        if not os.path.isfile(ap):
            continue
        is_ech = bool(r["is_echo"])
        el = float(r["e_lt300"]) if pd.notna(r["e_lt300"]) else 1.0
        rdb = float(r["whole_rms_db"]) if pd.notna(r["whole_rms_db"]) else 0.0
        age = float(r["pred_age"]) if pd.notna(r["pred_age"]) else float("nan")
        gender = str(r["pred_gender"])
        if is_ech and vsec >= 0.30 and el < 0.025 and rdb < -28.0 and bool(r.get("is_single_spk_non_ov", True)):
            rec = r.to_dict()
            rec["impostor_type"] = "same_session_echo"
            rec["target_student_id"] = sid
            rec["same_enroll_session"] = str(r["session_id"]) in enroll_sessions_by_sid[sid]
            same_echo_by_sid[sid].append(rec)
        elif (not is_ech) and (gender == "male" or (math.isfinite(age) and age > 30.0)) and vsec >= 0.50:
            if str(r["clip_id"]) in enroll_cids:
                continue
            if Ec_m_all is not None and sid in mect_en_ref:
                if not bool(r.get("valid_emb", False)):
                    continue
                cm_mect = float(np.dot(Ec_m_all[int(row_idx)], mect_en_ref[sid]))
                if cm_mect >= 0.25:
                    continue
            rec = r.to_dict()
            rec["impostor_type"] = "same_household_parent"
            rec["target_student_id"] = sid
            rec["same_enroll_session"] = str(r["session_id"]) in enroll_sessions_by_sid[sid]
            same_parent_by_sid[sid].append(rec)

    # Cap deterministically at up to 12/student per impostor type so no single student dominates
    for sid in kept_uids:
        pars = sorted(same_parent_by_sid[sid], key=lambda x: str(x["clip_id"]))[:12]
        echs = sorted(same_echo_by_sid[sid], key=lambda x: str(x["clip_id"]))[:12]
        track_f_rows.extend(pars)
        track_f_rows.extend(echs)
    track_f_df = pd.DataFrame(track_f_rows)

    # ------------------------------------------------------------------
    # Track D: Overlap Stress (D1 Real RTTM Overlap + D2 Controlled SIR 0/+5/+10 dB)
    # ------------------------------------------------------------------
    track_d_rows: List[Dict[str, Any]] = []
    # D1: Real RTTM-overlapping clips from DIFFERENT lessons of kept students
    for sid in kept_uids:
        sub = cand_kept[
            (cand_kept["student_id"].astype(str) == sid)
            & (cand_kept["has_rttm"].fillna(False))
            & (cand_kept["rttm_overlap_sec"].fillna(0.0) >= 0.15)
            & (cand_kept["vad_speech_sec"].fillna(0.0) >= 0.50)
            & (cand_kept["lesson_key"].astype(str) != enroll_lesson_by_sid[sid])
        ].sort_values("clip_id")
        picked = 0
        for _, r in sub.iterrows():
            if picked >= 8:
                break
            if not os.path.isfile(str(r["audio_path"])):
                continue
            rec = r.to_dict()
            rec["overlap_subtype"] = "real_rttm_overlap"
            rec["sir_db"] = float("nan")
            rec["active_dur_sec"] = round(float(r["vad_speech_sec"]), 4)
            track_d_rows.append(rec)
            picked += 1

    # D2: Controlled real-speech Student + Parent mixtures at SIR = 0, +5, +10 dB
    synth_ov_dir = out_dir / "synth_overlap"
    synth_ov_dir.mkdir(parents=True, exist_ok=True)
    fallback_parents = track_c_parent.to_dict("records")
    rng = np.random.RandomState(seed)

    for sid in kept_uids:
        stu_te = test_df[
            (test_df["student_id"].astype(str) == sid)
            & (test_df["active_dur_sec"] >= 1.0)
            & (test_df["active_dur_sec"] <= 6.0)
        ].sort_values("clip_id")
        if len(stu_te) == 0:
            stu_te = test_df[test_df["student_id"].astype(str) == sid].sort_values("clip_id")
        chosen_clean = stu_te.head(2).to_dict("records")
        par_pool = same_parent_by_sid[sid] if same_parent_by_sid[sid] else fallback_parents
        if not par_pool:
            continue

        for c_idx, clean_rec in enumerate(chosen_clean):
            raw_t = load_mono_16k(str(clean_rec["audio_path"]))
            ivs_t = json.loads(clean_rec["vad_intervals_json"]) if isinstance(clean_rec.get("vad_intervals_json"), str) and clean_rec["vad_intervals_json"].strip() else []
            w_t = extract_speech_waveform(raw_t, ivs_t, sr=16000, max_sec=6.0)
            if len(w_t) < 4000:
                continue
            par_rec = par_pool[c_idx % len(par_pool)]
            raw_p = load_mono_16k(str(par_rec["audio_path"]))
            ivs_p = json.loads(par_rec["vad_intervals_json"]) if isinstance(par_rec.get("vad_intervals_json"), str) and par_rec["vad_intervals_json"].strip() else []
            w_p = extract_speech_waveform(raw_p, ivs_p, sr=16000, max_sec=6.0)
            if len(w_p) < 2000:
                w_p = raw_p
            for sir in (0.0, 5.0, 10.0):
                cid = f"ov_sir{int(sir):+d}_{clean_rec['clip_id']}"
                out_wav = synth_ov_dir / f"{cid}.wav"
                mix_seed = int.from_bytes(hashlib.sha256(cid.encode("utf-8")).digest()[:4], "big")
                if not out_wav.exists():
                    w_mix = mix_at_sir_db(w_t, w_p, sir_db=sir, seed=mix_seed)
                    sf.write(str(out_wav), w_mix, 16000)
                track_d_rows.append({
                    "clip_id": cid,
                    "student_id": sid,
                    "source_clip_id": str(clean_rec["clip_id"]),
                    "interferer_clip_id": str(par_rec["clip_id"]),
                    "interferer_same_household": bool(len(same_parent_by_sid[sid]) > 0),
                    "audio_path": str(out_wav),
                    "vad_intervals_json": "[]",
                    "overlap_subtype": f"synth_sir_{int(sir)}db",
                    "sir_db": float(sir),
                    "active_dur_sec": round(float(len(w_t)) / 16000.0, 4),
                    "date": str(clean_rec["date"]),
                    "lesson_key": str(clean_rec["lesson_key"]),
                })
    track_d_df = pd.DataFrame(track_d_rows)

    # ------------------------------------------------------------------
    # Track E: Echo-Mixed Student Speech (SIR = 0, +5, +10 dB)
    # ------------------------------------------------------------------
    synth_ech_dir = out_dir / "synth_echo_mix"
    synth_ech_dir.mkdir(parents=True, exist_ok=True)
    fallback_echos = track_c_echo.to_dict("records")
    track_e_rows: List[Dict[str, Any]] = []

    for sid in kept_uids:
        stu_te = test_df[
            (test_df["student_id"].astype(str) == sid)
            & (test_df["active_dur_sec"] >= 1.0)
            & (test_df["active_dur_sec"] <= 6.0)
        ].sort_values("clip_id")
        if len(stu_te) == 0:
            stu_te = test_df[test_df["student_id"].astype(str) == sid].sort_values("clip_id")
        chosen_clean = stu_te.head(2).to_dict("records")
        ech_pool = same_echo_by_sid[sid] if same_echo_by_sid[sid] else fallback_echos
        if not ech_pool:
            continue

        for c_idx, clean_rec in enumerate(chosen_clean):
            raw_t = load_mono_16k(str(clean_rec["audio_path"]))
            ivs_t = json.loads(clean_rec["vad_intervals_json"]) if isinstance(clean_rec.get("vad_intervals_json"), str) and clean_rec["vad_intervals_json"].strip() else []
            w_t = extract_speech_waveform(raw_t, ivs_t, sr=16000, max_sec=6.0)
            if len(w_t) < 4000:
                continue
            ech_rec = ech_pool[c_idx % len(ech_pool)]
            raw_e = load_mono_16k(str(ech_rec["audio_path"]))
            if len(raw_e) < 2000:
                continue
            for sir in (0.0, 5.0, 10.0):
                cid = f"echmix_sir{int(sir):+d}_{clean_rec['clip_id']}"
                out_wav = synth_ech_dir / f"{cid}.wav"
                mix_seed = int.from_bytes(hashlib.sha256(cid.encode("utf-8")).digest()[:4], "big")
                if not out_wav.exists():
                    w_mix = mix_at_sir_db(w_t, raw_e, sir_db=sir, seed=mix_seed)
                    sf.write(str(out_wav), w_mix, 16000)
                track_e_rows.append({
                    "clip_id": cid,
                    "student_id": sid,
                    "source_clip_id": str(clean_rec["clip_id"]),
                    "echo_clip_id": str(ech_rec["clip_id"]),
                    "echo_same_session": bool(len(same_echo_by_sid[sid]) > 0),
                    "audio_path": str(out_wav),
                    "vad_intervals_json": "[]",
                    "echo_mix_subtype": f"echo_sir_{int(sir)}db",
                    "sir_db": float(sir),
                    "active_dur_sec": round(float(len(w_t)) / 16000.0, 4),
                    "date": str(clean_rec["date"]),
                    "lesson_key": str(clean_rec["lesson_key"]),
                })
    track_e_df = pd.DataFrame(track_e_rows)

    # ------------------------------------------------------------------
    # Track G: Max Cross-Month Aging + Verified Sub-Second (<0.5s)
    # ------------------------------------------------------------------
    track_g_rows: List[Dict[str, Any]] = []
    # G1: Aging >= 30d and >= 60d from clean Track A v2 test clips
    for _, r in test_df.iterrows():
        ag = int(r["abs_gap_days"])
        if ag >= 30:
            rec = r.to_dict()
            rec["track_g_slice"] = "aging_ge60d" if ag >= 60 else "aging_30_59d"
            track_g_rows.append(rec)

    # G2: Natural verified <0.5s clips from clean Track A v2 test clips (fixed adult/male filter!)
    nat_lt05 = test_df[test_df["active_dur_sec"] < 0.50]
    for _, r in nat_lt05.iterrows():
        rec = r.to_dict()
        rec["track_g_slice"] = "subsec_verified_natural"
        track_g_rows.append(rec)

    # G3: High-N (>=80) pause-bounded verified 0.35s cross-lesson crops so sub-second has n_pos >= 50
    synth_sub_dir = out_dir / "verified_subsec_035s"
    synth_sub_dir.mkdir(parents=True, exist_ok=True)
    for sid in kept_uids:
        stu_te = test_df[
            (test_df["student_id"].astype(str) == sid) & (test_df["active_dur_sec"] >= 0.80)
        ].sort_values("clip_id").head(3)
        for _, r in stu_te.iterrows():
            cid = f"sub035_{r['clip_id']}"
            out_wav = synth_sub_dir / f"{cid}.wav"
            if not out_wav.exists():
                raw_t = load_mono_16k(str(r["audio_path"]))
                ivs_t = json.loads(r["vad_intervals_json"]) if isinstance(r.get("vad_intervals_json"), str) and r["vad_intervals_json"].strip() else []
                w_t = extract_speech_waveform(raw_t, ivs_t, sr=16000, max_sec=6.0)
                w_sub = crop_vad_phrase(w_t, target_sec=0.35, sr=16000)
                sf.write(str(out_wav), w_sub, 16000)
            dur_sub = float(sf.info(str(out_wav)).duration)
            track_g_rows.append({
                "clip_id": cid,
                "student_id": sid,
                "source_clip_id": str(r["clip_id"]),
                "audio_path": str(out_wav),
                "vad_intervals_json": "[]",
                "active_dur_sec": round(dur_sub, 4),
                "abs_gap_days": int(r["abs_gap_days"]),
                "date": str(r["date"]),
                "lesson_key": str(r["lesson_key"]),
                "track_g_slice": "subsec_verified_035s_phrase",
            })
    track_g_df = pd.DataFrame(track_g_rows)

    stats = {
        "track_d_overlap": {
            "total_clips": int(len(track_d_df)),
            "by_subtype": track_d_df["overlap_subtype"].value_counts().to_dict() if len(track_d_df) else {},
        },
        "track_e_echo_mixed": {
            "total_clips": int(len(track_e_df)),
            "by_subtype": track_e_df["echo_mix_subtype"].value_counts().to_dict() if len(track_e_df) else {},
        },
        "track_f_same_household_impostor": {
            "total_clips": int(len(track_f_df)),
            "by_type": track_f_df["impostor_type"].value_counts().to_dict() if len(track_f_df) else {},
            "unique_target_students": int(track_f_df["target_student_id"].nunique()) if len(track_f_df) else 0,
        },
        "track_g_aging_and_subsec": {
            "total_clips": int(len(track_g_df)),
            "by_slice": track_g_df["track_g_slice"].value_counts().to_dict() if len(track_g_df) else {},
            "max_gap_days": int(test_df["abs_gap_days"].max()) if len(test_df) else 0,
            "median_gap_days": float(test_df["abs_gap_days"].median()) if len(test_df) else 0.0,
            "natural_subsec_n": int(len(nat_lt05)),
            "natural_subsec_low_n_warning": bool(len(nat_lt05) < LOW_N_POS_THRESHOLD),
        },
    }
    return track_d_df, track_e_df, track_f_df, track_g_df, stats


@torch.no_grad()
def evaluate_v2_checkpoints(
    out_dir: Path,
    ckpt_specs: Sequence[Tuple[str, Path]],
    device: torch.device,
    eval_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run fast GPU evaluation across ALL Elem-CrossLesson-v2 tracks (A, C, D, E, F, G)."""
    ta_en = pd.read_parquet(out_dir / "track_a_enroll.parquet")
    ta_te = pd.read_parquet(out_dir / "track_a_test.parquet")
    tc_par = pd.read_parquet(out_dir / "track_c_parent.parquet")
    tc_ech = pd.read_parquet(out_dir / "track_c_echo.parquet")
    td_ov = pd.read_parquet(out_dir / "track_d_overlap.parquet")
    te_ec = pd.read_parquet(out_dir / "track_e_echo_mixed.parquet")
    tf_hh = pd.read_parquet(out_dir / "track_f_same_household_impostor.parquet")
    tg_ag = pd.read_parquet(out_dir / "track_g_aging_and_subsec.parquet")

    # Collect unique wavs across all tracks once
    clip_recs: Dict[str, Tuple[str, str]] = {}
    for df_p in (ta_en, ta_te, tc_par, tc_ech, td_ov, te_ec, tf_hh, tg_ag):
        if len(df_p) == 0:
            continue
        for _, r in df_p.iterrows():
            cid = str(r["clip_id"])
            if cid not in clip_recs:
                clip_recs[cid] = (str(r["audio_path"]), str(r.get("vad_intervals_json", "[]") or "[]"))

    wav_cache: List[Tuple[str, np.ndarray]] = []
    for cid, (ap, ivs_s) in sorted(clip_recs.items()):
        w = load_mono_16k(ap, target_sr=16000)
        ivs = json.loads(ivs_s) if ivs_s.strip() and ivs_s.strip() != "[]" else []
        if ivs:
            w = extract_speech_waveform(w, ivs, sr=16000, max_sec=16.0)
        elif len(w) > 16 * 16000:
            w = w[: 16 * 16000]
        if len(w) < 400:
            w = np.pad(w, (0, 400 - len(w)))
        wav_cache.append((cid, np.ascontiguousarray(w, dtype=np.float32)))

    print(f"[v2-eval] Loaded {len(wav_cache)} unique clips across Tracks A/C/D/E/F/G", flush=True)

    results: Dict[str, Any] = {
        "benchmark_name": "Elem-CrossLesson-v2",
        "generated_at_utc": utc_now_iso(),
        "models": {},
    }

    for name, ckpt_path in ckpt_specs:
        tm0 = time.time()
        model = load_b6_any_checkpoint(ckpt_path, DEFAULT_CFG, device)
        embs: Dict[str, np.ndarray] = {}
        # Group by exact length for fast zero-pad-free batching
        by_len: Dict[int, List[Tuple[str, np.ndarray]]] = defaultdict(list)
        for cid, w in wav_cache:
            by_len[len(w)].append((cid, w))
        for L, grp in by_len.items():
            bs = max(1, min(16, int(24.0 / max(float(L) / 16000.0, 0.5))))
            for i in range(0, len(grp), bs):
                ch = grp[i : i + bs]
                x = torch.from_numpy(np.stack([c[1] for c in ch], axis=0)).to(device)
                e = model(x).float().cpu().numpy()
                e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
                for (cid, _), vec in zip(ch, e):
                    embs[cid] = vec.astype(np.float32)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        spks_a, mat_a = build_enroll_centroids(ta_en, embs)
        spk_to_row = {s: i for i, s in enumerate(spks_a)}

        def _score_cartesian_df(df_sub: pd.DataFrame) -> Dict[str, Any]:
            rows = [r for _, r in df_sub.iterrows() if str(r["clip_id"]) in embs]
            if not rows:
                return {"n_pos": 0, "n_neg": 0, "eer_pct": float("nan"), "low_n_warning": True}
            T = l2_norm_rows(np.stack([embs[str(r["clip_id"])] for r in rows], axis=0))
            S = (mat_a @ T.T).astype(np.float64)
            Y = np.zeros(S.shape, dtype=np.int32)
            for j, r in enumerate(rows):
                ri = spk_to_row.get(str(r["student_id"]))
                if ri is not None:
                    Y[ri, j] = 1
            n_pos = int(Y.sum())
            n_neg = int(Y.size - n_pos)
            m = compute_metrics_with_tau(Y.ravel(), S.ravel())
            return {
                "n_pos": n_pos,
                "n_neg": n_neg,
                "low_n_warning": bool(n_pos < LOW_N_POS_THRESHOLD),
                "eer_pct": round(float(m["eer"]), 2),
                "minDCF05": round(float(m["minDCF05"]), 4),
                "far_at_tar95_pct": round(float(m["far_at_tar95"]), 2),
                "frr_at_far1_pct": round(float(m["frr_at_far1"]), 2),
                "pos_scores": S[Y == 1],
                "neg_scores": S[Y == 0],
            }

        # Track A
        res_a = _score_cartesian_df(ta_te)
        tau95, tar95 = compute_tau_at_tar(res_a["pos_scores"], target_tar=0.95)
        child_far95 = round(float(np.mean(res_a["neg_scores"] >= tau95) * 100.0), 2)

        # Track C (cross-student parent & echo at global Track A tau@95)
        par_T = l2_norm_rows(np.stack([embs[str(c)] for c in tc_par["clip_id"] if str(c) in embs], axis=0))
        ech_T = l2_norm_rows(np.stack([embs[str(c)] for c in tc_ech["clip_id"] if str(c) in embs], axis=0))
        par_far95 = round(float(np.mean((mat_a @ par_T.T).ravel() >= tau95) * 100.0), 2)
        ech_far95 = round(float(np.mean((mat_a @ ech_T.T).ravel() >= tau95) * 100.0), 2)

        # Track D (Overlap by subtype)
        res_d: Dict[str, Any] = {}
        for sub_name, sub_df in td_ov.groupby("overlap_subtype", sort=True):
            md = _score_cartesian_df(sub_df)
            md.pop("pos_scores", None)
            md.pop("neg_scores", None)
            res_d[str(sub_name)] = md

        # Track E (Echo-mixed student by SIR)
        res_e: Dict[str, Any] = {}
        for sub_name, sub_df in te_ec.groupby("echo_mix_subtype", sort=True):
            me = _score_cartesian_df(sub_df)
            me.pop("pos_scores", None)
            me.pop("neg_scores", None)
            res_e[str(sub_name)] = me

        # Track F (Hard Same-Session / Same-Household Impostor paired DIRECTLY against THAT student's enrollment!)
        res_f: Dict[str, Any] = {}
        for imp_type, sub_df in tf_hh.groupby("impostor_type", sort=True):
            hh_scores = []
            for _, r in sub_df.iterrows():
                sid = str(r["target_student_id"])
                cid = str(r["clip_id"])
                if sid in spk_to_row and cid in embs:
                    hh_scores.append(float(np.dot(mat_a[spk_to_row[sid]], embs[cid])))
            arr_hh = np.asarray(hh_scores, dtype=np.float64)
            # Also compute EER vs Track A positive scores
            y_hh = np.concatenate([np.ones(len(res_a["pos_scores"]), dtype=np.int32), np.zeros(len(arr_hh), dtype=np.int32)])
            s_hh = np.concatenate([res_a["pos_scores"], arr_hh])
            m_hh = compute_metrics_with_tau(y_hh, s_hh)
            res_f[str(imp_type)] = {
                "n_impostor_trials": int(len(arr_hh)),
                "far_at_global_tar95_pct": round(float(np.mean(arr_hh >= tau95) * 100.0), 2) if arr_hh.size else float("nan"),
                "eer_vs_track_a_pos_pct": round(float(m_hh["eer"]), 2),
                "mean_impostor_cos": round(float(np.mean(arr_hh)), 4) if arr_hh.size else float("nan"),
                "p95_impostor_cos": round(float(np.percentile(arr_hh, 95)), 4) if arr_hh.size else float("nan"),
            }

        # Track G (Aging & Sub-Second)
        res_g: Dict[str, Any] = {}
        for sl_name, sub_df in tg_ag.groupby("track_g_slice", sort=True):
            mg = _score_cartesian_df(sub_df)
            mg.pop("pos_scores", None)
            mg.pop("neg_scores", None)
            res_g[str(sl_name)] = mg

        res_a_clean = {k: v for k, v in res_a.items() if k not in ("pos_scores", "neg_scores")}
        results["models"][name] = {
            "ckpt_path": str(ckpt_path),
            "elapsed_sec": round(time.time() - tm0, 2),
            "track_a_unbiased": res_a_clean,
            "track_c_cross_household_far95": {
                "tau_global_tar95": round(float(tau95), 5),
                "child_far95_pct": child_far95,
                "parent_far95_pct": par_far95,
                "echo_far95_pct": ech_far95,
            },
            "track_d_overlap": res_d,
            "track_e_echo_mixed": res_e,
            "track_f_same_household": res_f,
            "track_g_aging_subsec": res_g,
        }
        print(
            f"[v2-eval] {name} ({time.time()-tm0:.1f}s): "
            f"TrackA={res_a_clean['eer_pct']:.2f}% | "
            f"D_real_ov={res_d.get('real_rttm_overlap', {}).get('eer_pct', float('nan')):.2f}% "
            f"D_sir0={res_d.get('synth_sir_0db', {}).get('eer_pct', float('nan')):.2f}% | "
            f"E_ech0={res_e.get('echo_sir_0db', {}).get('eer_pct', float('nan')):.2f}% | "
            f"F_sameHH_ParFAR95={res_f.get('same_household_parent', {}).get('far_at_global_tar95_pct', float('nan')):.2f}% "
            f"F_sameHH_EchFAR95={res_f.get('same_session_echo', {}).get('far_at_global_tar95_pct', float('nan')):.2f}% | "
            f"G_ge60d={res_g.get('aging_ge60d', {}).get('eer_pct', float('nan')):.2f}% "
            f"G_sub035={res_g.get('subsec_verified_035s_phrase', {}).get('eer_pct', float('nan')):.2f}%",
            flush=True,
        )

    rep_path = eval_out if eval_out is not None else (out_dir / "elem_crosslesson_v2_baseline_eval.json")
    rep_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v2-eval] Saved baseline results -> {rep_path}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & evaluate Zero-Leakage Elem-CrossLesson-v2 Stress Benchmark.")
    ap.add_argument("--v1-dir", type=Path, default=ELEM_V1_DIR)
    ap.add_argument("--elem-v3-dir", type=Path, default=DEFAULT_ELEM_V3_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_V2_OUT_DIR)
    ap.add_argument("--acoustic-cos-thresh", type=float, default=ACOUSTIC_LEAK_COS_THRESHOLD)
    ap.add_argument("--run-baseline-eval", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="Skip rebuild and run baseline eval on existing out-dir")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--eval-ckpts", nargs="*", default=None, help="Optional name=path checkpoints for --eval-only")
    ap.add_argument("--eval-out", type=Path, default=None, help="Optional JSON output path for --eval-only")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        if args.eval_ckpts:
            ckpts = []
            for spec in args.eval_ckpts:
                name, path_s = spec.split("=", 1)
                ckpts.append((name.strip(), Path(path_s.strip())))
            evaluate_v2_checkpoints(out_dir, ckpts, device=device, eval_out=args.eval_out)
            return
        ckpts = [
            ("v32_soup_55_30_e1_15_s2", DEFAULT_RELEASE_DIR / "v32_soup_55_30_e1_15_s2.pt"),
            ("v32_ep3", DEFAULT_RELEASE_DIR / "v32_ep3.pt"),
            ("official_b6_lm", OFFICIAL_B6_LM_CKPT),
        ]
        ckpts = [(n, cp) for n, cp in ckpts if cp.exists()]
        evaluate_v2_checkpoints(out_dir, ckpts, device=device)
        return

    print("[v2] Loading held-out eval candidates and independent MECT embeddings...", flush=True)
    cand_df = pd.read_parquet(args.v1_dir / "track_a_all_candidates_scored.parquet")
    embs_npz = np.load(args.v1_dir / "track_a_all_candidates_embs.npz")
    embs_m = embs_npz["mect"].astype(np.float32)
    embs_s = embs_npz["soup50"].astype(np.float32)
    child_mean = np.load(args.elem_v3_dir / "elementary_child_mean.npz")
    mu_m = child_mean["mu_mect"].astype(np.float32)

    # 1. Strict Acoustic Zero-Leak Audit (< 0.70 against ALL 1,530 Tier-C1 training speaker centroids)
    print(f"[v2] Running acoustic zero-leak audit (cos < {args.acoustic_cos_thresh}) vs 1,530 Tier-C1 train centroids...", flush=True)
    quarantined_uids, acoustic_audit = audit_acoustic_zero_leak_against_train(
        cand_df, embs_m, embs_s, elem_v3_dir=args.elem_v3_dir, cos_threshold=args.acoustic_cos_thresh
    )
    print(
        f"  Acoustic audit: checked={acoustic_audit['n_eval_students_checked']}, "
        f"quarantined={acoustic_audit['n_quarantined']}, "
        f"max_kept_mect={acoustic_audit['max_kept_cos_mect']:.4f}, "
        f"max_kept_soup50={acoustic_audit['max_kept_cos_soup50']:.4f}, passed={acoustic_audit['passed']}",
        flush=True,
    )

    # 2. Unbiased Track A (ZERO soup50 gating, fixed <0.5s adult/male filter)
    ta_en, ta_te, ta_stats = select_track_a_v2_unbiased(
        cand_df, embs_m, mu_m, quarantined_uids=quarantined_uids
    )
    print(
        f"[v2] Track A unbiased: {ta_stats['n_students_kept']} students, "
        f"{ta_stats['n_enroll_clips']} enroll, {ta_stats['n_test_clips']} test, bins={ta_stats['test_dur_bins']}",
        flush=True,
    )

    # 3. Carry over zero-leak Track B & Track C (filtering out any quarantined UIDs just in case)
    tb_en = pd.read_parquet(args.v1_dir / "track_b_enroll.parquet")
    tb_te = pd.read_parquet(args.v1_dir / "track_b_test.parquet")
    tc_par = pd.read_parquet(args.v1_dir / "track_c_parent.parquet")
    tc_ech = pd.read_parquet(args.v1_dir / "track_c_echo.parquet")
    if quarantined_uids:
        tb_en = tb_en[~tb_en["student_id"].astype(str).isin(quarantined_uids)].reset_index(drop=True)
        tb_te = tb_te[~tb_te["student_id"].astype(str).isin(quarantined_uids)].reset_index(drop=True)
        tc_par = tc_par[~tc_par["student_id"].astype(str).isin(quarantined_uids)].reset_index(drop=True)
        tc_ech = tc_ech[~tc_ech["student_id"].astype(str).isin(quarantined_uids)].reset_index(drop=True)

    # 4. Build Tracks D, E, F, G
    print("[v2] Building Tracks D (Overlap), E (Echo-Mixed), F (Same-Household), G (Aging+SubSec)...", flush=True)
    td_ov, te_ec, tf_hh, tg_ag, defg_stats = build_tracks_d_e_f_g(
        cand_df, ta_en, ta_te, tc_par, tc_ech, out_dir=out_dir, embs_m=embs_m, mu_m=mu_m
    )

    # 5. Strict ID / Path / Inode Zero-Leakage Audit vs varlen_v3_index
    print("[v2] Running ID/path/inode zero-leakage audit vs varlen_v3_index...", flush=True)
    train_sets = load_training_leakage_sets(Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index"))
    id_audit = run_zero_leakage_audit(
        {
            "track_a_enroll": ta_en,
            "track_a_test": ta_te,
            "track_b_enroll": tb_en,
            "track_b_test": tb_te,
            "track_c_parent": tc_par,
            "track_c_echo": tc_ech,
            "track_f_same_household": tf_hh,
        },
        train_sets,
    )
    assert id_audit["passed"], f"ID/path zero-leakage audit FAILED: {id_audit}"
    assert acoustic_audit["passed"], f"Acoustic zero-leakage audit FAILED: {acoustic_audit}"

    # Save all Parquets & manifests
    ta_en.to_parquet(out_dir / "track_a_enroll.parquet", index=False)
    ta_te.to_parquet(out_dir / "track_a_test.parquet", index=False)
    tb_en.to_parquet(out_dir / "track_b_enroll.parquet", index=False)
    tb_te.to_parquet(out_dir / "track_b_test.parquet", index=False)
    tc_par.to_parquet(out_dir / "track_c_parent.parquet", index=False)
    tc_ech.to_parquet(out_dir / "track_c_echo.parquet", index=False)
    td_ov.to_parquet(out_dir / "track_d_overlap.parquet", index=False)
    te_ec.to_parquet(out_dir / "track_e_echo_mixed.parquet", index=False)
    tf_hh.to_parquet(out_dir / "track_f_same_household_impostor.parquet", index=False)
    tg_ag.to_parquet(out_dir / "track_g_aging_and_subsec.parquet", index=False)

    full_audit = {
        "generated_at_utc": utc_now_iso(),
        "passed": bool(id_audit["passed"] and acoustic_audit["passed"]),
        "id_path_inode_audit": id_audit,
        "acoustic_train_cos_audit": acoustic_audit,
    }
    (out_dir / "zero_leakage_audit_v2.json").write_text(json.dumps(full_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "benchmark_name": "Elem-CrossLesson-v2",
        "generated_at_utc": utc_now_iso(),
        "out_dir": str(out_dir),
        "zero_leakage_passed": True,
        "zero_soup50_gating": True,
        "acoustic_leak_threshold": float(args.acoustic_cos_thresh),
        "max_kept_train_cos_mect": acoustic_audit["max_kept_cos_mect"],
        "max_kept_train_cos_soup50": acoustic_audit["max_kept_cos_soup50"],
        "track_a": ta_stats,
        **defg_stats,
        "build_elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "benchmark_manifest_v2.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v2] Saved Elem-CrossLesson-v2 manifest -> {out_dir / 'benchmark_manifest_v2.json'} ({manifest['build_elapsed_sec']:.1f}s)", flush=True)

    if args.run_baseline_eval:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        ckpts = [
            ("v32_soup_55_30_e1_15_s2", DEFAULT_RELEASE_DIR / "v32_soup_55_30_e1_15_s2.pt"),
            ("v32_ep3", DEFAULT_RELEASE_DIR / "v32_ep3.pt"),
        ]
        # Locate official_b6_lm checkpoint cleanly
        for cand_off in (
            OFFICIAL_B6_LM_CKPT,
            Path("/root/group-shared/voiceprint/models/a800_2gpus/redimnet2/b6-vb2-ptn-lm.pt"),
            Path("/root/group-shared/voiceprint/models/a800_2gpus/redimnet2/b6_lm.pt"),
        ):
            if cand_off.exists():
                ckpts.append(("official_b6_lm", cand_off))
                break
        evaluate_v2_checkpoints(out_dir, ckpts, device=device)


if __name__ == "__main__":
    main()
