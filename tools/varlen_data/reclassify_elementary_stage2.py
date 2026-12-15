#!/usr/bin/env python3
"""Zero-GPU-cost centered reclassification of Stage-2 elementary classroom scores."""
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/root/group-shared/voiceprint/artifacts/redimnet2/elementary_classroom_v3"),
    )
    ap.add_argument("--eval-cen-joint-thresh", type=float, default=0.58)
    ap.add_argument("--c1-min-pair-cen-joint", type=float, default=0.45)
    ap.add_argument("--c1-max-median-age", type=float, default=32.0)
    ap.add_argument("--c2-max-median-age", type=float, default=24.0)
    ap.add_argument("--max-male-frac", type=float, default=0.25)
    ap.add_argument("--min-kept-clips", type=int, default=4)
    ap.add_argument("--c2-min-dom-ratio", type=float, default=0.70)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = args.out_dir
    df = pd.read_parquet(out_dir / "stage2_clip_scores.parquet")
    embs = np.load(out_dir / "stage2_embeddings.npz")
    ev = np.load(out_dir / "eval_centroids.npz")
    ev_meta = json.loads((out_dir / "eval_centroids_meta.json").read_text(encoding="utf-8"))

    E_s = l2_norm_rows(embs["soup50"].astype(np.float32))
    E_m = l2_norm_rows(embs["mect"].astype(np.float32))
    EV_s = l2_norm_rows(ev["soup50"].astype(np.float32))
    EV_m = l2_norm_rows(ev["mect"].astype(np.float32))
    eval_sets: List[str] = ev_meta["eval_sets"]
    eval_spks: List[str] = ev_meta["eval_spks"]

    valid_clip = (
        df["valid_emb"].fillna(False).to_numpy(dtype=bool)
        & (~df["is_echo"].fillna(False).to_numpy(dtype=bool))
        & df["has_rttm"].fillna(False).to_numpy(dtype=bool)
        & df["is_single_spk_non_ov"].fillna(False).to_numpy(dtype=bool)
        & (df["vad_speech_sec"].fillna(0.0).to_numpy(dtype=np.float32) >= 0.5)
    )

    mu_s = E_s[valid_clip].mean(axis=0, keepdims=True)
    mu_m = E_m[valid_clip].mean(axis=0, keepdims=True)
    np.savez_compressed(
        out_dir / "elementary_child_mean.npz",
        mu_soup50=mu_s.astype(np.float32),
        mu_mect=mu_m.astype(np.float32),
    )

    EVsc = l2_norm_rows(EV_s - mu_s)
    EVmc = l2_norm_rows(EV_m - mu_m)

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

    valid_emb_arr = df["valid_emb"].fillna(False).to_numpy(dtype=bool)
    is_echo_arr = df["is_echo"].fillna(False).to_numpy(dtype=bool)
    has_rttm_arr = df["has_rttm"].fillna(False).to_numpy(dtype=bool)
    single_nonov_arr = df["is_single_spk_non_ov"].fillna(False).to_numpy(dtype=bool)
    vad_sec_arr = df["vad_speech_sec"].fillna(0.0).to_numpy(dtype=np.float32)
    pred_age_arr = df["pred_age"].to_numpy(dtype=np.float32)
    pred_gender_arr = df["pred_gender"].astype(str).to_numpy()
    lesson_arr = df["student_lesson_key"].astype(str).to_numpy()

    student_records: List[Dict[str, Any]] = []

    for sid, sgrp in df.groupby("student_id", sort=False):
        s_indices = sgrp.index.to_numpy(dtype=np.int64)
        clip_prereq_fail: Dict[int, str] = {}
        clean_indices: List[int] = []
        lesson_clean: Dict[str, List[int]] = defaultdict(list)

        for idx in s_indices:
            ii = int(idx)
            if (not valid_emb_arr[ii]) or (vad_sec_arr[ii] < 0.5):
                clip_prereq_fail[ii] = "vad_empty_or_too_short"
            elif is_echo_arr[ii]:
                clip_prereq_fail[ii] = "echo_clip"
            elif not has_rttm_arr[ii]:
                clip_prereq_fail[ii] = "rttm_missing"
            elif not single_nonov_arr[ii]:
                clip_prereq_fail[ii] = "multi_speaker_or_overlap"
            else:
                clean_indices.append(ii)
                lesson_clean[lesson_arr[ii]].append(ii)

        c_arr = np.array(clean_indices, dtype=np.int64)
        n_clean = len(c_arr)
        qual_lessons = sorted([lk for lk, idxs in lesson_clean.items() if len(idxs) >= 2])
        n_qual_lessons = len(qual_lessons)

        max_ev_s = -1.0
        max_ev_m = -1.0
        max_ev_j = -1.0
        matched_ev = ""
        med_age = float("nan")
        min_pair_s = float("nan")
        min_pair_m = float("nan")
        dom_ratio = float("nan")
        student_tier = "Drop"
        student_drop_reason = ""
        cs_final = None
        cm_final = None
        csc_final = None
        cmc_final = None

        if n_clean < args.min_kept_clips:
            student_drop_reason = "too_few_clean_clips"
        else:
            cs_final = l2_norm_rows(E_s[c_arr].mean(axis=0, keepdims=True))[0]
            cm_final = l2_norm_rows(E_m[c_arr].mean(axis=0, keepdims=True))[0]
            csc_final = l2_norm_rows((cs_final - mu_s[0])[None, :])[0]
            cmc_final = l2_norm_rows((cm_final - mu_m[0])[None, :])[0]

            cen_s_ev = EVsc @ csc_final
            cen_m_ev = EVmc @ cmc_final
            cen_j_ev = 0.5 * cen_s_ev + 0.5 * cen_m_ev
            be = int(np.argmax(cen_j_ev))
            max_ev_s = float(cen_s_ev[be])
            max_ev_m = float(cen_m_ev[be])
            max_ev_j = float(cen_j_ev[be])
            matched_ev = f"{eval_sets[be]}:{eval_spks[be]}"

            ages = pred_age_arr[c_arr]
            ages = ages[np.isfinite(ages)]
            med_age = float(np.median(ages)) if ages.size > 0 else float("nan")
            male_frac = float(np.mean(pred_gender_arr[c_arr] == "male"))

            if max_ev_j >= args.eval_cen_joint_thresh:
                student_drop_reason = "eval_acoustic_dedup_centered"
            elif (not math.isfinite(med_age)) or (med_age > args.c1_max_median_age) or (male_frac >= args.max_male_frac):
                student_drop_reason = "adult_age_or_male"
            elif n_qual_lessons >= 2:
                l_sc, l_mc = [], []
                for lk in qual_lessons:
                    li = np.array(lesson_clean[lk], dtype=np.int64)
                    a = l2_norm_rows(E_s[li].mean(axis=0, keepdims=True))[0]
                    b = l2_norm_rows(E_m[li].mean(axis=0, keepdims=True))[0]
                    l_sc.append(l2_norm_rows((a - mu_s[0])[None, :])[0])
                    l_mc.append(l2_norm_rows((b - mu_m[0])[None, :])[0])
                min_s, min_m, min_j = 1.0, 1.0, 1.0
                for i in range(len(l_sc)):
                    for j in range(i + 1, len(l_sc)):
                        ps = float(np.dot(l_sc[i], l_sc[j]))
                        pm = float(np.dot(l_mc[i], l_mc[j]))
                        pj = 0.5 * (ps + pm)
                        if pj < min_j:
                            min_j, min_s, min_m = pj, ps, pm
                min_pair_s, min_pair_m = min_s, min_m
                if min_j < args.c1_min_pair_cen_joint:
                    student_drop_reason = "c1_cross_lesson_cen_low"
                else:
                    student_tier = "Tier-C1"
            else:
                if med_age > args.c2_max_median_age:
                    student_drop_reason = "c2_age_gt_24"
                else:
                    ec_s = l2_norm_rows(E_s[c_arr] - mu_s)
                    ec_m = l2_norm_rows(E_m[c_arr] - mu_m)
                    in_c = (
                        ((E_s[c_arr] @ cs_final) >= 0.60)
                        & ((E_m[c_arr] @ cm_final) >= 0.60)
                        & ((ec_s @ csc_final) >= 0.25)
                        & ((ec_m @ cmc_final) >= 0.25)
                    )
                    dom_ratio = float(in_c.mean())
                    if dom_ratio < args.c2_min_dom_ratio or int(in_c.sum()) < args.min_kept_clips:
                        student_drop_reason = "c2_dominant_cluster_low"
                    else:
                        student_tier = "Tier-C2"

        n_kept = 0
        kept_indices: List[int] = []
        raw_th = 0.55 if student_tier == "Tier-C1" else 0.60
        cen_th = 0.20 if student_tier == "Tier-C1" else 0.25

        for idx in s_indices:
            ii = int(idx)
            stu_max_eval_s[ii] = max_ev_s
            stu_max_eval_m[ii] = max_ev_m
            stu_matched_eval[ii] = matched_ev
            stu_lesson_mean_age[ii] = med_age
            stu_min_pair_cos_s[ii] = min_pair_s
            stu_min_pair_cos_m[ii] = min_pair_m
            stu_dom_ratio[ii] = dom_ratio

            if cs_final is not None and valid_emb_arr[ii]:
                rs = float(np.dot(E_s[ii], cs_final))
                rm = float(np.dot(E_m[ii], cm_final))
                clip_cos_s[ii] = rs
                clip_cos_m[ii] = rm
                ecs = E_s[ii] - mu_s[0]; ecs /= max(float(np.linalg.norm(ecs)), 1e-8)
                ecm = E_m[ii] - mu_m[0]; ecm /= max(float(np.linalg.norm(ecm)), 1e-8)
                cs_cen = float(np.dot(ecs, csc_final))
                cm_cen = float(np.dot(ecm, cmc_final))
            else:
                rs = rm = cs_cen = cm_cen = float("nan")

            if student_drop_reason == "eval_acoustic_dedup_centered":
                tiers[ii] = "Drop"
                drop_reasons[ii] = "eval_acoustic_dedup_centered"
                continue
            if ii in clip_prereq_fail:
                tiers[ii] = "Drop"
                drop_reasons[ii] = clip_prereq_fail[ii]
                continue
            if student_tier in ("Tier-C1", "Tier-C2"):
                if (
                    math.isfinite(rs)
                    and math.isfinite(rm)
                    and rs >= raw_th
                    and rm >= raw_th
                    and cs_cen >= cen_th
                    and cm_cen >= cen_th
                ):
                    tiers[ii] = student_tier
                    drop_reasons[ii] = ""
                    n_kept += 1
                    kept_indices.append(ii)
                else:
                    tiers[ii] = "Drop"
                    drop_reasons[ii] = "dual_model_centroid_outlier"
            else:
                tiers[ii] = "Drop"
                drop_reasons[ii] = student_drop_reason

        eff_tier = student_tier
        eff_reason = student_drop_reason
        if student_tier in ("Tier-C1", "Tier-C2") and n_kept < args.min_kept_clips:
            eff_tier = "Drop"
            eff_reason = "too_few_consistent_clips"
            for ii in kept_indices:
                tiers[ii] = "Drop"
                drop_reasons[ii] = eff_reason
            n_kept = 0

        student_records.append({
            "student_id": str(sid),
            "student_tier": eff_tier,
            "student_drop_reason": "" if eff_tier != "Drop" else eff_reason,
            "total_clips": int(len(s_indices)),
            "clean_clips": int(n_clean),
            "kept_clips": int(n_kept),
            "n_valid_lessons": int(n_qual_lessons),
            "min_pair_cos_soup50": round(min_pair_s, 4) if math.isfinite(min_pair_s) else float("nan"),
            "min_pair_cos_mect": round(min_pair_m, 4) if math.isfinite(min_pair_m) else float("nan"),
            "dominant_cluster_ratio": round(dom_ratio, 4) if math.isfinite(dom_ratio) else float("nan"),
            "lesson_mean_age": round(med_age, 2) if math.isfinite(med_age) else float("nan"),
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
    df.to_parquet(out_dir / "stage2_clip_scores.parquet", index=False)
    stu_df.to_parquet(out_dir / "stage2_student_summary.parquet", index=False)

    c1_mask = df["tier"] == "Tier-C1"
    c2_mask = df["tier"] == "Tier-C2"
    summary = json.loads((out_dir / "stage2_summary.json").read_text(encoding="utf-8"))
    summary["reclassified_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary["reclassify_elapsed_sec"] = round(time.time() - t0, 2)
    summary["thresholds"] = {
        "eval_dedup_mode": "centered_dual_joint",
        "eval_cen_joint_thresh": args.eval_cen_joint_thresh,
        "c1_min_pair_cen_joint": args.c1_min_pair_cen_joint,
        "c1_max_median_age": args.c1_max_median_age,
        "c2_max_median_age": args.c2_max_median_age,
        "max_male_frac": args.max_male_frac,
        "min_kept_clips": args.min_kept_clips,
        "c2_min_dom_ratio": args.c2_min_dom_ratio,
    }
    summary["classification"] = {
        "total_clips_scored": int(len(df)),
        "total_students_scored": int(len(stu_df)),
        "tier_clips": {str(k): int(v) for k, v in df["tier"].value_counts().items()},
        "tier_students": {str(k): int(v) for k, v in stu_df["student_tier"].value_counts().items()},
        "tier_active_speech_hours": {
            "Tier-C1": round(float(df.loc[c1_mask, "vad_speech_sec"].sum()) / 3600.0, 2),
            "Tier-C2": round(float(df.loc[c2_mask, "vad_speech_sec"].sum()) / 3600.0, 2),
        },
        "tier_c1_by_subject": {
            str(k): int(v) for k, v in df.loc[c1_mask, "track"].value_counts().items()
        },
        "clip_drop_reasons": {
            str(k): int(v) for k, v in df[df["tier"] == "Drop"]["drop_reason"].value_counts().items()
        },
        "student_drop_reasons": {
            str(k): int(v) for k, v in stu_df[stu_df["student_tier"] == "Drop"]["student_drop_reason"].value_counts().items()
        },
    }
    (out_dir / "stage2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["classification"], indent=2, ensure_ascii=False))
    print(f"Done in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
