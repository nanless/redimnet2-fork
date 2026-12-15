#!/usr/bin/env python3
"""Evaluate ReDimNet2 checkpoints on the Zero-Leakage Elem-CrossLesson-v1 Benchmark.

Supports:
  - Multiple checkpoints via `--ckpts name=path ...`
  - Optional ShrinkZCA embedding calibration via `--calibrator <.npz>`
  - Optional Adaptive S-Norm via `--asnorm-cohort <.npz>` (`--asnorm-topk 200`)
  - Exact zero-padding single-clip FP32 inference (default) for unbiased VarLen scoring
  - Track A (True Cross-Lesson / Cross-Month + 6 natural active duration bins + Pooled)
  - Track B (Within-Lesson 20260910 large-N natural VarLen incl. 8-16s & >=16s)
  - Track C (Unified Single-Threshold tau@TAR95 across Child / Parent / Echo pools)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path("/root/code/github_repos/redimnet2-fork")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.varlen_eval.build_elem_crosslesson_benchmark import (
    DEFAULT_OUT_DIR as DEFAULT_BENCHMARK_DIR,
    DEFAULT_SOUP50_CFG,
    extract_speech_waveform,
    l2_norm_rows,
    load_mono_16k,
)
from tools.varlen_eval.run_e0_four_tier_eval import load_b6_any_checkpoint
from tools.varlen_eval.varlen_benchmark_suite import (
    NATURAL_ACTIVE_BINS,
    ShrinkZCACalibrator,
    assign_natural_duration_bin,
    compute_metrics_with_tau,
    score_pooled_varlen,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ckpt_specs(specs: Sequence[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    seen: set = set()
    for s in specs:
        if "=" in s:
            name, path_str = s.split("=", 1)
            name = name.strip()
            p = Path(path_str.strip())
        else:
            p = Path(s.strip())
            name = p.stem
        if not name:
            raise ValueError(f"Empty checkpoint name in spec: {s!r}")
        if name in seen:
            raise ValueError(f"Duplicate checkpoint name: {name!r}")
        seen.add(name)
        out.append((name, p))
    return out


def load_asnorm_cohort(path: Path) -> np.ndarray:
    """Load 2D cohort embedding matrix from an .npz file and L2-normalize rows."""
    data = np.load(str(path), allow_pickle=True)
    arr: Optional[np.ndarray] = None
    for key in ("embeddings", "cohort", "embs", "cohort_embs", "vectors", "X"):
        if key in data:
            arr = np.asarray(data[key], dtype=np.float32)
            break
    if arr is None:
        for key in data.files:
            cand = np.asarray(data[key])
            if cand.ndim == 2 and cand.shape[0] >= 2:
                arr = cand.astype(np.float32)
                break
    if arr is None or arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"Could not find valid 2D cohort embedding array in {path}")
    return l2_norm_rows(arr)


def compute_tau_at_tar(pos_scores: np.ndarray, target_tar: float = 0.95) -> Tuple[float, float]:
    """Compute highest threshold tau achieving TAR >= target_tar on positive scores."""
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    pos = pos[np.isfinite(pos)]
    if pos.size == 0:
        return float("nan"), float("nan")
    s = np.sort(pos)
    n = s.size
    n_needed = int(math.ceil(float(target_tar) * n))
    idx = max(0, min(n - 1, n - n_needed))
    tau = float(s[idx])
    achieved_tar = float(np.mean(pos >= tau) * 100.0)
    return tau, achieved_tar


def apply_asnorm_scores(
    raw_scores: np.ndarray,
    enroll_mat: np.ndarray,
    test_mat: np.ndarray,
    cohort_mat: np.ndarray,
    topk: int = 200,
) -> np.ndarray:
    """Adaptive symmetric score normalization (AS-Norm) on score matrix [N_enroll, N_test]."""
    E = l2_norm_rows(np.asarray(enroll_mat, dtype=np.float32))
    T = l2_norm_rows(np.asarray(test_mat, dtype=np.float32))
    C = l2_norm_rows(np.asarray(cohort_mat, dtype=np.float32))
    k = max(2, min(int(topk), C.shape[0]))

    e_sim = E @ C.T
    e_top = np.partition(e_sim, C.shape[0] - k, axis=1)[:, -k:] if k < C.shape[0] else e_sim
    mu_e = np.mean(e_top, axis=1, dtype=np.float64)
    sd_e = np.maximum(np.std(e_top, axis=1, dtype=np.float64), 1e-6)

    t_sim = T @ C.T
    t_top = np.partition(t_sim, C.shape[0] - k, axis=1)[:, -k:] if k < C.shape[0] else t_sim
    mu_t = np.mean(t_top, axis=1, dtype=np.float64)
    sd_t = np.maximum(np.std(t_top, axis=1, dtype=np.float64), 1e-6)

    s = np.asarray(raw_scores, dtype=np.float64)
    z_e = (s - mu_e[:, None]) / sd_e[:, None]
    z_t = (s - mu_t[None, :]) / sd_t[None, :]
    return 0.5 * (z_e + z_t)


def build_enroll_centroids(
    enroll_df: pd.DataFrame,
    embs_by_key: Dict[str, np.ndarray],
) -> Tuple[List[str], np.ndarray]:
    """Average and L2-normalize enrollment clip embeddings per student_id."""
    spks: List[str] = []
    vecs: List[np.ndarray] = []
    for sid, grp in enroll_df.groupby("student_id", sort=True):
        c_vecs = [embs_by_key[k] for k in grp["clip_id"].astype(str) if k in embs_by_key]
        if not c_vecs:
            continue
        m = np.mean(np.stack(c_vecs, axis=0), axis=0).astype(np.float32)
        spks.append(str(sid))
        vecs.append(l2_norm_rows(m))
    if not vecs:
        return [], np.zeros((0, 192), dtype=np.float32)
    return spks, np.stack(vecs, axis=0)


def score_enroll_vs_test_matrix(
    enroll_spks: Sequence[str],
    enroll_mat: np.ndarray,
    test_df: pd.DataFrame,
    embs_by_key: Dict[str, np.ndarray],
    cohort_mat: Optional[np.ndarray] = None,
    asnorm_topk: int = 200,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Compute [N_enroll, N_test] cosine (or AS-Norm) score matrix for valid test clips."""
    valid_rows: List[int] = []
    t_vecs: List[np.ndarray] = []
    for i, cid in enumerate(test_df["clip_id"].astype(str).tolist()):
        if cid in embs_by_key:
            valid_rows.append(i)
            t_vecs.append(embs_by_key[cid])
    sub_df = test_df.iloc[valid_rows].reset_index(drop=True)
    if len(enroll_spks) == 0 or not t_vecs:
        return np.zeros((len(enroll_spks), 0), dtype=np.float64), sub_df
    T = l2_norm_rows(np.stack(t_vecs, axis=0))
    E = l2_norm_rows(enroll_mat)
    scores = (E @ T.T).astype(np.float64)
    if cohort_mat is not None:
        scores = apply_asnorm_scores(scores, E, T, cohort_mat, topk=asnorm_topk)
    return scores, sub_df


def evaluate_track_cartesian(
    enroll_spks: Sequence[str],
    enroll_mat: np.ndarray,
    test_df: pd.DataFrame,
    embs_by_key: Dict[str, np.ndarray],
    cohort_mat: Optional[np.ndarray] = None,
    asnorm_topk: int = 200,
    include_long_subbins: bool = False,
    include_cross_month: bool = False,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate Track A or Track B with natural active-duration bins + pooled single-threshold."""
    scores_mat, sub_df = score_enroll_vs_test_matrix(
        enroll_spks, enroll_mat, test_df, embs_by_key, cohort_mat=cohort_mat, asnorm_topk=asnorm_topk
    )
    if scores_mat.size == 0:
        raise RuntimeError("Empty score matrix in evaluate_track_cartesian")

    spk_to_row = {s: idx for idx, s in enumerate(enroll_spks)}
    test_sids = sub_df["student_id"].astype(str).tolist()
    test_durs = sub_df["active_dur_sec"].astype(float).to_numpy()
    test_bins = [assign_natural_duration_bin(float(d)) for d in test_durs]

    n_e, n_t = scores_mat.shape
    label_mat = np.zeros((n_e, n_t), dtype=np.int32)
    for j, sid in enumerate(test_sids):
        r = spk_to_row.get(sid)
        if r is not None:
            label_mat[r, j] = 1

    bucket_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    per_bin: Dict[str, Dict[str, Any]] = {}
    for b_lbl, _, _ in NATURAL_ACTIVE_BINS:
        cols = [j for j, bl in enumerate(test_bins) if bl == b_lbl]
        if cols:
            sc = scores_mat[:, cols].reshape(-1)
            lb = label_mat[:, cols].reshape(-1)
        else:
            sc = np.zeros((0,), dtype=np.float64)
            lb = np.zeros((0,), dtype=np.int32)
        bucket_scores[b_lbl] = (sc, lb)
        m = compute_metrics_with_tau(lb, sc)
        per_bin[b_lbl] = {
            **m,
            "n_test_clips": len(cols),
            "n_trials": int(lb.size),
            "n_pos": int(np.sum(lb == 1)),
            "n_neg": int(np.sum(lb == 0)),
        }

    pooled = score_pooled_varlen(bucket_scores)
    all_scores = scores_mat.reshape(-1)
    all_labels = label_mat.reshape(-1)
    pos_scores = all_scores[all_labels == 1]
    neg_scores = all_scores[all_labels == 0]
    tau_tar95, achieved_tar = compute_tau_at_tar(pos_scores, target_tar=0.95)
    global_far_at_tar95 = float(np.mean(neg_scores >= tau_tar95) * 100.0) if neg_scores.size else float("nan")

    for b_lbl, _, _ in NATURAL_ACTIVE_BINS:
        sc, lb = bucket_scores[b_lbl]
        if lb.size > 0 and np.isfinite(tau_tar95):
            pm = lb == 1
            nm = lb == 0
            per_bin[b_lbl]["frr_at_global_tar95_pct"] = (
                round(float(np.mean(sc[pm] < tau_tar95) * 100.0), 4) if np.any(pm) else float("nan")
            )
            per_bin[b_lbl]["far_at_global_tar95_pct"] = (
                round(float(np.mean(sc[nm] >= tau_tar95) * 100.0), 4) if np.any(nm) else float("nan")
            )

    overall = {
        "n_enroll_students": int(n_e),
        "n_test_clips": int(n_t),
        "n_trials": int(all_labels.size),
        "n_pos": int(pos_scores.size),
        "n_neg": int(neg_scores.size),
        "eer": float(pooled["pooled_eer_pct"]),
        "minDCF05": float(pooled["pooled_mindcf05"]),
        "minDCF01": float(pooled["pooled_mindcf01"]),
        "far_at_tar95": round(global_far_at_tar95, 4),
        "frr_at_far1": float(pooled["pooled_frr_at_far1_pct"]),
        "tau_eer": float(pooled["tau_global_eer"]),
        "tau_tar95": round(float(tau_tar95), 6),
        "achieved_tar_at_tau95_pct": round(float(achieved_tar), 4),
        "tau_far1": float(pooled["tau_global_far1"]),
        "mean_pos_score": round(float(np.mean(pos_scores)), 6) if pos_scores.size else float("nan"),
        "mean_neg_score": round(float(np.mean(neg_scores)), 6) if neg_scores.size else float("nan"),
    }

    res: Dict[str, Any] = {
        "overall": overall,
        "per_bin": per_bin,
        "pooled_detail": pooled,
    }

    if include_long_subbins:
        long_sub: Dict[str, Any] = {}
        for lbl, lo, hi in (("8.0-16.0s", 8.0, 16.0), (">=16.0s", 16.0, float("inf"))):
            cols = [j for j, d in enumerate(test_durs) if lo <= float(d) < hi]
            if cols:
                sc = scores_mat[:, cols].reshape(-1)
                lb = label_mat[:, cols].reshape(-1)
                m = compute_metrics_with_tau(lb, sc)
                long_sub[lbl] = {
                    **m,
                    "n_test_clips": len(cols),
                    "n_pos": int(np.sum(lb == 1)),
                    "n_neg": int(np.sum(lb == 0)),
                }
            else:
                long_sub[lbl] = {"n_test_clips": 0, "n_pos": 0, "n_neg": 0, "eer": float("nan")}
        res["long_subbins"] = long_sub

    if include_cross_month and "is_cross_month" in sub_df.columns:
        cm_cols = [j for j, flg in enumerate(sub_df["is_cross_month"].astype(bool).tolist()) if flg]
        if cm_cols:
            sc = scores_mat[:, cm_cols].reshape(-1)
            lb = label_mat[:, cm_cols].reshape(-1)
            m = compute_metrics_with_tau(lb, sc)
            res["cross_month_subset"] = {
                **m,
                "n_test_clips": len(cm_cols),
                "n_pos": int(np.sum(lb == 1)),
                "n_neg": int(np.sum(lb == 0)),
            }
        else:
            res["cross_month_subset"] = {"n_test_clips": 0, "n_pos": 0, "n_neg": 0, "eer": float("nan")}

    return res, pos_scores, neg_scores


def evaluate_track_c_3impostor(
    track_a_pos_scores: np.ndarray,
    track_a_child_neg_scores: np.ndarray,
    enroll_spks_a: Sequence[str],
    enroll_mat_a: np.ndarray,
    parent_df: pd.DataFrame,
    echo_df: pd.DataFrame,
    embs_by_key: Dict[str, np.ndarray],
    cohort_mat: Optional[np.ndarray] = None,
    asnorm_topk: int = 200,
    target_tar: float = 0.95,
) -> Dict[str, Any]:
    """Unified Single-Threshold 3-Impostor-Pool Stress (Child / Parent / Echo).

    Computes ONE global threshold tau@TAR95 on Track A positives, then reports exact
    FAR@TAR95, EER, minDCF05, minDCF01, and score quantiles separately on all 3 pools.
    """
    pos = np.asarray(track_a_pos_scores, dtype=np.float64).reshape(-1)
    tau_global, achieved_tar = compute_tau_at_tar(pos, target_tar=target_tar)

    parent_mat, parent_sub = score_enroll_vs_test_matrix(
        enroll_spks_a, enroll_mat_a, parent_df, embs_by_key, cohort_mat=cohort_mat, asnorm_topk=asnorm_topk
    )
    echo_mat, echo_sub = score_enroll_vs_test_matrix(
        enroll_spks_a, enroll_mat_a, echo_df, embs_by_key, cohort_mat=cohort_mat, asnorm_topk=asnorm_topk
    )

    pool_neg_map = {
        "child": np.asarray(track_a_child_neg_scores, dtype=np.float64).reshape(-1),
        "parent": parent_mat.reshape(-1),
        "echo": echo_mat.reshape(-1),
    }

    pools_out: Dict[str, Any] = {}
    for pname, neg in pool_neg_map.items():
        y = np.concatenate([np.ones(pos.size, dtype=np.int32), np.zeros(neg.size, dtype=np.int32)])
        s = np.concatenate([pos, neg])
        m = compute_metrics_with_tau(y, s)
        far_global = float(np.mean(neg >= tau_global) * 100.0) if neg.size > 0 else float("nan")
        pools_out[pname] = {
            "n_pos": int(pos.size),
            "n_neg": int(neg.size),
            "far_at_global_tar95_pct": round(far_global, 4),
            "eer": float(m["eer"]),
            "minDCF05": float(m["minDCF05"]),
            "minDCF01": float(m["minDCF01"]),
            "frr_at_far1": float(m["frr_at_far1"]),
            "eer_thresh": float(m["eer_thresh"]),
            "mean_neg_score": round(float(np.mean(neg)), 6) if neg.size else float("nan"),
            "p95_neg_score": round(float(np.percentile(neg, 95)), 6) if neg.size else float("nan"),
            "max_neg_score": round(float(np.max(neg)), 6) if neg.size else float("nan"),
        }

    valid_fars = [pools_out[p]["far_at_global_tar95_pct"] for p in ("child", "parent", "echo")]
    return {
        "target_tar_pct": round(target_tar * 100.0, 2),
        "tau_global_tar95": round(float(tau_global), 6),
        "achieved_tar_pct": round(float(achieved_tar), 4),
        "n_enrolled_students": int(len(enroll_spks_a)),
        "n_pos_trials": int(pos.size),
        "n_parent_clips": int(len(parent_sub)),
        "n_echo_clips": int(len(echo_sub)),
        "macro_far_at_global_tar95_pct": round(float(np.mean(valid_fars)), 4),
        "worst_pool_far_at_global_tar95_pct": round(float(np.max(valid_fars)), 4),
        "pools": pools_out,
    }


def extract_embeddings_for_clips(
    model: torch.nn.Module,
    clips: Sequence[Dict[str, Any]],
    device: torch.device,
    speech_mode: str = "vad",
    max_sec: float = 40.0,
) -> Dict[str, np.ndarray]:
    """Exact zero-padding FP32 embedding extraction for all unique benchmark clips."""
    sig_to_cids: Dict[Tuple[str, str], List[str]] = {}
    sig_order: List[Tuple[str, str]] = []
    for rec in clips:
        cid = str(rec["clip_id"])
        ap = str(rec["audio_path"])
        iv_s = str(rec.get("vad_intervals_json", "[]") or "[]") if speech_mode == "vad" else ""
        sig = (ap, iv_s)
        if sig not in sig_to_cids:
            sig_to_cids[sig] = []
            sig_order.append(sig)
        sig_to_cids[sig].append(cid)

    embs_by_cid: Dict[str, np.ndarray] = {}
    t0 = time.time()
    n_tot = len(sig_order)
    model.eval()

    with torch.no_grad():
        for i, (ap, iv_s) in enumerate(sig_order):
            wav = load_mono_16k(ap, target_sr=16000)
            if speech_mode == "vad" and iv_s:
                try:
                    ivs = json.loads(iv_s)
                except Exception:
                    ivs = []
                wav_use = extract_speech_waveform(wav, ivs, sr=16000, max_sec=max_sec)
            else:
                max_len = int(round(max_sec * 16000))
                wav_use = wav[:max_len] if max_sec and wav.size > max_len else wav

            if wav_use.size < 1600:
                wav_use = np.pad(wav_use, (0, max(0, 1600 - wav_use.size)))

            t_wav = torch.from_numpy(wav_use).unsqueeze(0).to(device=device, dtype=torch.float32)
            emb = model(t_wav)
            if isinstance(emb, (tuple, list)):
                emb = emb[0]
            vec = l2_norm_rows(emb.squeeze(0).detach().cpu().numpy().astype(np.float32))
            for cid in sig_to_cids[(ap, iv_s)]:
                embs_by_cid[cid] = vec

            if (i + 1) % 500 == 0 or (i + 1) == n_tot:
                el = time.time() - t0
                print(
                    f"  [extract] {i + 1}/{n_tot} unique clips elapsed={el:.1f}s "
                    f"({(i + 1) / max(el, 1e-3):.1f} clips/s)",
                    flush=True,
                )

    return embs_by_cid


def format_markdown_report(results: Dict[str, Any]) -> str:
    """Render concise side-by-side Markdown tables for Track A, Track B, and Track C."""
    models = list(results["models"].keys())
    lines: List[str] = []
    lines.append("# Elem-CrossLesson-v1 Evaluation Summary")
    lines.append("")
    lines.append(f"- Generated at: `{results['generated_at']}`")
    lines.append(f"- Benchmark dir: `{results['benchmark_dir']}`")
    lines.append(f"- Zero-leakage audit passed: `{results['zero_leakage_passed']}`")
    cal_str = results["calibrator"] or "none"
    coh_str = results["asnorm_cohort"] or "none"
    lines.append(
        f"- Speech mode: `{results['speech_mode']}` | Calibrator: `{cal_str}` | AS-Norm cohort: `{coh_str}`"
    )
    lines.append("")

    lines.append("## 1. Headline Comparison (Track A / Track B / Track C)")
    lines.append("")
    lines.append(
        "| Model | Track A EER (%) | Track A minDCF05 | Track A Cross-Month EER (%) | "
        "Track B (Within-Lesson) EER (%) | Track B >=8s EER (%) | "
        "Track C tau@TAR95 | Child FAR@TAR95 (%) | Parent FAR@TAR95 (%) | Echo FAR@TAR95 (%) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in models:
        r = results["models"][m]
        ta = r["track_a"]["overall"]
        tcm = r["track_a"].get("cross_month_subset", {})
        tb = r["track_b"]["overall"]
        tb8 = r["track_b"]["per_bin"].get(">=8.0s", {})
        tc = r["track_c"]
        lines.append(
            f"| `{m}` | {ta['eer']:.2f} | {ta['minDCF05']:.4f} | {tcm.get('eer', float('nan')):.2f} | "
            f"{tb['eer']:.2f} | {tb8.get('eer', float('nan')):.2f} | "
            f"{tc['tau_global_tar95']:.4f} | "
            f"{tc['pools']['child']['far_at_global_tar95_pct']:.2f} | "
            f"{tc['pools']['parent']['far_at_global_tar95_pct']:.2f} | "
            f"{tc['pools']['echo']['far_at_global_tar95_pct']:.2f} |"
        )
    lines.append("")

    lines.append("## 2. Track A — Natural Active Duration Bins (`elem_crosslesson_track_a`)")
    lines.append("")
    hdr = "| Duration Bin | Test Clips | " + " | ".join(f"`{m}` EER / FAR@TAR95" for m in models) + " |"
    sep = "|---|---:|" + "|".join("---:" for _ in models) + "|"
    lines.append(hdr)
    lines.append(sep)
    first_m = models[0]
    for b_lbl, _, _ in NATURAL_ACTIVE_BINS:
        n_c = results["models"][first_m]["track_a"]["per_bin"][b_lbl]["n_test_clips"]
        vals = []
        for m in models:
            bm = results["models"][m]["track_a"]["per_bin"][b_lbl]
            vals.append(f"{bm['eer']:.2f}% / {bm['far_at_tar95']:.2f}%")
        lines.append(f"| `{b_lbl}` | {n_c} | " + " | ".join(vals) + " |")
    n_tot = results["models"][first_m]["track_a"]["overall"]["n_test_clips"]
    vals_p = [
        f"{results['models'][m]['track_a']['overall']['eer']:.2f}% / "
        f"{results['models'][m]['track_a']['overall']['far_at_tar95']:.2f}%"
        for m in models
    ]
    lines.append(f"| **Pooled** | **{n_tot}** | " + " | ".join(f"**{v}**" for v in vals_p) + " |")
    lines.append("")

    lines.append("## 3. Track B — Within-Lesson 20260910 (`elem_withinlesson_20260910`)")
    lines.append("")
    lines.append("| Duration Bin | Test Clips | " + " | ".join(f"`{m}` EER / minDCF05" for m in models) + " |")
    lines.append("|---|---:|" + "|".join("---:" for _ in models) + "|")
    for b_lbl, _, _ in NATURAL_ACTIVE_BINS:
        n_c = results["models"][first_m]["track_b"]["per_bin"][b_lbl]["n_test_clips"]
        vals = [
            f"{results['models'][m]['track_b']['per_bin'][b_lbl]['eer']:.2f}% / "
            f"{results['models'][m]['track_b']['per_bin'][b_lbl]['minDCF05']:.4f}"
            for m in models
        ]
        lines.append(f"| `{b_lbl}` | {n_c} | " + " | ".join(vals) + " |")
    for sub_lbl in ("8.0-16.0s", ">=16.0s"):
        n_c = results["models"][first_m]["track_b"]["long_subbins"][sub_lbl]["n_test_clips"]
        vals = [
            f"{results['models'][m]['track_b']['long_subbins'][sub_lbl]['eer']:.2f}% / "
            f"{results['models'][m]['track_b']['long_subbins'][sub_lbl].get('minDCF05', float('nan')):.4f}"
            for m in models
        ]
        lines.append(f"| `{sub_lbl}` (sub) | {n_c} | " + " | ".join(vals) + " |")
    lines.append("")

    lines.append("## 4. Track C — Unified Single-Threshold 3-Impostor-Pool Stress (`elem_3impostor_stress`)")
    lines.append("")
    lines.append(
        "| Model | Pool | Neg Trials | FAR@Global-TAR95 (%) | EER (%) | minDCF05 | FRR@FAR1% (%) | Mean Neg | P95 Neg |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in models:
        tc = results["models"][m]["track_c"]
        for pname in ("child", "parent", "echo"):
            pm = tc["pools"][pname]
            lines.append(
                f"| `{m}` | `{pname}` | {pm['n_neg']:,} | {pm['far_at_global_tar95_pct']:.2f} | "
                f"{pm['eer']:.2f} | {pm['minDCF05']:.4f} | {pm['frr_at_far1']:.2f} | "
                f"{pm['mean_neg_score']:.4f} | {pm['p95_neg_score']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate checkpoints on Elem-CrossLesson-v1")
    ap.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    ap.add_argument("--ckpts", nargs="+", required=True, help="One or more name=path checkpoint specs")
    ap.add_argument("--lm-config", type=Path, default=DEFAULT_SOUP50_CFG)
    ap.add_argument("--asnorm-cohort", type=Path, default=None)
    ap.add_argument("--asnorm-topk", type=int, default=200)
    ap.add_argument("--calibrator", type=Path, default=None)
    ap.add_argument("--speech-mode", choices=("vad", "raw"), default="vad")
    ap.add_argument("--max-sec", type=float, default=40.0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--skip-audit-check", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    bdir: Path = args.benchmark_dir
    out_dir: Path = args.out_dir or (bdir / "eval_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    audit_path = bdir / "zero_leakage_audit.json"
    zero_leakage_passed = False
    if audit_path.is_file():
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
        zero_leakage_passed = bool(audit_data.get("passed", False))
    if not args.skip_audit_check and not zero_leakage_passed:
        raise RuntimeError(f"Zero-leakage audit missing or failed at {audit_path}")

    ta_en = pd.read_parquet(bdir / "track_a_enroll.parquet")
    ta_te = pd.read_parquet(bdir / "track_a_test.parquet")
    tb_en = pd.read_parquet(bdir / "track_b_enroll.parquet")
    tb_te = pd.read_parquet(bdir / "track_b_test.parquet")
    tc_par = pd.read_parquet(bdir / "track_c_parent.parquet")
    tc_ech = pd.read_parquet(bdir / "track_c_echo.parquet")

    all_clip_records: List[Dict[str, Any]] = []
    for df in (ta_en, ta_te, tb_en, tb_te, tc_par, tc_ech):
        cols = [c for c in ("clip_id", "audio_path", "vad_intervals_json") if c in df.columns]
        all_clip_records.extend(df[cols].to_dict(orient="records"))

    calibrator: Optional[ShrinkZCACalibrator] = None
    if args.calibrator is not None:
        calibrator = ShrinkZCACalibrator.load(args.calibrator)
        print(f"[eval] Loaded ShrinkZCA calibrator from {args.calibrator}", flush=True)

    cohort_mat: Optional[np.ndarray] = None
    if args.asnorm_cohort is not None:
        cohort_mat = load_asnorm_cohort(args.asnorm_cohort)
        if calibrator is not None:
            cohort_mat = calibrator.transform_matrix(cohort_mat)
        print(f"[eval] Loaded AS-Norm cohort {cohort_mat.shape} (topk={args.asnorm_topk})", flush=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt_specs = parse_ckpt_specs(args.ckpts)

    results: Dict[str, Any] = {
        "benchmark_name": "Elem-CrossLesson-v1",
        "generated_at": utc_now_iso(),
        "benchmark_dir": str(bdir),
        "zero_leakage_passed": zero_leakage_passed,
        "speech_mode": args.speech_mode,
        "max_sec": float(args.max_sec),
        "calibrator": str(args.calibrator) if args.calibrator else None,
        "asnorm_cohort": str(args.asnorm_cohort) if args.asnorm_cohort else None,
        "asnorm_topk": int(args.asnorm_topk) if args.asnorm_cohort else None,
        "models": {},
    }

    for name, ckpt_path in ckpt_specs:
        tm0 = time.time()
        print(f"\n[eval] === Evaluating {name} ({ckpt_path}) on {device} ===", flush=True)
        model = load_b6_any_checkpoint(ckpt_path, args.lm_config, device)
        embs = extract_embeddings_for_clips(
            model=model,
            clips=all_clip_records,
            device=device,
            speech_mode=args.speech_mode,
            max_sec=args.max_sec,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if calibrator is not None:
            embs = calibrator.transform_dict(embs)

        spks_a, mat_a = build_enroll_centroids(ta_en, embs)
        res_a, pos_a, neg_a_child = evaluate_track_cartesian(
            spks_a,
            mat_a,
            ta_te,
            embs,
            cohort_mat=cohort_mat,
            asnorm_topk=args.asnorm_topk,
            include_long_subbins=False,
            include_cross_month=True,
        )

        spks_b, mat_b = build_enroll_centroids(tb_en, embs)
        res_b, _, _ = evaluate_track_cartesian(
            spks_b,
            mat_b,
            tb_te,
            embs,
            cohort_mat=cohort_mat,
            asnorm_topk=args.asnorm_topk,
            include_long_subbins=True,
            include_cross_month=False,
        )
        res_b["protocol_type"] = "within_lesson"

        res_c = evaluate_track_c_3impostor(
            track_a_pos_scores=pos_a,
            track_a_child_neg_scores=neg_a_child,
            enroll_spks_a=spks_a,
            enroll_mat_a=mat_a,
            parent_df=tc_par,
            echo_df=tc_ech,
            embs_by_key=embs,
            cohort_mat=cohort_mat,
            asnorm_topk=args.asnorm_topk,
            target_tar=0.95,
        )

        elapsed_m = round(time.time() - tm0, 2)
        results["models"][name] = {
            "ckpt_path": str(ckpt_path),
            "elapsed_sec": elapsed_m,
            "track_a": res_a,
            "track_b": res_b,
            "track_c": res_c,
        }
        print(
            f"[eval] {name} DONE ({elapsed_m:.1f}s): "
            f"TrackA EER={res_a['overall']['eer']:.2f}% minDCF05={res_a['overall']['minDCF05']:.4f} | "
            f"TrackB EER={res_b['overall']['eer']:.2f}% | "
            f"TrackC tau@95={res_c['tau_global_tar95']:.4f} "
            f"Child={res_c['pools']['child']['far_at_global_tar95_pct']:.2f}% "
            f"Parent={res_c['pools']['parent']['far_at_global_tar95_pct']:.2f}% "
            f"Echo={res_c['pools']['echo']['far_at_global_tar95_pct']:.2f}%",
            flush=True,
        )

    results["total_elapsed_sec"] = round(time.time() - t0, 2)
    json_path = out_dir / "eval_results.json"
    md_path = out_dir / "eval_summary.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = format_markdown_report(results)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"\n[eval] Saved JSON -> {json_path}", flush=True)
    print(f"[eval] Saved Markdown -> {md_path}\n", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
