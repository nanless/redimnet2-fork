#!/usr/bin/env python3
"""C-P0-1, C-P0-3 & C-P1-4: Calibration Forensics, Enroll-Only Z-Norm, Age-Matched AS-Norm,
Duration-Conditioned Calibration, and nf_0913 Child-Enrollment Guard Calibration.

Compares 5 calibration modes side-by-side for V3.2 checkpoints across:
  - Elem-CrossLesson-v1 (Track A + Track C Child/Parent/Echo + natural duration bins)
  - 50kids (Full + Clean + {0.25s, 0.5s, 1.0s, Full} pooled duration FRR@FAR1%)
  - Vox1-O (Adult English)
  - CN-Celeb.E (Adult Chinese multi-genre)
  - 3DSpk-Device (Adult Chinese cross-device)
  - nf_0913 (Real classroom verification + Child-Enrollment Guard margin sweep)

Calibration modes:
  1. bare_cosine          : raw L2 cosine similarity
  2. mixed_asnorm2400     : symmetric AS-Norm on mixed 2,400-clip (1000 child + 1400 adult) cohort
  3. enroll_only_znorm    : (s - mu_e) / sd_e using age/domain-matched sub-cohort for enrollment ONLY
  4. domain_matched_asnorm: symmetric AS-Norm using age/domain-matched sub-cohort ONLY
  5. duration_calibrated  : 5-fold speaker-disjoint CV logit = a*s + b*log(max(dur, 0.1)) + c
                            (evaluated on both bare cosine and enroll-only Z-Norm base scores)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path("/root/code/github_repos/redimnet2-fork")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SPEAKER_DIAR_ROOT = Path("/root/code/gitlab_repos/speaker_diarize_infer")
if str(SPEAKER_DIAR_ROOT) not in sys.path:
    sys.path.insert(0, str(SPEAKER_DIAR_ROOT))

from scripts.eval_ood_checkpoints import load_cnceleb
from scripts.eval_vox1_checkpoints import resolve_protocol
from speakerlab_diar.speaker_verify.phase0 import (
    BalancedAsNormCalibrator,
    evaluate_child_enrollment_guard,
)
from tools.varlen_eval.build_elem_crosslesson_benchmark import (
    DEFAULT_OUT_DIR as ELEM_V1_DIR,
    extract_speech_waveform,
    l2_norm_rows,
    load_mono_16k,
)
from tools.varlen_eval.eval_elem_crosslesson import (
    build_enroll_centroids,
    compute_tau_at_tar,
)
from tools.varlen_eval.run_e0_four_tier_eval import (
    CNCELEB_ROOT,
    DEFAULT_CFG,
    ONLINE_50KIDS_ROOT,
    THREED_ROOT,
    VOX1_ROOT,
    extract_embeddings_ddp,
    load_3dspeaker_trials,
    load_50kids_production_protocol,
    load_b6_any_checkpoint,
    load_vox1_protocol_trials,
    sustained_energy_crop,
)
from tools.varlen_eval.varlen_benchmark_suite import (
    NF_0913_ROOT,
    compute_active_duration_sec,
    compute_metrics_with_tau,
    load_nf_0913_classroom,
)

RELEASE_DIR = Path("/root/group-shared/voiceprint/models/a800_2gpus/redimnet2_varlen_v32")
V4_RELEASE_DIR = Path("/root/group-shared/voiceprint/models/a800_2gpus/redimnet2_varlen_v4")
DEFAULT_OUT_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/calibration_znorm_v32")


def resolve_model_specs(
    *,
    release_dir: Optional[Path] = None,
    v4: bool = False,
    model_specs: Optional[Sequence[str]] = None,
) -> Tuple[Path, List[Tuple[str, Path, Path]]]:
    """Resolve (effective_release_dir, [(name, ckpt_path, cohort_npz), ...]) from CLI options.

    Preserves default V3.2 behavior when no override flags are given.
    Each ``--model-spec`` entry has format ``NAME=CKPT_PATH:COHORT_NPZ`` (paths may be
    absolute or relative to ``release_dir``).
    """
    eff_release_dir = Path(release_dir) if release_dir is not None else (V4_RELEASE_DIR if v4 else RELEASE_DIR)
    if model_specs:
        parsed: List[Tuple[str, Path, Path]] = []
        for raw in model_specs:
            item = str(raw).strip()
            if "=" not in item or ":" not in item.split("=", 1)[1]:
                raise ValueError(
                    f"Invalid --model-spec {raw!r}; expected NAME=CKPT_PATH:COHORT_NPZ"
                )
            name, rest = item.split("=", 1)
            ckpt_s, cohort_s = rest.rsplit(":", 1)
            ckpt_p = Path(ckpt_s)
            cohort_p = Path(cohort_s)
            if not ckpt_p.is_absolute():
                ckpt_p = eff_release_dir / ckpt_p
            if not cohort_p.is_absolute():
                cohort_p = eff_release_dir / cohort_p
            parsed.append((name.strip(), ckpt_p, cohort_p))
        return eff_release_dir, parsed

    if v4:
        return eff_release_dir, [
            (
                "v4_b6vnext_soup_60ep4_40ep3_exactbn",
                eff_release_dir / "v4_b6vnext_soup_60ep4_40ep3_exactbn.pt",
                eff_release_dir / "v4_b6vnext_soup_60ep4_40ep3_exactbn.matched_cohort.npz",
            ),
            (
                "v4_b6vnext_ep4",
                eff_release_dir / "v4_b6vnext_ep4.pt",
                eff_release_dir / "v4_b6vnext_ep4.matched_cohort.npz",
            ),
        ]

    return eff_release_dir, [
        (
            "v32_soup_55_30_e1_15_s2",
            eff_release_dir / "v32_soup_55_30_e1_15_s2.pt",
            eff_release_dir / "v32_soup_55_30_e1_15_s2.balanced_asnorm2400.npz",
        ),
        (
            "v32_ep3",
            eff_release_dir / "v32_ep3.pt",
            eff_release_dir / "v32_ep3.balanced_asnorm2400.npz",
        ),
    ]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _topk_mean_std(sims: np.ndarray, top_k: int, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Row-wise top-K mean and std over 2D similarity matrix [N, C]."""
    k = min(int(top_k), sims.shape[1])
    if k < 2:
        k = min(2, sims.shape[1])
    if k < sims.shape[1]:
        top = np.partition(sims, sims.shape[1] - k, axis=1)[:, -k:]
    else:
        top = sims
    mu = np.mean(top, axis=1, dtype=np.float64)
    sd = np.maximum(np.std(top, axis=1, dtype=np.float64), eps)
    return mu, sd


def apply_score_calibration_matrix(
    raw_scores: np.ndarray,
    enroll_mat: np.ndarray,
    test_mat: np.ndarray,
    cohort_mat: np.ndarray,
    mode: str,
    top_k: int = 200,
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply bare_cosine, asnorm, or enroll_only_znorm to score matrix [N_e, N_t]."""
    S = np.asarray(raw_scores, dtype=np.float64)
    if mode == "bare_cosine":
        return S
    E = l2_norm_rows(np.asarray(enroll_mat, dtype=np.float32))
    C = l2_norm_rows(np.asarray(cohort_mat, dtype=np.float32))
    mu_e, sd_e = _topk_mean_std(E @ C.T, top_k=top_k, eps=eps)
    z_e = (S - mu_e[:, None]) / sd_e[:, None]
    if mode == "enroll_only_znorm":
        return z_e
    if mode in ("mixed_asnorm", "domain_matched_asnorm", "asnorm"):
        T = l2_norm_rows(np.asarray(test_mat, dtype=np.float32))
        mu_t, sd_t = _topk_mean_std(T @ C.T, top_k=top_k, eps=eps)
        z_t = (S - mu_t[None, :]) / sd_t[None, :]
        return 0.5 * (z_e + z_t)
    raise ValueError(f"Unknown calibration mode: {mode}")


def score_trials_with_modes(
    trials: Sequence[Tuple[int, str, str]],
    embs: Dict[str, np.ndarray],
    mixed_cohort: np.ndarray,
    matched_cohort: np.ndarray,
    *,
    enroll_groups: Optional[Dict[str, List[str]]] = None,
    top_k: int = 200,
) -> Dict[str, Dict[str, float]]:
    """Score pair trials under bare_cosine, mixed_asnorm2400, enroll_only_znorm, domain_matched_asnorm."""
    e_vecs: Dict[str, np.ndarray] = {}
    if enroll_groups is not None:
        for ek, utts in enroll_groups.items():
            vs = [embs[u] for u in utts if u in embs]
            if vs:
                m = np.mean(vs, axis=0)
                e_vecs[ek] = (m / max(float(np.linalg.norm(m)), 1e-12)).astype(np.float32)
    else:
        e_vecs = embs

    e_keys = sorted({k1 for _, k1, k2 in trials if k1 in e_vecs and k2 in embs})
    t_keys = sorted({k2 for _, k1, k2 in trials if k1 in e_vecs and k2 in embs})
    if not e_keys or not t_keys:
        return {}
    e_idx = {k: i for i, k in enumerate(e_keys)}
    t_idx = {k: i for i, k in enumerate(t_keys)}

    E = l2_norm_rows(np.stack([e_vecs[k] for k in e_keys], axis=0))
    T = l2_norm_rows(np.stack([embs[k] for k in t_keys], axis=0))
    C_mix = l2_norm_rows(mixed_cohort)
    C_mat = l2_norm_rows(matched_cohort)

    mu_e_mix, sd_e_mix = _topk_mean_std(E @ C_mix.T, top_k=top_k)
    mu_t_mix, sd_t_mix = _topk_mean_std(T @ C_mix.T, top_k=top_k)
    mu_e_mat, sd_e_mat = _topk_mean_std(E @ C_mat.T, top_k=top_k)
    mu_t_mat, sd_t_mat = _topk_mean_std(T @ C_mat.T, top_k=top_k)

    valid = [(lab, e_idx[k1], t_idx[k2]) for lab, k1, k2 in trials if k1 in e_idx and k2 in t_idx]
    labs = np.asarray([v[0] for v in valid], dtype=np.int32)
    ei = np.asarray([v[1] for v in valid], dtype=np.int32)
    ti = np.asarray([v[2] for v in valid], dtype=np.int32)

    raw = np.sum(E[ei] * T[ti], axis=1, dtype=np.float64)
    z_e_mix = (raw - mu_e_mix[ei]) / sd_e_mix[ei]
    z_t_mix = (raw - mu_t_mix[ti]) / sd_t_mix[ti]
    s_mix_as = 0.5 * (z_e_mix + z_t_mix)

    z_e_mat = (raw - mu_e_mat[ei]) / sd_e_mat[ei]
    z_t_mat = (raw - mu_t_mat[ti]) / sd_t_mat[ti]
    s_mat_as = 0.5 * (z_e_mat + z_t_mat)

    out: Dict[str, Dict[str, float]] = {}
    for m_name, sc in (
        ("bare_cosine", raw),
        ("mixed_asnorm2400", s_mix_as),
        ("enroll_only_znorm", z_e_mat),
        ("domain_matched_asnorm", s_mat_as),
    ):
        m = compute_metrics_with_tau(labs, sc)
        out[m_name] = {
            "eer": round(float(m["eer"]), 4),
            "minDCF05": round(float(m["minDCF05"]), 5),
            "minDCF01": round(float(m["minDCF01"]), 5),
            "far_at_tar95": round(float(m["far_at_tar95"]), 4),
            "frr_at_far1": round(float(m["frr_at_far1"]), 4),
            "tau_far1": round(float(m["tau_far1"]), 6),
        }
    return out


def fit_duration_logistic_calibration(
    scores: np.ndarray,
    durs: np.ndarray,
    labels: np.ndarray,
    *,
    l2_reg: float = 1e-3,
    prior_weight: float = 0.5,
) -> Tuple[float, float, float]:
    """Fit class-balanced logistic calibration: logit = a * s + b * log(max(dur, 0.1)) + c."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    ld = np.log(np.maximum(np.asarray(durs, dtype=np.float64).reshape(-1), 0.1))
    y = np.asarray(labels, dtype=np.float64).reshape(-1)

    n_pos = max(1.0, float(np.sum(y == 1.0)))
    n_neg = max(1.0, float(np.sum(y == 0.0)))
    w = np.where(y == 1.0, prior_weight / n_pos, (1.0 - prior_weight) / n_neg)

    # Standardize features internally for clean L-BFGS convergence
    s_mu, s_sd = float(np.mean(s)), max(float(np.std(s)), 1e-6)
    d_mu, d_sd = float(np.mean(ld)), max(float(np.std(ld)), 1e-6)
    xs = (s - s_mu) / s_sd
    xd = (ld - d_mu) / d_sd

    def _loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        a_n, b_n, c_n = theta
        z = np.clip(a_n * xs + b_n * xd + c_n, -35.0, 35.0)
        # log(1 + exp(-z)) for y=1, log(1 + exp(z)) for y=0
        loss_vec = np.logaddexp(0.0, z) - y * z
        loss = float(np.sum(w * loss_vec)) + 0.5 * l2_reg * float(a_n * a_n + b_n * b_n)
        p = 1.0 / (1.0 + np.exp(-z))
        err = w * (p - y)
        ga = float(np.sum(err * xs)) + l2_reg * a_n
        gb = float(np.sum(err * xd)) + l2_reg * b_n
        gc = float(np.sum(err))
        return loss, np.array([ga, gb, gc], dtype=np.float64)

    res = minimize(_loss_and_grad, x0=np.array([2.0, 0.0, 0.0]), jac=True, method="L-BFGS-B")
    a_n, b_n, c_n = res.x
    # Transform back to original (s, log(dur)) coordinates
    a = float(a_n / s_sd)
    b = float(b_n / d_sd)
    c = float(c_n - a_n * s_mu / s_sd - b_n * d_mu / d_sd)
    return a, b, c


def cross_validated_duration_calibration(
    scores: np.ndarray,
    durs: np.ndarray,
    labels: np.ndarray,
    group_ids: Sequence[str],
    n_folds: int = 5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """5-fold speaker-disjoint cross-validated duration-conditioned calibration.

    Every trial's calibrated logit is predicted strictly by a model fit on OTHER enrollment speakers.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    d = np.asarray(durs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    g = np.asarray(group_ids)

    uniq_g = sorted(set(g.tolist()))
    k_folds = max(2, min(int(n_folds), len(uniq_g)))
    g_to_fold = {ug: i % k_folds for i, ug in enumerate(uniq_g)}
    fold_arr = np.asarray([g_to_fold[x] for x in g.tolist()], dtype=np.int32)

    oof_logits = np.empty_like(s, dtype=np.float64)
    params_list = []
    for f in range(k_folds):
        tr = fold_arr != f
        va = fold_arr == f
        a, b, c = fit_duration_logistic_calibration(s[tr], d[tr], y[tr])
        params_list.append((a, b, c))
        oof_logits[va] = a * s[va] + b * np.log(np.maximum(d[va], 0.1)) + c

    mean_a = float(np.mean([p[0] for p in params_list]))
    mean_b = float(np.mean([p[1] for p in params_list]))
    mean_c = float(np.mean([p[2] for p in params_list]))
    info = {
        "n_folds": k_folds,
        "mean_a": round(mean_a, 5),
        "mean_b": round(mean_b, 5),
        "mean_c": round(mean_c, 5),
        "fold_params": [{"a": round(a, 5), "b": round(b, 5), "c": round(c, 5)} for a, b, c in params_list],
    }
    return oof_logits, info


def summarize_pooled_frr_at_far1(
    scores: np.ndarray,
    labels: np.ndarray,
    buckets: Sequence[str],
    bucket_order: Sequence[str],
) -> Dict[str, Any]:
    """Compute pooled EER, global tau@FAR=1%, and per-duration-bucket FRR/FAR at that single global tau."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    b = np.asarray(buckets)
    m_all = compute_metrics_with_tau(y, s)
    tau_far1 = float(m_all["tau_far1"])
    per_bucket = {}
    for bname in bucket_order:
        mask = b == bname
        if not np.any(mask):
            continue
        sb, yb = s[mask], y[mask]
        pos = sb[yb == 1]
        neg = sb[yb == 0]
        frr = float(np.mean(pos < tau_far1) * 100.0) if pos.size else float("nan")
        far = float(np.mean(neg >= tau_far1) * 100.0) if neg.size else float("nan")
        mb = compute_metrics_with_tau(yb, sb)
        per_bucket[bname] = {
            "n_pos": int(pos.size),
            "n_neg": int(neg.size),
            "bucket_eer_pct": round(float(mb["eer"]), 2),
            "frr_at_global_far1_pct": round(frr, 2),
            "far_at_global_far1_pct": round(far, 2),
        }
    return {
        "pooled_eer_pct": round(float(m_all["eer"]), 3),
        "pooled_frr_at_far1_pct": round(float(m_all["frr_at_far1"]), 2),
        "pooled_far_at_tar95_pct": round(float(m_all["far_at_tar95"]), 2),
        "tau_global_far1": round(tau_far1, 5),
        "per_bucket": per_bucket,
    }


@torch.no_grad()
def extract_wavs_batched_gpu(
    model: torch.nn.Module,
    items: Sequence[Tuple[str, np.ndarray]],
    device: torch.device,
    max_batch: int = 32,
) -> Dict[str, np.ndarray]:
    """Fast length-sorted single-GPU extraction with zero-padding minimization (exact single-clip for <= 1 clip or exact-length batching)."""
    # Group by exact length or run padded-free micro-batches? To match exact single-clip FP32 zero-padding
    # parity on variable-length audio, run exact single-clip for <= 1500 clips or exact length groups.
    # For fixed-length crops (0.25s, 0.5s, 1.0s), all clips share exact same length -> fast batch=64!
    by_len: Dict[int, List[Tuple[str, np.ndarray]]] = defaultdict(list)
    for k, w in items:
        arr = np.ascontiguousarray(w, dtype=np.float32)
        if len(arr) < 400:
            arr = np.pad(arr, (0, 400 - len(arr)))
        by_len[len(arr)].append((k, arr))

    out: Dict[str, np.ndarray] = {}
    for L, grp in by_len.items():
        for i in range(0, len(grp), max_batch):
            chunk = grp[i : i + max_batch]
            ks = [c[0] for c in chunk]
            x = torch.from_numpy(np.stack([c[1] for c in chunk], axis=0)).to(device, non_blocking=True)
            e = model(x).float().cpu().numpy()
            e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
            for k, vec in zip(ks, e):
                out[k] = vec.astype(np.float32)
    return out


def extract_paths_exact_gpu(
    model: torch.nn.Module,
    items: Sequence[Tuple[str, Path]],
    device: torch.device,
    *,
    crop_sec: Optional[float] = None,
    max_sec: float = 16.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Load wavs from disk, optionally sustained-crop to crop_sec, extract exact zero-pad embeddings."""
    wavs: List[Tuple[str, np.ndarray]] = []
    durs: Dict[str, float] = {}
    max_samp = int(round(max_sec * 16000))
    for k, p in items:
        w, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if w.ndim > 1:
            w = w.mean(axis=-1)
        if int(sr) != 16000:
            from scipy.signal import resample_poly
            g = math.gcd(int(sr), 16000)
            w = resample_poly(w, 16000 // g, int(sr) // g).astype(np.float32)
        if crop_sec is not None:
            w = sustained_energy_crop(w, crop_sec=crop_sec, sr=16000)
        elif len(w) > max_samp:
            w = w[:max_samp]
        durs[k] = float(len(w)) / 16000.0
        wavs.append((k, w))
    embs = extract_wavs_batched_gpu(model, wavs, device=device, max_batch=32)
    return embs, durs


def evaluate_elem_all_modes(
    ta_en: pd.DataFrame,
    ta_te: pd.DataFrame,
    tc_par: pd.DataFrame,
    tc_ech: pd.DataFrame,
    embs: Dict[str, np.ndarray],
    mixed_cohort: np.ndarray,
    child_cohort: np.ndarray,
    top_k: int = 200,
) -> Dict[str, Any]:
    """Evaluate Elem-CrossLesson-v1 Track A + Track C across all 5 calibration modes."""
    spks_a, mat_a = build_enroll_centroids(ta_en, embs)
    spk_to_row = {s: i for i, s in enumerate(spks_a)}

    te_rows = [r for _, r in ta_te.iterrows() if r["clip_id"] in embs]
    te_mat = l2_norm_rows(np.stack([embs[r["clip_id"]] for r in te_rows], axis=0))
    te_spks = [str(r["student_id"]) for r in te_rows]
    te_durs = np.asarray([max(float(r.get("active_dur_sec", r.get("vad_speech_sec", 1.0))), 0.1) for r in te_rows], dtype=np.float64)
    te_bins = [str(r.get("dur_bin", "")) for r in te_rows]

    par_rows = [r for _, r in tc_par.iterrows() if r["clip_id"] in embs]
    par_mat = l2_norm_rows(np.stack([embs[r["clip_id"]] for r in par_rows], axis=0))
    par_durs = np.asarray([max(float(r.get("vad_speech_sec", 1.5)), 0.1) for r in par_rows], dtype=np.float64)

    ech_rows = [r for _, r in tc_ech.iterrows() if r["clip_id"] in embs]
    ech_mat = l2_norm_rows(np.stack([embs[r["clip_id"]] for r in ech_rows], axis=0))
    ech_durs = np.asarray([max(float(r.get("vad_speech_sec", 1.5)), 0.1) for r in ech_rows], dtype=np.float64)

    S_a_raw = (mat_a @ te_mat.T).astype(np.float64)
    S_par_raw = (mat_a @ par_mat.T).astype(np.float64)
    S_ech_raw = (mat_a @ ech_mat.T).astype(np.float64)

    n_e, n_t = S_a_raw.shape
    Y_a = np.zeros((n_e, n_t), dtype=np.int32)
    for j, sid in enumerate(te_spks):
        r = spk_to_row.get(sid)
        if r is not None:
            Y_a[r, j] = 1

    # Flatten metadata for Track A (for duration-conditioned CV calibration)
    en_spk_grid = np.repeat(np.asarray(spks_a), n_t)
    dur_grid = np.tile(te_durs, n_e)
    bin_grid = np.tile(np.asarray(te_bins), n_e)
    y_flat = Y_a.ravel()

    bin_order = ["<0.5s", "0.5-1.0s", "1.0-2.0s", "2.0-4.0s", "4.0-8.0s", ">=8.0s"]

    results: Dict[str, Any] = {}
    base_matrices: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for mode_name, cohort_use, cal_mode in (
        ("bare_cosine", mixed_cohort, "bare_cosine"),
        ("mixed_asnorm2400", mixed_cohort, "mixed_asnorm"),
        ("enroll_only_znorm", child_cohort, "enroll_only_znorm"),
        ("domain_matched_asnorm", child_cohort, "domain_matched_asnorm"),
    ):
        Sa = apply_score_calibration_matrix(S_a_raw, mat_a, te_mat, cohort_use, cal_mode, top_k=top_k)
        Sp = apply_score_calibration_matrix(S_par_raw, mat_a, par_mat, cohort_use, cal_mode, top_k=top_k)
        Se = apply_score_calibration_matrix(S_ech_raw, mat_a, ech_mat, cohort_use, cal_mode, top_k=top_k)
        base_matrices[mode_name] = (Sa, Sp, Se)

        pos_a = Sa[Y_a == 1]
        neg_child = Sa[Y_a == 0]
        tau95, tar95 = compute_tau_at_tar(pos_a, target_tar=0.95)
        m_a = compute_metrics_with_tau(y_flat, Sa.ravel())
        dur_summ = summarize_pooled_frr_at_far1(Sa.ravel(), y_flat, bin_grid, bin_order)

        results[mode_name] = {
            "track_a_eer_pct": round(float(m_a["eer"]), 3),
            "track_a_minDCF05": round(float(m_a["minDCF05"]), 5),
            "track_a_frr_at_far1_pct": round(float(m_a["frr_at_far1"]), 2),
            "tau_global_tar95": round(float(tau95), 5),
            "achieved_tar_pct": round(float(tar95), 2),
            "child_far_at_tar95_pct": round(float(np.mean(neg_child >= tau95) * 100.0), 3),
            "parent_far_at_tar95_pct": round(float(np.mean(Sp.ravel() >= tau95) * 100.0), 3),
            "echo_far_at_tar95_pct": round(float(np.mean(Se.ravel() >= tau95) * 100.0), 3),
            "duration_frr_at_global_far1": dur_summ,
        }

    # Mode 5: Duration-Conditioned Calibration (5-fold speaker-disjoint CV) on both bare_cosine and enroll_only_znorm
    for base_name in ("bare_cosine", "enroll_only_znorm"):
        Sa, Sp, Se = base_matrices[base_name]
        oof_a, cv_info = cross_validated_duration_calibration(
            Sa.ravel(), dur_grid, y_flat, en_spk_grid, n_folds=5
        )
        # Apply speaker-disjoint fold models to parent and echo matrices as well!
        uniq_spks = sorted(set(spks_a))
        k_folds = cv_info["n_folds"]
        spk_to_fold = {s: i % k_folds for i, s in enumerate(uniq_spks)}
        Sp_cal = np.empty_like(Sp)
        Se_cal = np.empty_like(Se)
        ld_par = np.log(np.maximum(par_durs, 0.1))
        ld_ech = np.log(np.maximum(ech_durs, 0.1))
        for i, s in enumerate(spks_a):
            fp = cv_info["fold_params"][spk_to_fold[s]]
            Sp_cal[i] = fp["a"] * Sp[i] + fp["b"] * ld_par + fp["c"]
            Se_cal[i] = fp["a"] * Se[i] + fp["b"] * ld_ech + fp["c"]

        pos_cal = oof_a[y_flat == 1]
        neg_child_cal = oof_a[y_flat == 0]
        tau95, tar95 = compute_tau_at_tar(pos_cal, target_tar=0.95)
        m_cal = compute_metrics_with_tau(y_flat, oof_a)
        dur_summ = summarize_pooled_frr_at_far1(oof_a, y_flat, bin_grid, bin_order)

        results[f"duration_cal_on_{base_name}"] = {
            "cv_params": {k: v for k, v in cv_info.items() if k != "fold_params"},
            "track_a_eer_pct": round(float(m_cal["eer"]), 3),
            "track_a_minDCF05": round(float(m_cal["minDCF05"]), 5),
            "track_a_frr_at_far1_pct": round(float(m_cal["frr_at_far1"]), 2),
            "tau_global_tar95": round(float(tau95), 5),
            "achieved_tar_pct": round(float(tar95), 2),
            "child_far_at_tar95_pct": round(float(np.mean(neg_child_cal >= tau95) * 100.0), 3),
            "parent_far_at_tar95_pct": round(float(np.mean(Sp_cal.ravel() >= tau95) * 100.0), 3),
            "echo_far_at_tar95_pct": round(float(np.mean(Se_cal.ravel() >= tau95) * 100.0), 3),
            "duration_frr_at_global_far1": dur_summ,
        }

    return results


def evaluate_50kids_varlen_all_modes(
    trials: Sequence[Tuple[int, str, str]],
    en_groups: Dict[str, List[str]],
    embs_en: Dict[str, np.ndarray],
    embs_by_dur: Dict[str, Dict[str, np.ndarray]],
    durs_by_dur: Dict[str, Dict[str, float]],
    mixed_cohort: np.ndarray,
    child_cohort: np.ndarray,
    top_k: int = 200,
) -> Dict[str, Any]:
    """Evaluate 50kids across {0.25s, 0.5s, 1.0s, Full} pooled for all 5 calibration modes."""
    spks = sorted(en_groups.keys())
    e_vecs = {}
    for s in spks:
        vs = [embs_en[u] for u in en_groups[s] if u in embs_en]
        if vs:
            v = np.mean(vs, axis=0)
            e_vecs[s] = (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float32)
    valid_spks = sorted(e_vecs.keys())
    E = l2_norm_rows(np.stack([e_vecs[s] for s in valid_spks], axis=0))
    spk_idx = {s: i for i, s in enumerate(valid_spks)}

    C_mix = l2_norm_rows(mixed_cohort)
    C_ch = l2_norm_rows(child_cohort)
    mu_e_mix, sd_e_mix = _topk_mean_std(E @ C_mix.T, top_k=top_k)
    mu_e_ch, sd_e_ch = _topk_mean_std(E @ C_ch.T, top_k=top_k)

    dur_order = ["0.25s", "0.5s", "1.0s", "Full"]
    all_raw, all_mix, all_zn, all_ch_as = [], [], [], []
    all_labs, all_durs, all_bkts, all_en_spks = [], [], [], []

    for bname in dur_order:
        em_t = embs_by_dur[bname]
        du_t = durs_by_dur[bname]
        t_keys = sorted(em_t.keys())
        t_idx = {k: i for i, k in enumerate(t_keys)}
        T = l2_norm_rows(np.stack([em_t[k] for k in t_keys], axis=0))
        mu_t_mix, sd_t_mix = _topk_mean_std(T @ C_mix.T, top_k=top_k)
        mu_t_ch, sd_t_ch = _topk_mean_std(T @ C_ch.T, top_k=top_k)

        valid = [(lab, spk_idx[k1], t_idx[k2], k1, du_t.get(k2, 1.0)) for lab, k1, k2 in trials if k1 in spk_idx and k2 in t_idx]
        labs = np.asarray([v[0] for v in valid], dtype=np.int32)
        ei = np.asarray([v[1] for v in valid], dtype=np.int32)
        ti = np.asarray([v[2] for v in valid], dtype=np.int32)
        en_s = [v[3] for v in valid]
        d_arr = np.asarray([v[4] for v in valid], dtype=np.float64)

        raw = np.sum(E[ei] * T[ti], axis=1, dtype=np.float64)
        mix_as = 0.5 * ((raw - mu_e_mix[ei]) / sd_e_mix[ei] + (raw - mu_t_mix[ti]) / sd_t_mix[ti])
        zn = (raw - mu_e_ch[ei]) / sd_e_ch[ei]
        ch_as = 0.5 * (zn + (raw - mu_t_ch[ti]) / sd_t_ch[ti])

        all_raw.append(raw)
        all_mix.append(mix_as)
        all_zn.append(zn)
        all_ch_as.append(ch_as)
        all_labs.append(labs)
        all_durs.append(d_arr)
        all_bkts.extend([bname] * len(labs))
        all_en_spks.extend(en_s)

    s_raw = np.concatenate(all_raw)
    s_mix = np.concatenate(all_mix)
    s_zn = np.concatenate(all_zn)
    s_ch_as = np.concatenate(all_ch_as)
    y_all = np.concatenate(all_labs)
    d_all = np.concatenate(all_durs)

    out: Dict[str, Any] = {}
    for m_name, sc in (
        ("bare_cosine", s_raw),
        ("mixed_asnorm2400", s_mix),
        ("enroll_only_znorm", s_zn),
        ("domain_matched_asnorm", s_ch_as),
    ):
        out[m_name] = summarize_pooled_frr_at_far1(sc, y_all, all_bkts, dur_order)

    for b_name, base_sc in (("bare_cosine", s_raw), ("enroll_only_znorm", s_zn)):
        oof, cv_info = cross_validated_duration_calibration(base_sc, d_all, y_all, all_en_spks, n_folds=5)
        summ = summarize_pooled_frr_at_far1(oof, y_all, all_bkts, dur_order)
        summ["cv_params"] = {k: v for k, v in cv_info.items() if k != "fold_params"}
        out[f"duration_cal_on_{b_name}"] = summ

    return out


def calibrate_nf_0913_enrollment_guard(
    spec_0913: Dict[str, Any],
    embs_913: Dict[str, np.ndarray],
    calibrator: BalancedAsNormCalibrator,
    top_k: int = 200,
) -> Dict[str, Any]:
    """Exact nf_0913 Child-vs-Adult Enrollment Guard calibration & margin sweep (fixing C-P1-4)."""
    if not spec_0913.get("available"):
        return {"available": False}

    # Collect unique student vs non-student (parent/echo) probes across all arms, plus enrollment clips
    seen_keys = set()
    student_deltas: List[float] = []
    nonstudent_deltas: List[float] = []
    by_case_deltas: Dict[str, List[float]] = defaultdict(list)
    per_arm_verify: Dict[str, Any] = {}

    for arm_name, arm in spec_0913["arms"].items():
        # Evaluate guard on every probe in this arm
        arm_stu, arm_non = [], []
        for pr in arm["probes"]:
            k = pr["key"]
            if k not in embs_913:
                continue
            g_res = evaluate_child_enrollment_guard(embs_913[k], calibrator, margin=0.05, top_k=top_k)
            delta = float(g_res["delta_child_minus_adult"])
            b = str(pr.get("binary") or "")
            mc = str(pr.get("manual_case") or "unknown")
            if b == "学生":
                arm_stu.append(delta)
            elif b == "非学生":
                arm_non.append(delta)
            if k not in seen_keys:
                seen_keys.add(k)
                by_case_deltas[f"{b}:{mc}"].append(delta)
                if b == "学生":
                    student_deltas.append(delta)
                elif b == "非学生":
                    nonstudent_deltas.append(delta)

        # Also evaluate verification on nf_0913 under bare_cosine vs enroll_only_znorm vs mixed_asnorm2400
        centroids = {}
        for sid, g_keys in arm["galleries"].items():
            vs = [embs_913[gk] for gk in g_keys if gk in embs_913]
            if vs:
                c = np.mean(vs, axis=0)
                centroids[sid] = (c / max(float(np.linalg.norm(c)), 1e-12)).astype(np.float32)

        trials_arm = []
        for pr in arm["probes"]:
            b = str(pr.get("binary") or "")
            if b not in ("学生", "非学生"):
                continue
            sid, k = pr["session_id"], pr["key"]
            if sid in centroids and k in embs_913:
                trials_arm.append((1 if b == "学生" else 0, sid, k))
        if trials_arm:
            en_map_arm = dict(centroids)
            embs_all = {**embs_913, **en_map_arm}
            child_sub = calibrator._group_arrays["child"]
            per_arm_verify[arm_name] = score_trials_with_modes(
                trials_arm, embs_all, calibrator.cohort_embs, child_sub, top_k=top_k
            )

    y = np.asarray([1] * len(student_deltas) + [0] * len(nonstudent_deltas), dtype=np.int32)
    # Higher delta = more child-like -> label 1 = student
    s = np.asarray(student_deltas + nonstudent_deltas, dtype=np.float64)
    auc = round(float(roc_auc_score(y, s)), 4) if (student_deltas and nonstudent_deltas) else float("nan")

    # Note: evaluate_child_enrollment_guard flags likely_adult_hijack when adult - child > margin,
    # i.e. delta_child_minus_adult < -margin!
    # Therefore negative margin (e.g. margin = -0.02 means delta < +0.02 flags hijack)!
    # Sweep threshold tau_delta where delta < tau_delta => hijack (equivalent to margin = -tau_delta)
    margin_sweep = []
    for tau_delta in (-0.05, -0.02, 0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
        margin_arg = round(-tau_delta, 4)
        stu_pass = sum(d >= tau_delta for d in student_deltas)
        non_block = sum(d < tau_delta for d in nonstudent_deltas)
        par_deltas = by_case_deltas.get("非学生:干扰人", [])
        par_block = sum(d < tau_delta for d in par_deltas)
        margin_sweep.append({
            "tau_delta_child_minus_adult": round(tau_delta, 4),
            "guard_margin_param": margin_arg,
            "student_pass": f"{stu_pass}/{len(student_deltas)}",
            "student_pass_pct": round(100.0 * stu_pass / max(1, len(student_deltas)), 2),
            "nonstudent_block": f"{non_block}/{len(nonstudent_deltas)}",
            "nonstudent_block_pct": round(100.0 * non_block / max(1, len(nonstudent_deltas)), 2),
            "parent_block": f"{par_block}/{len(par_deltas)}",
            "parent_block_pct": round(100.0 * par_block / max(1, len(par_deltas)), 2) if par_deltas else float("nan"),
        })

    # Choose optimal recommended tau_delta maximizing nonstudent_block subject to student_pass >= 90%
    valid_ops = [r for r in margin_sweep if r["student_pass_pct"] >= 90.0]
    best_op = max(valid_ops, key=lambda r: (r["nonstudent_block_pct"], r["student_pass_pct"])) if valid_ops else margin_sweep[0]

    return {
        "available": True,
        "n_unique_student_probes": len(student_deltas),
        "n_unique_nonstudent_probes": len(nonstudent_deltas),
        "guard_auc_child_vs_nonstudent": auc,
        "student_delta_stats": {
            "min": round(float(np.min(student_deltas)), 5),
            "p10": round(float(np.percentile(student_deltas, 10)), 5),
            "median": round(float(np.median(student_deltas)), 5),
            "mean": round(float(np.mean(student_deltas)), 5),
        } if student_deltas else {},
        "nonstudent_delta_stats": {
            "min": round(float(np.min(nonstudent_deltas)), 5),
            "median": round(float(np.median(nonstudent_deltas)), 5),
            "mean": round(float(np.mean(nonstudent_deltas)), 5),
            "max": round(float(np.max(nonstudent_deltas)), 5),
        } if nonstudent_deltas else {},
        "by_manual_case": {
            k: {"n": len(v), "min": round(min(v), 5), "median": round(float(np.median(v)), 5), "max": round(max(v), 5)}
            for k, v in sorted(by_case_deltas.items())
        },
        "margin_sweep": margin_sweep,
        "recommended_operating_point": best_op,
        "verification_by_arm": per_arm_verify,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="5-mode calibration, Z-Norm, duration calibration, and nf_0913 guard evaluation.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-json", type=Path, default=None, help="Optional explicit JSON report output path (default: <out-dir>/calibration_and_znorm_report.json)")
    ap.add_argument("--release-dir", type=Path, default=None, help="Override model release directory (default: V3.2 release dir, or V4 release dir with --v4)")
    ap.add_argument("--v4", action="store_true", help="Use V4 B6-vNext primary champion & ep4 preset (matched_cohort.npz)")
    ap.add_argument(
        "--model-specs",
        action="append",
        default=[],
        metavar="NAME=CKPT:COHORT",
        help="Repeatable custom model spec NAME=CKPT_PATH:COHORT_NPZ for V4/V5 runs (overrides preset)",
    )
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--update-extra-report", action="store_true", help="Also populate nf_0913_enrollment_guard in voices_3dspk_913_extra_report.json")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load benchmark metadata once
    print("[cal] Loading benchmark protocols...", flush=True)
    ta_en = pd.read_parquet(ELEM_V1_DIR / "track_a_enroll.parquet")
    ta_te = pd.read_parquet(ELEM_V1_DIR / "track_a_test.parquet")
    tc_par = pd.read_parquet(ELEM_V1_DIR / "track_c_parent.parquet")
    tc_ech = pd.read_parquet(ELEM_V1_DIR / "track_c_echo.parquet")

    # Collect unique Elem-CrossLesson-v1 clips
    elem_clips: Dict[str, Dict[str, Any]] = {}
    for df_part in (ta_en, ta_te, tc_par, tc_ech):
        for _, r in df_part.iterrows():
            cid = str(r["clip_id"])
            if cid not in elem_clips:
                elem_clips[cid] = r.to_dict()
    elem_wavs: List[Tuple[str, np.ndarray]] = []
    for cid, rec in sorted(elem_clips.items()):
        raw_w = load_mono_16k(str(rec["audio_path"]), target_sr=16000)
        ivs_str = rec.get("vad_intervals_json", "[]")
        ivs = json.loads(ivs_str) if isinstance(ivs_str, str) and ivs_str.strip() else []
        w = extract_speech_waveform(raw_w, ivs, sr=16000, max_sec=16.0)
        elem_wavs.append((cid, w))
    print(f"  Elem-CrossLesson-v1 clips prepared: {len(elem_wavs)}", flush=True)

    # 50kids
    k50_tr, k50_en_groups, k50_en_map, k50_te_map = load_50kids_production_protocol(ONLINE_50KIDS_ROOT)
    # 50kids clean mask (non-nan, non-pure-punct)
    clean_50_keys = set()
    for k, p in k50_te_map.items():
        txt_p = p.with_name(p.stem + "_student_content.txt")
        txt = txt_p.read_text(encoding="utf-8", errors="ignore").strip() if txt_p.exists() else ""
        if txt.lower() not in ("", "nan", "none", "null") and re.search(r"[\u4e00-\u9fffA-Za-z0-9]", txt):
            clean_50_keys.add(k)
    k50_clean_tr = [(lab, k1, k2) for lab, k1, k2 in k50_tr if k2 in clean_50_keys]
    print(f"  50kids: full={len(k50_te_map)} clips ({len(k50_tr)} trials), clean={len(clean_50_keys)} clips ({len(k50_clean_tr)} trials)", flush=True)

    # Adult benchmarks: Vox1-O, 3DSpk-Device, CN-Celeb.E
    vox_proto = resolve_protocol(VOX1_ROOT, "O")
    vox_tr, vox_map = load_vox1_protocol_trials(vox_proto, VOX1_ROOT / "wav")
    td_tr, td_map = load_3dspeaker_trials(THREED_ROOT / "trials_cross_device", THREED_ROOT / "test")
    cnc_ds, cnc_tr, cnc_en_groups = load_cnceleb(CNCELEB_ROOT, mode='avg')
    cnc_items = sorted(zip(cnc_ds.keys, cnc_ds.paths))
    spec_0913 = load_nf_0913_classroom(NF_0913_ROOT)
    print(f"  Vox1-O={len(vox_map)} wavs, 3DSpk-Dev={len(td_map)} wavs, CN-Celeb.E={len(cnc_items)} wavs, nf_0913={len(spec_0913.get('wav_map', {}))} wavs", flush=True)

    eff_release_dir, models_spec = resolve_model_specs(
        release_dir=args.release_dir,
        v4=bool(args.v4),
        model_specs=args.model_specs,
    )

    report: Dict[str, Any] = {
        "generated_at_utc": utc_now_iso(),
        "top_k": int(args.top_k),
        "modes": [
            "bare_cosine",
            "mixed_asnorm2400",
            "enroll_only_znorm",
            "domain_matched_asnorm",
            "duration_cal_on_bare_cosine",
            "duration_cal_on_enroll_only_znorm",
        ],
        "models": {},
    }

    for name, ckpt_path, asnorm_npz in models_spec:
        tm0 = time.time()
        print(f"\n[cal] === Model: {name} ===", flush=True)
        cal = BalancedAsNormCalibrator.load(asnorm_npz, top_k=args.top_k)
        mixed_cohort = cal.cohort_embs
        child_cohort = cal._group_arrays["child"]
        adult_cohort = cal._group_arrays["adult"]
        print(f"  Cohort loaded: total={mixed_cohort.shape[0]} (child={child_cohort.shape[0]}, adult={adult_cohort.shape[0]})", flush=True)

        model = load_b6_any_checkpoint(ckpt_path, DEFAULT_CFG, device)

        # 1. Elem-CrossLesson-v1
        embs_elem = extract_wavs_batched_gpu(model, elem_wavs, device=device, max_batch=32)
        elem_res = evaluate_elem_all_modes(ta_en, ta_te, tc_par, tc_ech, embs_elem, mixed_cohort, child_cohort, top_k=args.top_k)
        print(f"  [Elem] bare={elem_res['bare_cosine']['track_a_eer_pct']:.2f}% (Par={elem_res['bare_cosine']['parent_far_at_tar95_pct']:.2f}%), "
              f"mixAS={elem_res['mixed_asnorm2400']['track_a_eer_pct']:.2f}% (Par={elem_res['mixed_asnorm2400']['parent_far_at_tar95_pct']:.2f}%), "
              f"enZ={elem_res['enroll_only_znorm']['track_a_eer_pct']:.2f}% (Par={elem_res['enroll_only_znorm']['parent_far_at_tar95_pct']:.2f}%), "
              f"chAS={elem_res['domain_matched_asnorm']['track_a_eer_pct']:.2f}% (Par={elem_res['domain_matched_asnorm']['parent_far_at_tar95_pct']:.2f}%)", flush=True)

        # 2. 50kids (Full + Clean + {0.25s, 0.5s, 1.0s, Full} pooled duration calibration)
        e_50_en, _ = extract_paths_exact_gpu(model, sorted(k50_en_map.items()), device=device)
        e_50_full, d_50_full = extract_paths_exact_gpu(model, sorted(k50_te_map.items()), device=device)
        e_50_025, d_50_025 = extract_paths_exact_gpu(model, sorted(k50_te_map.items()), device=device, crop_sec=0.25)
        e_50_050, d_50_050 = extract_paths_exact_gpu(model, sorted(k50_te_map.items()), device=device, crop_sec=0.50)
        e_50_100, d_50_100 = extract_paths_exact_gpu(model, sorted(k50_te_map.items()), device=device, crop_sec=1.00)

        embs_50_merged = {**e_50_en, **e_50_full}
        k50_full_modes = score_trials_with_modes(k50_tr, embs_50_merged, mixed_cohort, child_cohort, enroll_groups=k50_en_groups, top_k=args.top_k)
        k50_clean_modes = score_trials_with_modes(k50_clean_tr, embs_50_merged, mixed_cohort, child_cohort, enroll_groups=k50_en_groups, top_k=args.top_k)
        k50_varlen_cal = evaluate_50kids_varlen_all_modes(
            k50_tr,
            k50_en_groups,
            e_50_en,
            {"0.25s": e_50_025, "0.5s": e_50_050, "1.0s": e_50_100, "Full": e_50_full},
            {"0.25s": d_50_025, "0.5s": d_50_050, "1.0s": d_50_100, "Full": d_50_full},
            mixed_cohort,
            child_cohort,
            top_k=args.top_k,
        )
        print(f"  [50kids Full] bare={k50_full_modes['bare_cosine']['eer']:.2f}% (FAR95={k50_full_modes['bare_cosine']['far_at_tar95']:.1f}%), "
              f"enZ={k50_full_modes['enroll_only_znorm']['eer']:.2f}% (FAR95={k50_full_modes['enroll_only_znorm']['far_at_tar95']:.1f}%), "
              f"chAS={k50_full_modes['domain_matched_asnorm']['eer']:.2f}% (FAR95={k50_full_modes['domain_matched_asnorm']['far_at_tar95']:.1f}%)", flush=True)
        print(f"  [50kids Clean] bare={k50_clean_modes['bare_cosine']['eer']:.2f}% (FAR95={k50_clean_modes['bare_cosine']['far_at_tar95']:.1f}%), "
              f"enZ={k50_clean_modes['enroll_only_znorm']['eer']:.2f}% (FAR95={k50_clean_modes['enroll_only_znorm']['far_at_tar95']:.1f}%)", flush=True)

        # 3. Adult benchmarks: Vox1-O, 3DSpk-Device, CN-Celeb.E
        e_vox = extract_embeddings_ddp(model, sorted(vox_map.items()), device, 0, 1, crop_sec=None, num_workers=8, crop_mode='onset')
        vox_modes = score_trials_with_modes(vox_tr, e_vox, mixed_cohort, adult_cohort, top_k=args.top_k)
        print(f"  [Vox1-O] bare={vox_modes['bare_cosine']['eer']:.3f}%, mixAS={vox_modes['mixed_asnorm2400']['eer']:.3f}%, "
              f"enZ={vox_modes['enroll_only_znorm']['eer']:.3f}%, adAS={vox_modes['domain_matched_asnorm']['eer']:.3f}%", flush=True)

        e_td = extract_embeddings_ddp(model, sorted(td_map.items()), device, 0, 1, crop_sec=None, num_workers=8, crop_mode='onset')
        td_modes = score_trials_with_modes(td_tr, e_td, mixed_cohort, adult_cohort, top_k=args.top_k)
        print(f"  [3DSpk-Dev] bare={td_modes['bare_cosine']['eer']:.3f}%, mixAS={td_modes['mixed_asnorm2400']['eer']:.3f}%, "
              f"enZ={td_modes['enroll_only_znorm']['eer']:.3f}%, adAS={td_modes['domain_matched_asnorm']['eer']:.3f}%", flush=True)

        e_cnc = extract_embeddings_ddp(model, cnc_items, device, 0, 1, crop_sec=None, num_workers=8, crop_mode='onset')
        cnc_modes = score_trials_with_modes(cnc_tr, e_cnc, mixed_cohort, adult_cohort, enroll_groups=cnc_en_groups, top_k=args.top_k)
        print(f"  [CN-Celeb.E] bare={cnc_modes['bare_cosine']['eer']:.3f}%, mixAS={cnc_modes['mixed_asnorm2400']['eer']:.3f}%, "
              f"enZ={cnc_modes['enroll_only_znorm']['eer']:.3f}%, adAS={cnc_modes['domain_matched_asnorm']['eer']:.3f}%", flush=True)

        # 4. nf_0913 Child-Enrollment Guard Calibration (C-P1-4)
        e_913, _ = extract_paths_exact_gpu(model, sorted(spec_0913["wav_map"].items()), device=device)
        guard_res = calibrate_nf_0913_enrollment_guard(spec_0913, e_913, cal, top_k=args.top_k)
        print(f"  [nf_0913 Guard] AUC={guard_res['guard_auc_child_vs_nonstudent']:.4f}, "
              f"rec_op={guard_res['recommended_operating_point']}", flush=True)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        report["models"][name] = {
            "elapsed_sec": round(time.time() - tm0, 2),
            "elem_crosslesson_v1": elem_res,
            "50kids_full": k50_full_modes,
            "50kids_clean": k50_clean_modes,
            "50kids_varlen_duration_calibration": k50_varlen_cal,
            "vox1_o": vox_modes,
            "3dspk_device": td_modes,
            "cnceleb_e": cnc_modes,
            "nf_0913_enrollment_guard": guard_res,
        }

    report["total_elapsed_sec"] = round(time.time() - t0, 2)
    rep_path = Path(args.out_json) if args.out_json is not None else (out_dir / "calibration_and_znorm_report.json")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[cal] Saved full report -> {rep_path} ({report['total_elapsed_sec']:.1f}s)", flush=True)

    if args.update_extra_report:
        extra_p = eff_release_dir / "voices_3dspk_913_extra_report.json"
        if extra_p.exists():
            extra = json.loads(extra_p.read_text(encoding="utf-8"))
            for name in report["models"]:
                if name in extra:
                    extra[name]["nf_0913_enrollment_guard"] = report["models"][name]["nf_0913_enrollment_guard"]
            extra_p.write_text(json.dumps(extra, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[cal] Populated nf_0913_enrollment_guard in {extra_p}", flush=True)


if __name__ == "__main__":
    main()
