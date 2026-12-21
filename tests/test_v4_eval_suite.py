#!/usr/bin/env python3
"""Unit tests for Route 2B Evaluation Suite Fixes (C-P0-1..3, C-P1-1..4, C-P2-1..2)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

REPO_ROOT = Path("/root/code/github_repos/redimnet2-fork")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.varlen_eval.build_elem_crosslesson_v2 import (
    mix_at_sir_db,
    select_track_a_v2_unbiased,
)
from tools.varlen_eval.build_v32_balanced_asnorm_and_verify import (
    ELEM_BENCH_DIR,
    collect_elem_forbidden_sets,
)
from tools.varlen_eval.eval_calibration_and_znorm import (
    apply_score_calibration_matrix,
    cross_validated_duration_calibration,
    fit_duration_logistic_calibration,
)
from tools.varlen_eval.varlen_benchmark_suite import (
    LOW_N_POS_THRESHOLD,
    THREED_VARLEN_DURATIONS,
    apply_whisper_attenuation,
    assert_stress_transform_not_noop,
    bootstrap_eer_ci_95,
    classify_50kids_clip_quality,
    classify_nf_0928_probe_gt,
    compute_metrics_with_tau,
    evaluate_nf_0928_classroom,
    filter_eligible_trials,
    partition_50kids_trials,
    score_pooled_varlen,
    wilson_ci_95,
)


def test_cp0_2_whisper_physical_degradation_not_noop():
    sr = 16000
    t = np.linspace(0.0, 2.0, 2 * sr, dtype=np.float32)
    # Typical -27 dBFS classroom speech RMS (~0.045) with speech-like harmonics
    clean = 0.045 * (0.6 * np.sin(2 * np.pi * 260 * t) + 0.3 * np.sin(2 * np.pi * 1200 * t) + 0.1 * np.sin(2 * np.pi * 2800 * t))
    clean = clean.astype(np.float32)

    w1 = apply_whisper_attenuation(clean, gain_db=-15.0, sr=sr, seed=123)
    w2 = apply_whisper_attenuation(clean, gain_db=-15.0, sr=sr, seed=123)
    w3 = apply_whisper_attenuation(clean, gain_db=-15.0, sr=sr, seed=456)
    assert np.array_equal(w1, w2)
    assert not np.array_equal(w1, w3)
    assert w1.dtype == np.float32 and len(w1) == len(clean)

    # Normalized waveform correlation must NOT be 1.0 (not canceled by NormalizeAudio)
    c_clean = (clean - clean.mean()) / (clean.std() + 1e-8)
    c_whisp = (w1 - w1.mean()) / (w1.std() + 1e-8)
    corr = float(np.dot(c_clean, c_whisp) / len(c_clean))
    assert corr < 0.90, f"Expected real low-SNR + spectral tilt perturbation, got corr={corr}"

    # No-Op guard passes below 0.995 and raises at >= 0.995 or NaN
    assert_stress_transform_not_noop(0.75, max_cos_threshold=0.995, transform_name="whisper_minus15db")
    with pytest.raises(RuntimeError):
        assert_stress_transform_not_noop(0.999, max_cos_threshold=0.995, transform_name="whisper_minus15db")
    with pytest.raises(RuntimeError):
        assert_stress_transform_not_noop(float("nan"), max_cos_threshold=0.995, transform_name="whisper_minus15db")


def test_cp0_3_parquet_zero_leak_guard(tmp_path):
    # Empty dir MUST raise AssertionError (can never silently pass on empty forbidden_paths)
    with pytest.raises(AssertionError):
        collect_elem_forbidden_sets(tmp_path)

    # Synthetic parquet manifest should be loaded cleanly
    df = pd.DataFrame({
        "audio_path": ["/tmp/fake_eval/a.wav", "/tmp/fake_eval/b.wav"],
        "real_path": ["/tmp/fake_eval/a.wav", "/tmp/fake_eval/b.wav"],
        "student_id": ["stu_101", "stu_102"],
    })
    df.to_parquet(tmp_path / "track_a_enroll.parquet", index=False)
    fp, frp, fuid = collect_elem_forbidden_sets(tmp_path)
    assert len(fp) == 2 and len(frp) == 2 and fuid == {"stu_101", "stu_102"}

    # Verify real Elem-CrossLesson-v1 directory on disk if available
    if ELEM_BENCH_DIR.exists():
        rp, rrp, ruid = collect_elem_forbidden_sets(ELEM_BENCH_DIR)
        assert len(rp) > 1000
        assert len(ruid) > 100


def test_cp0_1_and_3_enroll_only_znorm_and_duration_calibration():
    rng = np.random.RandomState(42)
    # 1. Verify enroll_only_znorm does NOT depend on test-side cohort std (no parent sd_t inflation)
    E = rng.randn(5, 32).astype(np.float32)
    T = rng.randn(8, 32).astype(np.float32)
    C = rng.randn(100, 32).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    S_raw = E @ T.T
    S_zn = apply_score_calibration_matrix(S_raw, E, T, C, mode="enroll_only_znorm", top_k=20)
    # Perturbing test_mat passed for stats (keeping S_raw fixed) MUST NOT change enroll_only_znorm!
    T_other = rng.randn(8, 32).astype(np.float32)
    T_other /= np.linalg.norm(T_other, axis=1, keepdims=True)
    S_zn2 = apply_score_calibration_matrix(S_raw, E, T_other, C, mode="enroll_only_znorm", top_k=20)
    assert np.allclose(S_zn, S_zn2, atol=1e-6)

    # 2. Duration-conditioned calibration improves short-utterance FRR@FAR1% under duration shift
    n_spks = 20
    scores_l, durs_l, labs_l, grps_l = [], [], [], []
    for s_idx in range(n_spks):
        for dur, shift in ((0.25, -0.22), (0.5, -0.12), (1.0, -0.04), (3.0, 0.0)):
            # Positive trials shifted down on short durations
            pos = rng.normal(loc=0.55 + shift, scale=0.06, size=10)
            neg = rng.normal(loc=0.10 + 0.25 * shift, scale=0.08, size=40)
            scores_l.extend(pos.tolist() + neg.tolist())
            durs_l.extend([dur] * 50)
            labs_l.extend([1] * 10 + [0] * 40)
            grps_l.extend([f"spk_{s_idx}"] * 50)
    sc = np.asarray(scores_l, dtype=np.float64)
    du = np.asarray(durs_l, dtype=np.float64)
    yb = np.asarray(labs_l, dtype=np.int32)
    a, b, c = fit_duration_logistic_calibration(sc, du, yb)
    assert a > 0.0 and b < 0.0, f"Expected a>0, b<0 (boost short clips), got a={a}, b={b}"
    oof, info = cross_validated_duration_calibration(sc, du, yb, grps_l, n_folds=5)
    assert info["n_folds"] == 5 and oof.shape == sc.shape
    m_raw = compute_metrics_with_tau(yb, sc)
    m_cal = compute_metrics_with_tau(yb, oof)
    # 0.25s FRR at global FAR1% must drop sharply after duration calibration
    mask025 = du == 0.25
    frr_raw_025 = float(np.mean(sc[mask025 & (yb == 1)] < m_raw["tau_far1"]))
    frr_cal_025 = float(np.mean(oof[mask025 & (yb == 1)] < m_cal["tau_far1"]))
    assert frr_cal_025 < frr_raw_025 - 0.15


def test_cp1_1_nf_0928_clean_vs_raw_separation():
    assert classify_nf_0928_probe_gt({"analysis_status": "single_speaker", "decision": "accept", "llm_judge": "正确/正确"}) == "verified_student"
    assert classify_nf_0928_probe_gt({"analysis_status": "single_speaker", "decision": "reject_mismatch", "llm_judge": "正确/正确"}) == "verified_student"
    assert classify_nf_0928_probe_gt({"analysis_status": "no_speech", "decision": "reject_mismatch", "llm_judge": ""}) == "contaminated_no_speech_or_insuff"
    assert classify_nf_0928_probe_gt({"analysis_status": "insufficient_speech", "decision": "reject_mismatch", "llm_judge": "正确/正确"}) == "contaminated_no_speech_or_insuff"
    assert classify_nf_0928_probe_gt({"analysis_status": "not_analyzed(auto accept before registration)", "decision": "auto_accept_before_registration", "llm_judge": "正确/正确"}) == "unreviewed_auto_accept"
    assert classify_nf_0928_probe_gt({"analysis_status": "single_speaker", "decision": "reject_mismatch", "llm_judge": "递进引导/不知道"}) == "unverified_reject_mismatch"

    # Build tiny synthetic 2-session 9.28 spec with clean + contaminated <0.5s probes
    e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    noise = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    spec = {
        "available": True,
        "galleries": {"s1": ["g1"], "s2": ["g2"]},
        "probes": [
            {"key": "p1_ok", "session_id": "s1", "analysis_status": "single_speaker", "decision": "accept", "llm_judge": "正确/正确"},
            {"key": "p2_ok", "session_id": "s2", "analysis_status": "single_speaker", "decision": "accept", "llm_judge": "正确/正确"},
            {"key": "p1_dirty", "session_id": "s1", "analysis_status": "insufficient_speech", "decision": "reject_mismatch", "llm_judge": ""},
            {"key": "p2_auto", "session_id": "s2", "analysis_status": "not_analyzed(auto)", "decision": "auto_accept_before_registration", "llm_judge": ""},
        ],
    }
    embs = {"g1": e1, "g2": e2, "p1_ok": e1, "p2_ok": e2, "p1_dirty": noise, "p2_auto": noise}
    durs = {"p1_ok": 0.35, "p2_ok": 0.40, "p1_dirty": 0.30, "p2_auto": 0.35}
    res = evaluate_nf_0928_classroom(spec, embs, embs, durs)
    assert res["nf_0928_raw"]["n_probes"] == 4
    assert res["nf_0928_clean"]["n_probes"] == 2
    assert res["nf_0928_clean"]["per_active_bin"]["<0.5s"]["eer"] == 0.0
    assert res["nf_0928_raw"]["per_active_bin"]["<0.5s"]["eer"] > 0.0
    assert res["probe_gt_breakdown"]["lt_0.5s"]["verified_student"] == 2


def test_cp1_2_50kids_clean_vs_dirty_partition(tmp_path):
    files = {
        "k1::a.wav": "hello apple",
        "k1::b.wav": "你好世界",
        "k1::c.wav": "a 小写 a",
        "k1::d.wav": "nan",
        "k1::e.wav": "...",
        "k1::f.wav": "hello",
    }
    test_map = {}
    for k, txt in files.items():
        wp = tmp_path / k.replace("::", "_")
        wp.write_bytes(b"")
        wp.with_name(wp.stem + "_student_content.txt").write_text(txt, encoding="utf-8")
        test_map[k] = wp

    assert classify_50kids_clip_quality(test_map["k1::a.wav"])["content_category"] == "en_only"
    assert classify_50kids_clip_quality(test_map["k1::b.wav"])["content_category"] == "zh_only"
    assert classify_50kids_clip_quality(test_map["k1::c.wav"])["content_category"] == "code_switch"
    assert not classify_50kids_clip_quality(test_map["k1::d.wav"])["is_clean"]
    assert not classify_50kids_clip_quality(test_map["k1::e.wav"])["is_clean"]

    trials = [(1, "k1", k) for k in files]
    act_durs = {k: (0.10 if k == "k1::f.wav" else 1.5) for k in files}
    subsets, counts = partition_50kids_trials(trials, test_map, active_durs=act_durs, min_clean_active_sec=0.25)
    assert len(subsets["50kids_full"]) == 6
    assert len(subsets["50kids_clean"]) == 3
    assert len(subsets["50kids_en_only"]) == 1
    assert len(subsets["50kids_zh_only"]) == 1
    assert len(subsets["50kids_code_switch"]) == 1
    assert len(subsets["50kids_dirty_or_nan"]) == 3  # nan + ... + <0.25s


def test_cp1_3_elem_v2_unbiased_selection_and_sir_mix():
    # 1. SIR mixing produces exact RMS ratio
    sr = 16000
    t = np.linspace(0, 1.0, sr, dtype=np.float32)
    tgt = 0.2 * np.sin(2 * np.pi * 300 * t)
    intf = 0.2 * np.sin(2 * np.pi * 850 * t)
    for sir in (0.0, 5.0, 10.0):
        m = mix_at_sir_db(tgt, intf, sir_db=sir, seed=1)
        # Project onto orthogonal tones to measure exact achieved SIR
        a_t = abs(float(np.mean(m * np.sin(2 * np.pi * 300 * t))))
        a_i = abs(float(np.mean(m * np.sin(2 * np.pi * 850 * t))))
        got_sir = 20.0 * math.log10(a_t / max(a_i, 1e-12))
        assert abs(got_sir - sir) < 0.25, f"SIR mismatch: target={sir}, got={got_sir}"

    # 2. select_track_a_v2_unbiased fixes <0.5s adult/male bypass and enforces quarantined_uids
    rows = []
    embs = []
    base = np.zeros(16, dtype=np.float32); base[0] = 1.0
    for i in range(6):
        is_en = i < 3
        rows.append({
            "clip_id": f"c_{i}", "student_id": "stuA", "lesson_key": "L1" if is_en else "L2",
            "session_id": "S1" if is_en else "S2", "date": "20260315" if is_en else "20260520",
            "audio_path": f"/tmp/a_{i}.wav", "vad_speech_sec": 1.5 if i < 4 else 0.35,
            "pred_age": 10.0 if i < 5 else 42.0,  # clip 5 is <0.5s adult -> MUST be dropped!
            "pred_gender": "female" if i != 4 else "male",  # clip 4 is <0.5s male -> MUST be dropped!
            "is_echo": False, "e_lt300": 0.25, "whole_rms_db": -22.0,
            "has_rttm": True, "is_single_spk_non_ov": True, "valid_emb": True,
        })
        embs.append(base.copy())
    df = pd.DataFrame(rows)
    E_m = np.stack(embs, axis=0)
    mu_m = np.zeros(16, dtype=np.float32)
    en_df, te_df, st = select_track_a_v2_unbiased(df, E_m, mu_m)
    assert st["zero_soup50_gating"] is True
    assert st["subsec_adult_male_filter_applied"] is True
    assert len(en_df) == 3
    # Only clip 3 (1.5s female child) should survive; clips 4 (<0.5s male) & 5 (<0.5s age=42) MUST be dropped!
    assert list(te_df["clip_id"]) == ["c_3"]
    # Quarantined student must be completely excluded
    en_q, te_q, _ = select_track_a_v2_unbiased(df, E_m, mu_m, quarantined_uids={"stuA"})
    assert len(en_q) == 0 and len(te_q) == 0


def test_cp2_1_and_2_statistical_rigor_and_3dspk_max_dur():
    # Wilson CI & bootstrap CI & low_n_warning
    lo, hi = wilson_ci_95(5, 20)
    assert 0.0 <= lo < 25.0 < hi <= 100.0

    rng = np.random.RandomState(7)
    y_small = np.array([1] * 20 + [0] * 80, dtype=np.int32)
    s_small = np.concatenate([rng.normal(0.6, 0.2, 20), rng.normal(0.2, 0.2, 80)])
    m_small = compute_metrics_with_tau(y_small, s_small, compute_bootstrap_ci=True)
    assert m_small["n_pos"] == 20 and m_small["n_neg"] == 80
    assert m_small["low_n_warning"] is True
    assert m_small["eer_ci95_lo"] <= m_small["eer"] <= m_small["eer_ci95_hi"]
    blo, bhi = bootstrap_eer_ci_95(y_small, s_small, n_boot=100, seed=7)
    assert 0.0 <= blo <= bhi <= 100.0

    y_big = np.array([1] * LOW_N_POS_THRESHOLD + [0] * 200, dtype=np.int32)
    s_big = np.concatenate([rng.normal(0.6, 0.15, LOW_N_POS_THRESHOLD), rng.normal(0.1, 0.15, 200)])
    m_big = compute_metrics_with_tau(y_big, s_big)
    assert m_big["low_n_warning"] is False

    spv = score_pooled_varlen({"small": (s_small, y_small), "big": (s_big, y_big)})
    assert spv["per_bucket_at_global_tau"]["small"]["low_n_warning"] is True
    assert spv["per_bucket_at_global_tau"]["big"]["low_n_warning"] is False

    # C-P2-2: 3DSpeaker max_dur=4.0s -> 5.0s and 8.0s explicitly marked not_applicable_max_dur_4s
    assert any(lbl == "3.5s" for lbl, _ in THREED_VARLEN_DURATIONS)
    tr = [(1, "e1", "t1"), (0, "e1", "t2")]
    durs = {"e1": 3.8, "t1": 4.0, "t2": 3.6}
    kept5, info5 = filter_eligible_trials(tr, durs, target_sec=5.0)
    assert len(kept5) == 0 and info5["status"] == "not_applicable_max_dur_4s"
    kept8, info8 = filter_eligible_trials(tr, durs, target_sec=8.0)
    assert len(kept8) == 0 and info8["status"] == "not_applicable_max_dur_4s"
    kept35, info35 = filter_eligible_trials(tr, durs, target_sec=3.5)
    assert len(kept35) == 2 and info35["status"] == "ok"


def test_eval_calibration_and_znorm_cli_model_spec_resolution():
    from tools.varlen_eval.eval_calibration_and_znorm import (
        RELEASE_DIR,
        V4_RELEASE_DIR,
        build_arg_parser,
        resolve_model_specs,
    )

    ap = build_arg_parser()
    # Default preserves V3.2 behavior
    args_default = ap.parse_args([])
    rdir, specs = resolve_model_specs(
        release_dir=args_default.release_dir,
        v4=args_default.v4,
        model_specs=args_default.model_specs,
    )
    assert rdir == RELEASE_DIR
    assert [s[0] for s in specs] == ["v32_soup_55_30_e1_15_s2", "v32_ep3"]

    # --v4 preset switches cleanly to V4 release dir and matched_cohort.npz
    args_v4 = ap.parse_args(["--v4", "--out-json", "/tmp/v4_cal.json"])
    rdir_v4, specs_v4 = resolve_model_specs(
        release_dir=args_v4.release_dir,
        v4=args_v4.v4,
        model_specs=args_v4.model_specs,
    )
    assert rdir_v4 == V4_RELEASE_DIR
    assert args_v4.out_json == Path("/tmp/v4_cal.json")
    assert [s[0] for s in specs_v4] == ["v4_b6vnext_soup_60ep4_40ep3_exactbn", "v4_b6vnext_ep4"]
    assert specs_v4[0][2].name.endswith(".matched_cohort.npz")

    # --model-specs supports custom V4/V5 runs relative to --release-dir
    args_custom = ap.parse_args([
        "--release-dir", "/tmp/v5_rel",
        "--model-specs", "v5_champ=v5.pt:v5.matched_cohort.npz",
    ])
    rdir_c, specs_c = resolve_model_specs(
        release_dir=args_custom.release_dir,
        v4=args_custom.v4,
        model_specs=args_custom.model_specs,
    )
    assert rdir_c == Path("/tmp/v5_rel")
    assert specs_c == [("v5_champ", Path("/tmp/v5_rel/v5.pt"), Path("/tmp/v5_rel/v5.matched_cohort.npz"))]
