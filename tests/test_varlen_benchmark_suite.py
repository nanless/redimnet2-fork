#!/usr/bin/env python3
"""Unit tests for the True Variable-Length 5-Tier Voiceprint Evaluation Suite."""

from __future__ import annotations

import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import pytest
import soundfile as sf

from tools.varlen_eval.varlen_benchmark_suite import (
    KESPEECH_ROOT,
    NATURAL_ACTIVE_BINS,
    NF_0913_ROOT,
    NF_0928_ROOT,
    SAMROMUR_ROOT,
    ShrinkZCACalibrator,
    apply_edge_fade,
    apply_rtc_zero_pad_50pct,
    apply_whisper_attenuation,
    assign_natural_duration_bin,
    build_concatenated_long_clips,
    compute_active_duration_sec,
    crop_vad_phrase,
    evaluate_nf_0913_classroom,
    evaluate_nf_0928_classroom,
    filter_eligible_items,
    filter_eligible_trials,
    load_kespeech_sv_protocol,
    load_nf_0913_classroom,
    load_nf_0928_classroom,
    load_samromur_child_devtest,
    sample_continuous_varlen_durations,
    score_cartesian_enroll_test,
    score_natural_duration_bins,
    score_pooled_varlen,
    trim_silence_65db,
)


def test_score_pooled_varlen_single_threshold_and_drift_detection():
    rng = np.random.RandomState(123)
    # Full bucket: well-separated around tau ~ 0.50
    s_full_pos = rng.normal(0.75, 0.06, size=400)
    s_full_neg = rng.normal(0.25, 0.06, size=1200)
    s_full = np.concatenate([s_full_pos, s_full_neg])
    y_full = np.concatenate([np.ones(400, dtype=np.int32), np.zeros(1200, dtype=np.int32)])

    # Short 0.25s bucket: shifted downward by -0.20 (low own EER, high FRR under global tau!)
    s_short_pos = rng.normal(0.50, 0.06, size=400)
    s_short_neg = rng.normal(0.05, 0.06, size=1200)
    s_short = np.concatenate([s_short_pos, s_short_neg])
    y_short = np.concatenate([np.ones(400, dtype=np.int32), np.zeros(1200, dtype=np.int32)])

    # Empty 8.0s bucket (should not crash)
    s_empty = np.zeros(0, dtype=np.float64)
    y_empty = np.zeros(0, dtype=np.int32)

    out = score_pooled_varlen({
        "0.25s": (s_short, y_short),
        "Full": (s_full, y_full),
        "8.0s": (s_empty, y_empty),
    })

    for k in (
        "pooled_eer_pct",
        "pooled_mindcf05",
        "pooled_mindcf01",
        "pooled_far_at_tar95_pct",
        "pooled_frr_at_far1_pct",
        "tau_global_eer",
        "tau_global_far1",
    ):
        assert k in out and np.isfinite(out[k]), f"Missing/non-finite {k}: {out}"

    assert out["total_trials"] == 3200
    assert out["total_pos"] == 800
    assert out["total_neg"] == 2400

    pb = out["per_bucket_at_global_tau"]
    assert set(pb.keys()) == {"0.25s", "Full", "8.0s"}
    assert pb["0.25s"]["n_trials"] == 1600
    assert pb["Full"]["n_trials"] == 1600
    assert pb["8.0s"]["n_trials"] == 0
    assert math.isnan(pb["8.0s"]["frr_at_global_eer"])

    # Because 0.25s positives sit lower than Full positives, under ONE global tau,
    # 0.25s must suffer higher FRR than Full while Full suffers higher FAR than 0.25s
    assert pb["0.25s"]["frr_at_global_eer"] > pb["Full"]["frr_at_global_eer"]
    assert pb["Full"]["far_at_global_eer"] > pb["0.25s"]["far_at_global_eer"]
    # Pooled EER must be worse than each bucket's individual EER due to threshold drift
    assert out["pooled_eer_pct"] > pb["Full"]["bucket_eer_pct"]

    with pytest.raises(ValueError):
        score_pooled_varlen({"bad": (np.zeros(5), np.zeros(4, dtype=np.int32))})


def test_crop_vad_phrase_trims_silence_snaps_to_valley_and_fades():
    sr = 16000
    # Construct: 0.40s digital zeros + 1.08s tone + 0.04s silence valley + 0.80s tone + 0.30s digital zeros
    # After trim (~10ms pad on each side), valley sits near 1.09s..1.13s (within +150ms of target_sec=1.0s)
    t1 = np.linspace(0.0, 1.08, int(1.08 * sr), dtype=np.float32)
    t2 = np.linspace(0.0, 0.80, int(0.80 * sr), dtype=np.float32)
    lead_zero = np.zeros(int(0.40 * sr), dtype=np.float32)
    speech1 = 0.30 * np.sin(2.0 * np.pi * 320.0 * t1)
    valley = np.zeros(int(0.04 * sr), dtype=np.float32)
    speech2 = 0.30 * np.sin(2.0 * np.pi * 440.0 * t2)
    trail_zero = np.zeros(int(0.30 * sr), dtype=np.float32)
    wav = np.concatenate([lead_zero, speech1, valley, speech2, trail_zero])

    # Leading/trailing silence trim should remove almost all of the 0.70s zero padding
    trimmed = trim_silence_65db(wav, sr=sr)
    assert len(trimmed) < len(wav) - int(0.60 * sr)

    # Pause-bounded crop with target_sec=1.0s should snap right into the valley (~1.08s..1.13s)
    seg = crop_vad_phrase(wav, target_sec=1.0, sr=sr)
    seg_sec = len(seg) / float(sr)
    assert 1.05 <= seg_sec <= 1.15, f"Expected snap into pause valley ~1.10s, got {seg_sec:.4f}s"

    # 5ms edge fade ensures boundary samples start & end near 0
    assert abs(float(seg[0])) < 1e-5
    assert abs(float(seg[-1])) < 1e-5

    # All-zero clip never returns empty
    zeros = np.zeros(sr, dtype=np.float32)
    z_out = crop_vad_phrase(zeros, target_sec=0.5, sr=sr)
    assert len(z_out) > 0


def test_strict_long_duration_eligibility_filtering():
    durations = {
        "u_short_2p5": 2.5,
        "u_4p4": 4.4,
        "u_4p6": 4.6,
        "u_7p1": 7.1,
        "u_7p5": 7.5,
        "u_9p0": 9.0,
    }
    trials = [
        (1, "spkA", "u_short_2p5"),
        (0, "spkB", "u_4p4"),
        (1, "spkA", "u_4p6"),
        (0, "spkB", "u_7p1"),
        (1, "spkA", "u_7p5"),
        (0, "spkB", "u_9p0"),
    ]

    # Below 5.0s -> no eligibility filtering
    t_3s, info_3s = filter_eligible_trials(trials, durations, target_sec=3.0)
    assert len(t_3s) == 6 and info_3s["eligible_trials"] == 6 and not info_3s["eligibility_applied"]

    # 5.0s -> requires >= 4.5s (drops 2.5s & 4.4s, keeps 4.6s, 7.1s, 7.5s, 9.0s)
    t_5s, info_5s = filter_eligible_trials(trials, durations, target_sec=5.0)
    assert info_5s["eligibility_applied"] is True
    assert info_5s["min_required_sec"] == 4.5
    assert info_5s["eligible_trials"] == 4
    assert info_5s["filtered_out"] == 2
    assert {k2 for _, _, k2 in t_5s} == {"u_4p6", "u_7p1", "u_7p5", "u_9p0"}

    # 8.0s -> requires >= 7.2s (drops everything < 7.2s; NEVER duplicates 2.5s as 8.0s!)
    t_8s, info_8s = filter_eligible_trials(trials, durations, target_sec=8.0)
    assert info_8s["min_required_sec"] == 7.2
    assert info_8s["eligible_trials"] == 2
    assert {k2 for _, _, k2 in t_8s} == {"u_7p5", "u_9p0"}

    # filter_eligible_items matches exact same threshold
    items = [(k, Path(f"/tmp/{k}.wav")) for k in durations]
    kept_8s = filter_eligible_items(items, durations, target_sec=8.0)
    assert {k for k, _ in kept_8s} == {"u_7p5", "u_9p0"}

    # Symmetric check_enroll=True enforces both sides
    sym_trials = [(1, "u_4p4", "u_9p0"), (1, "u_7p5", "u_9p0")]
    t_sym, info_sym = filter_eligible_trials(sym_trials, durations, target_sec=5.0, check_enroll=True, check_test=True)
    assert info_sym["eligible_trials"] == 1 and t_sym[0] == (1, "u_7p5", "u_9p0")


def test_continuous_random_varlen_determinism_and_bounds():
    durs_a = {f"utt_{i}": 0.2 + 0.8 * i for i in range(40)}
    durs_b = dict(reversed(list(durs_a.items())))

    s1 = sample_continuous_varlen_durations(durs_a, min_sec=0.25, max_sec=12.0, seed=20261215)
    s2 = sample_continuous_varlen_durations(durs_b, min_sec=0.25, max_sec=12.0, seed=20261215)
    assert s1 == s2, "Continuous duration sampling must be invariant to key ordering"

    for k, orig in durs_a.items():
        val = s1[k]
        if orig <= 0.25:
            assert abs(val - orig) < 1e-6
        else:
            assert 0.25 <= val <= min(orig, 12.0) + 1e-6

    # Values must be continuous (not quantized to a tiny rigid grid)
    unique_vals = {s1[k] for k in durs_a if durs_a[k] > 1.0}
    assert len(unique_vals) == sum(1 for v in durs_a.values() if v > 1.0)


def test_natural_active_duration_binning_and_scoring():
    sr = 16000
    # 0.30s speech inside a 3.0s zero-padded clip -> active duration must be ~0.30s (<0.5s bin!)
    w = np.zeros(3 * sr, dtype=np.float32)
    t = np.linspace(0.0, 0.30, int(0.30 * sr), dtype=np.float32)
    w[sr : sr + len(t)] = 0.25 * np.sin(2.0 * np.pi * 300.0 * t)
    act = compute_active_duration_sec(w, sr=sr)
    assert 0.25 <= act <= 0.36
    assert assign_natural_duration_bin(act) == "<0.5s"

    # Check all 6 bin boundaries
    assert assign_natural_duration_bin(0.1) == "<0.5s"
    assert assign_natural_duration_bin(0.5) == "0.5-1.0s"
    assert assign_natural_duration_bin(1.5) == "1.0-2.0s"
    assert assign_natural_duration_bin(3.9) == "2.0-4.0s"
    assert assign_natural_duration_bin(6.0) == "4.0-8.0s"
    assert assign_natural_duration_bin(8.0) == ">=8.0s"

    # End-to-end natural duration binned scoring
    rng = np.random.RandomState(7)
    embs = {}
    durs = {}
    trials = []
    bin_mids = [0.3, 0.7, 1.5, 3.0, 5.5, 9.0]
    for s in range(4):
        base = rng.randn(32)
        base /= np.linalg.norm(base)
        embs[f"en_{s}"] = base.astype(np.float32)
        for bi, dm in enumerate(bin_mids):
            for j in range(3):
                tk = f"te_{s}_{bi}_{j}"
                v = base + 0.15 * rng.randn(32)
                v /= np.linalg.norm(v)
                embs[tk] = v.astype(np.float32)
                durs[tk] = dm
                for cs in range(4):
                    trials.append((1 if cs == s else 0, f"en_{cs}", tk))

    res = score_natural_duration_bins(trials, embs, embs, durs)
    assert set(res["per_bin"].keys()) == {lbl for lbl, _, _ in NATURAL_ACTIVE_BINS}
    for lbl, _, _ in NATURAL_ACTIVE_BINS:
        assert res["per_bin"][lbl]["n_trials"] > 0
        assert np.isfinite(res["per_bin"][lbl]["eer"])
    assert np.isfinite(res["pooled"]["pooled_eer_pct"])
    assert res["pooled"]["total_trials"] == len(trials)


def test_stress_transforms_and_cartesian_scorer(tmp_path):
    sr = 16000
    t = np.linspace(0.0, 2.0, 2 * sr, dtype=np.float32)
    w = 0.25 * np.sin(2.0 * np.pi * 300.0 * t)

    # 50% digital-zero RTC padding doubles length deterministically
    w_rtc1 = apply_rtc_zero_pad_50pct(w, sr=sr, seed=42)
    w_rtc2 = apply_rtc_zero_pad_50pct(w, sr=sr, seed=42)
    assert np.array_equal(w_rtc1, w_rtc2)
    assert len(w_rtc1) == 2 * len(w)

    # Whisper -15 dB applies physical low-SNR degradation (attenuation + spectral tilt + ambient floor, NOT pure scalar No-Op)
    w_wh1 = apply_whisper_attenuation(w, gain_db=-15.0, sr=sr, seed=7)
    w_wh2 = apply_whisper_attenuation(w, gain_db=-15.0, sr=sr, seed=7)
    assert np.array_equal(w_wh1, w_wh2)
    assert len(w_wh1) == len(w)
    ratio = float(np.sqrt(np.mean(w_wh1 ** 2)) / np.sqrt(np.mean(w ** 2)))
    assert 0.15 < ratio < 0.25
    # Must NOT be a pure scalar copy (normalized correlation < 0.995)
    c_norm = float(np.dot(w, w_wh1) / (np.linalg.norm(w) * np.linalg.norm(w_wh1) + 1e-12))
    assert c_norm < 0.995

    # 16.0s concatenation builds exact 16.0s clips per speaker
    p1 = tmp_path / "s1_a.wav"
    p2 = tmp_path / "s1_b.wav"
    sf.write(str(p1), w, sr)
    sf.write(str(p2), w, sr)
    cats = build_concatenated_long_clips({"spk1": [("k1", p1), ("k2", p2)]}, target_sec=16.0, sr=sr)
    assert len(cats) == 1
    assert cats[0][0] == "spk1" and len(cats[0][1]) == 16 * sr

    # Cartesian scorer: compare exact vs histogram path on synthetic embeddings
    rng = np.random.RandomState(99)
    n_spks, n_utts_per = 30, 8
    en_spks = [f"s{i}" for i in range(n_spks)]
    en_groups = {}
    te_utts = []
    te_u2s = {}
    embs = {}
    for s in en_spks:
        c = rng.randn(32)
        c /= np.linalg.norm(c)
        en_groups[s] = [f"{s}_e0", f"{s}_e1"]
        for ek in en_groups[s]:
            v = c + 0.25 * rng.randn(32)
            embs[ek] = (v / np.linalg.norm(v)).astype(np.float32)
        for j in range(n_utts_per):
            tk = f"{s}_t{j}"
            te_utts.append(tk)
            te_u2s[tk] = s
            v = c + 0.35 * rng.randn(32)
            embs[tk] = (v / np.linalg.norm(v)).astype(np.float32)

    m_exact = score_cartesian_enroll_test(en_spks, en_groups, te_utts, te_u2s, embs, embs)
    m_hist = score_cartesian_enroll_test(en_spks, en_groups, te_utts, te_u2s, embs, embs, exact_pair_limit=0)
    assert m_exact["total_trials"] == n_spks * len(te_utts) == m_hist["total_trials"]
    assert m_exact["n_pos"] == len(te_utts) == m_hist["n_pos"]
    assert np.isfinite(m_exact["eer"]) and np.isfinite(m_hist["eer"])
    assert abs(m_exact["eer"] - m_hist["eer"]) < 0.05
    assert abs(m_exact["eer_thresh"] - m_hist["eer_thresh"]) < 0.002


def test_kespeech_samromur_classroom_loaders_and_calibrator():
    # 1. KeSpeech_SV loader (bounded max_spks=5 for fast test)
    if (KESPEECH_ROOT / "Tasks/SpeakerVeri/eval_combined").exists():
        ks_c = load_kespeech_sv_protocol(KESPEECH_ROOT, "eval_combined", max_spks=5)
        ks_s = load_kespeech_sv_protocol(KESPEECH_ROOT, "eval_subdialect-mandarin", max_spks=5)
        assert len(ks_c["enroll_spks"]) == 5 and len(ks_c["test_utts"]) > 0
        assert len(ks_s["enroll_spks"]) == 5 and len(ks_s["test_utts"]) > 0
        assert all(p.exists() for p in list(ks_c["wav_map"].values())[:10])
        assert all(p.exists() for p in list(ks_s["wav_map"].values())[:10])

    # 2. Samromur_Child zero-leak loader (dev+test ONLY, NEVER train!)
    if SAMROMUR_ROOT.exists():
        sam = load_samromur_child_devtest(SAMROMUR_ROOT)
        assert len(sam) >= 400
        for ps in sam.values():
            for p in ps:
                s_p = str(p).replace("\\", "/")
                assert "/speech/train/" not in s_p
                assert ("/speech/dev/" in s_p) or ("/speech/test/" in s_p)

    # 3. Real classroom 9.13 loader & evaluator
    if NF_0913_ROOT.exists():
        s913 = load_nf_0913_classroom(NF_0913_ROOT)
        assert s913["available"] is True
        assert "redim_baseline_045" in s913["arms"]
        assert "redim_exploratory_060" in s913["arms"]
        # Synthetic perfect embeddings verify exact counts & AUC=1.0
        fake_embs = {}
        for k in s913["wav_map"]:
            fake_embs[k] = np.array([1.0, 0.0], dtype=np.float32)
        for pr in s913["arms"]["redim_baseline_045"]["probes"]:
            if pr["binary"] == "非学生":
                fake_embs[pr["key"]] = np.array([0.0, 1.0], dtype=np.float32)
        ev913 = evaluate_nf_0913_classroom(s913, fake_embs)
        b045 = ev913["arms"]["redim_baseline_045"]
        assert b045["n_student"] == 16 and b045["n_nonstudent"] == 5 and b045["n_excluded_audit"] == 3
        assert b045["auc"] == 1.0 and b045["eer_pct"] == 0.0

    # 4. Real classroom 9.28 loader & evaluator
    if NF_0928_ROOT.exists():
        s928 = load_nf_0928_classroom(NF_0928_ROOT)
        assert s928["available"] is True
        assert len(s928["galleries"]) == 12
        assert len(s928["probes"]) == 364
        # Synthetic session-orthogonal embeddings verify exact rescue counts (22 & 13)
        sids = sorted(s928["galleries"].keys())
        sid_idx = {s: i for i, s in enumerate(sids)}
        fake_928 = {}
        fake_durs = {}
        for k in s928["wav_map"]:
            sid = k.split("::")[1]
            v = np.zeros(len(sids), dtype=np.float32)
            v[sid_idx[sid]] = 1.0
            fake_928[k] = v
            fake_durs[k] = 0.4 if sid_idx[sid] % 2 == 0 else 1.5
        ev928 = evaluate_nf_0928_classroom(s928, fake_928, fake_928, fake_durs)
        assert ev928["insufficient_speech_rescue"]["n"] == 22
        assert ev928["reject_correct_rescue"]["n"] == 13
        assert ev928["insufficient_speech_rescue"]["pass_at_040"] == "22/22"

    # 5. Real ShrinkZCA calibrator .npz load & unit-norm output
    cal_path = Path("/root/group-shared/voiceprint/models/a800_2gpus/redimnet2_varlen_v2/soup_50_e1_e4.shrink07_zca.npz")
    if cal_path.exists():
        cal = ShrinkZCACalibrator.load(cal_path)
        assert cal.mu.shape == (192,) and cal.W.shape == (192, 192)
        rng = np.random.RandomState(0)
        raw = {f"k{i}": rng.randn(192).astype(np.float32) for i in range(5)}
        out = cal.transform_dict(raw)
        assert set(out.keys()) == set(raw.keys())
        for v in out.values():
            assert v.shape == (192,)
            assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5
