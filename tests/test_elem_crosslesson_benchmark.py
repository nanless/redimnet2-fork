"""Unit tests for the Zero-Leakage Elem-CrossLesson-v1 benchmark builder & evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.varlen_eval.build_elem_crosslesson_benchmark import (
    compute_dsp_echo_features,
    extract_speech_waveform,
    l2_norm_rows,
    parse_rttm_file,
    run_zero_leakage_audit,
    select_track_a_enroll_and_test,
    select_track_c_impostors,
)
from tools.varlen_eval.eval_elem_crosslesson import (
    apply_asnorm_scores,
    build_enroll_centroids,
    compute_tau_at_tar,
    evaluate_track_c_3impostor,
    evaluate_track_cartesian,
    format_markdown_report,
    load_asnorm_cohort,
    parse_ckpt_specs,
)
from tools.varlen_eval.varlen_benchmark_suite import NATURAL_ACTIVE_BINS, ShrinkZCACalibrator


def _make_dummy_train_sets() -> Dict[str, object]:
    return {
        "spk2idx_path": "/fake/spk2idx.json",
        "varlen_index_path": "/fake/varlen_index.parquet",
        "active_total_speakers": 3,
        "train_elem_speakers_count": 2,
        "train_total_rows": 3,
        "train_unique_paths": 3,
        "train_elem_paths_count": 2,
        "train_elem_inodes_count": 2,
        "train_all_spks": {"ELEM_1001", "ELEM_1002", "id0001"},
        "train_elem_uids": {"1001", "1002"},
        "train_all_paths": {"/train/a.wav", "/train/b.wav", "/train/c.wav"},
        "train_elem_realpaths": {"/real/train/a.wav", "/real/train/b.wav"},
        "train_elem_inodes": {(56, 11111), (56, 22222)},
        "train_elem_wav_hexs": {"hex_train_a", "hex_train_b"},
    }


def _make_bench_df(rows: List[Dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_zero_leakage_audit_passes_clean() -> None:
    train_sets = _make_dummy_train_sets()
    df_a = _make_bench_df([
        {
            "student_id": "9001",
            "audio_path": "/eval/9001_1.wav",
            "real_path": "/real/eval/9001_1.wav",
            "st_dev": 56,
            "st_ino": 99901,
            "wav_hex": "hex_eval_1",
        }
    ])
    df_c = _make_bench_df([
        {
            "student_id": "9002",
            "audio_path": "/eval/9002_1.wav",
            "real_path": "/real/eval/9002_1.wav",
            "st_dev": 56,
            "st_ino": 99902,
            "wav_hex": "hex_eval_2",
        }
    ])
    audit = run_zero_leakage_audit(
        {"track_a_enroll": df_a, "track_c_parent": df_c},
        train_sets=train_sets,
        verify_stat=False,
    )
    assert audit["passed"] is True
    assert audit["tracks"]["track_a_enroll"]["uid_overlap_count"] == 0
    assert audit["tracks"]["track_a_enroll"]["inode_overlap_count"] == 0


@pytest.mark.parametrize(
    "bad_override",
    [
        {"student_id": "1001"},  # UID overlap with ELEM_1001
        {"audio_path": "/train/c.wav"},  # path overlap with base training
        {"real_path": "/real/train/a.wav"},  # realpath overlap with elem training
        {"st_dev": 56, "st_ino": 11111},  # inode overlap (e.g. hardlink/symlink!)
        {"wav_hex": "hex_train_b"},  # wav_hex overlap
    ],
)
def test_zero_leakage_audit_fails_closed_on_any_overlap(bad_override: Dict[str, object]) -> None:
    train_sets = _make_dummy_train_sets()
    row = {
        "student_id": "9001",
        "audio_path": "/eval/9001_1.wav",
        "real_path": "/real/eval/9001_1.wav",
        "st_dev": 56,
        "st_ino": 99901,
        "wav_hex": "hex_eval_1",
    }
    row.update(bad_override)
    with pytest.raises(RuntimeError, match="ZERO-LEAKAGE AUDIT FAILED"):
        run_zero_leakage_audit(
            {"track_a_test": _make_bench_df([row])},
            train_sets=train_sets,
            verify_stat=False,
        )


def test_parse_rttm_and_dsp_echo_and_speech_extract(tmp_path: Path) -> None:
    rttm = tmp_path / "sample.rttm"
    rttm.write_text(
        "SPEAKER rec 1 1.000 1.500 <NA> <NA> 0 <NA> <NA>\n"
        "SPEAKER rec 1 3.000 0.800 <NA> <NA> 0 <NA> <NA>\n",
        encoding="utf-8",
    )
    info = parse_rttm_file(rttm)
    assert info["has_rttm"] is True
    assert info["num_speakers"] == 1
    assert info["has_overlap"] is False
    assert abs(info["total_speech_sec"] - 2.3) < 1e-3

    # Multi-speaker with overlap
    rttm2 = tmp_path / "ov.rttm"
    rttm2.write_text(
        "SPEAKER rec 1 1.000 2.000 <NA> <NA> 0 <NA> <NA>\n"
        "SPEAKER rec 1 2.000 2.000 <NA> <NA> 1 <NA> <NA>\n",
        encoding="utf-8",
    )
    info2 = parse_rttm_file(rttm2)
    assert info2["num_speakers"] == 2
    assert info2["has_overlap"] is True
    assert abs(info2["overlap_sec"] - 1.0) < 1e-3

    # DSP echo check: quiet high-pass sine (1000 Hz at -35 dB) => echo=True; loud 150 Hz => echo=False
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    quiet_hp = (10 ** (-35.0 / 20.0)) * np.sin(2 * np.pi * 1000.0 * t).astype(np.float32)
    e_lt, rdb, is_echo = compute_dsp_echo_features(quiet_hp, sr=sr)
    assert e_lt < 0.05 and rdb < -28.0 and is_echo is True

    loud_lp = 0.2 * np.sin(2 * np.pi * 150.0 * t).astype(np.float32)
    e_lt2, rdb2, is_echo2 = compute_dsp_echo_features(loud_lp, sr=sr)
    assert e_lt2 > 0.8 and rdb2 > -28.0 and is_echo2 is False

    # Speech waveform extraction
    wav = np.arange(sr * 4, dtype=np.float32)
    ext = extract_speech_waveform(wav, [[0.5, 1.0], [2.0, 2.5]], sr=sr)
    assert ext.size == sr  # 1.0s total


def test_select_track_a_cross_lesson_and_short_bin_retention() -> None:
    rng = np.random.default_rng(42)
    dim = 16
    mu_s = np.zeros(dim, dtype=np.float32)
    mu_m = np.zeros(dim, dtype=np.float32)

    base_child = l2_norm_rows(rng.standard_normal(dim).astype(np.float32))
    base_wrong = l2_norm_rows(-base_child)  # opposite vector = wrong speaker

    rows = []
    es_list = []
    em_list = []

    def _add(
        cid: str,
        sid: str,
        date: str,
        lesson: str,
        sess: str,
        vsec: float,
        age: float = 10.0,
        gender: str = "child",
        is_echo: bool = False,
        single_spk: bool = True,
        vec: np.ndarray = base_child,
    ) -> None:
        rows.append({
            "clip_id": cid,
            "student_id": sid,
            "collection": "20260429" if date.startswith("202604") else "20260526",
            "date": date,
            "lesson": lesson,
            "lesson_key": f"{date}:{lesson}",
            "session_id": sess,
            "audio_path": f"/fake/{cid}.wav",
            "vad_speech_sec": vsec,
            "valid_emb": True,
            "is_echo": is_echo,
            "has_rttm": True,
            "is_single_spk_non_ov": single_spk,
            "pred_age": age,
            "pred_gender": gender,
        })
        noisy = l2_norm_rows(vec + 0.05 * rng.standard_normal(dim).astype(np.float32))
        es_list.append(noisy)
        em_list.append(noisy)

    # Student S1: earliest lesson L1 (4 clean >=0.8s clips -> 3 enroll, 1 unused same-lesson)
    # Later lesson L2 (1 normal 2.0s clip, 1 short 0.35s clip -> MUST keep in <0.5s bin!,
    #                  1 echo clip -> drop, 1 overlap clip -> drop, 1 wrong-speaker -> drop)
    for k in range(4):
        _add(f"s1_l1_{k}", "S1", "20260405", "L1", "sess1", 1.5 + 0.2 * k)
    _add("s1_l2_norm", "S1", "20260510", "L2", "sess2", 2.2)
    _add("s1_l2_short", "S1", "20260510", "L2", "sess2", 0.35)
    _add("s1_l2_echo", "S1", "20260510", "L2", "sess2", 1.5, is_echo=True)
    _add("s1_l2_ov", "S1", "20260510", "L2", "sess2", 1.5, single_spk=False)
    _add("s1_l2_wrong", "S1", "20260510", "L2", "sess2", 1.5, vec=base_wrong)

    # Student S2: Adult male -> clips dropped by clip_adult_or_male!
    for k in range(4):
        _add(f"s2_l1_{k}", "S2", "20260405", "L1", "sess3", 1.5, age=42.0, gender="male")
    _add("s2_l2_0", "S2", "20260510", "L2", "sess4", 1.5, age=44.0, gender="male")
    # Student S3: 34yo female (passes clip<=35 gate, fails student median_age<=32 gate!)
    for k in range(4):
        _add(f"s3_l1_{k}", "S3", "20260405", "L1", "sess5", 1.5, age=34.0, gender="female")
    _add("s3_l2_0", "S3", "20260510", "L2", "sess6", 1.5, age=34.0, gender="female")

    df = pd.DataFrame(rows)
    en_df, te_df, _, stats = select_track_a_enroll_and_test(
        df, np.stack(es_list), np.stack(em_list), mu_s, mu_m
    )

    assert stats["n_students_kept"] == 1
    assert set(en_df["student_id"]) == {"S1"}
    assert len(en_df) == 3
    assert set(en_df["lesson_key"]) == {"20260405:L1"}

    # Zero same-lesson / same-session leakage into test!
    assert set(te_df["lesson_key"]) == {"20260510:L2"}
    assert set(te_df["clip_id"]) == {"s1_l2_norm", "s1_l2_short"}
    assert stats["test_dur_bins"]["<0.5s"] == 1
    assert stats["test_dur_bins"]["2.0-4.0s"] == 1
    assert stats["n_test_cross_month"] == 2
    assert stats["drop_student_reasons"]["student_adult_or_male"] == 1


def test_select_track_c_impostors_zero_overlap_and_diversity() -> None:
    rows = []
    for i in range(40):
        rows.append({
            "clip_id": f"p_{i}",
            "student_id": f"adult_{i}",
            "session_id": f"psess_{i}",
            "audio_path": f"/fake/p_{i}.wav",
            "real_path": f"/real/p_{i}.wav",
            "st_dev": 1,
            "st_ino": 1000 + i,
            "vad_speech_sec": 2.0,
            "is_echo": False,
            "pred_age": 40.0,
            "e_lt300": 0.4,
            "drop_reason": "adult_age_or_male",
        })
    for i in range(40):
        rows.append({
            "clip_id": f"e_{i}",
            "student_id": f"echo_u_{i}",
            "session_id": f"esess_{i}",
            "audio_path": f"/fake/e_{i}.wav",
            "real_path": f"/real/e_{i}.wav",
            "st_dev": 1,
            "st_ino": 2000 + i,
            "vad_speech_sec": 1.8,
            "is_echo": True,
            "pred_age": 12.0,
            "e_lt300": 0.02,
            "drop_reason": "echo_clip",
        })
    s2 = pd.DataFrame(rows)
    forb_uids = {"adult_0", "adult_1", "echo_u_0"}
    forb_paths = {"/fake/p_2.wav"}
    forb_inos = {(1, 2001)}

    par_df, ech_df, stats = select_track_c_impostors(
        s2,
        forbidden_uids=forb_uids,
        forbidden_paths=forb_paths,
        forbidden_inodes=forb_inos,
        n_parent=15,
        n_echo=15,
        seed=7,
        verify_files_exist=False,
    )
    assert len(par_df) == 15 and len(ech_df) == 15
    assert par_df["student_id"].nunique() == 15
    assert ech_df["student_id"].nunique() == 15
    assert set(par_df["student_id"]).isdisjoint(forb_uids)
    assert set(ech_df["student_id"]).isdisjoint(forb_uids)
    assert set(par_df["student_id"]).isdisjoint(set(ech_df["student_id"]))
    assert "/fake/p_2.wav" not in set(par_df["audio_path"])
    assert (1, 2001) not in set(zip(ech_df["st_dev"], ech_df["st_ino"]))
    assert stats["parent_unique_uids"] == 15 and stats["echo_unique_sessions"] == 15


def test_eval_single_threshold_track_c_asnorm_calibrator_and_markdown(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    dim = 32
    n_spks = 6

    # Orthogonal-ish student embeddings
    proto = l2_norm_rows(rng.standard_normal((n_spks, dim)).astype(np.float32))
    embs: Dict[str, np.ndarray] = {}
    en_rows = []
    te_rows = []
    durs = [0.35, 0.75, 1.5, 3.0, 5.5, 10.0]

    for s in range(n_spks):
        sid = f"STU_{s}"
        for k in range(3):
            cid = f"en_{s}_{k}"
            embs[cid] = l2_norm_rows(proto[s] + 0.08 * rng.standard_normal(dim).astype(np.float32))
            en_rows.append({"clip_id": cid, "student_id": sid, "active_dur_sec": 2.0})
        for j, d in enumerate(durs):
            cid = f"te_{s}_{j}"
            embs[cid] = l2_norm_rows(proto[s] + 0.12 * rng.standard_normal(dim).astype(np.float32))
            te_rows.append({
                "clip_id": cid,
                "student_id": sid,
                "active_dur_sec": d,
                "is_cross_month": bool(j % 2 == 0),
            })

    # Parent & Echo impostor embeddings (distinct subspace)
    par_rows = []
    ech_rows = []
    for i in range(12):
        pid = f"par_{i}"
        embs[pid] = l2_norm_rows(rng.standard_normal(dim).astype(np.float32))
        par_rows.append({"clip_id": pid, "student_id": f"P_{i}", "active_dur_sec": 2.0})
        eid = f"ech_{i}"
        embs[eid] = l2_norm_rows(rng.standard_normal(dim).astype(np.float32))
        ech_rows.append({"clip_id": eid, "student_id": f"E_{i}", "active_dur_sec": 2.0})

    en_df = pd.DataFrame(en_rows)
    te_df = pd.DataFrame(te_rows)
    par_df = pd.DataFrame(par_rows)
    ech_df = pd.DataFrame(ech_rows)

    # Test ShrinkZCA calibrator round-trip
    cal = ShrinkZCACalibrator(mu=np.zeros(dim), whitening_matrix=np.eye(dim))
    embs_cal = cal.transform_dict(embs)
    assert len(embs_cal) == len(embs)

    # Test AS-Norm cohort loading & scoring
    coh_path = tmp_path / "cohort.npz"
    np.savez(coh_path, embeddings=rng.standard_normal((20, dim)).astype(np.float32))
    cohort = load_asnorm_cohort(coh_path)
    assert cohort.shape == (20, dim)

    spks, mat_e = build_enroll_centroids(en_df, embs_cal)
    res_a, pos_a, neg_a = evaluate_track_cartesian(
        spks, mat_e, te_df, embs_cal, cohort_mat=cohort, asnorm_topk=10, include_cross_month=True
    )
    assert res_a["overall"]["n_enroll_students"] == n_spks
    assert res_a["overall"]["n_pos"] == n_spks * len(durs)
    assert set(res_a["per_bin"].keys()) == {b[0] for b in NATURAL_ACTIVE_BINS}
    assert res_a["cross_month_subset"]["n_test_clips"] == n_spks * 3

    res_b, _, _ = evaluate_track_cartesian(
        spks, mat_e, te_df, embs_cal, include_long_subbins=True
    )
    assert "8.0-16.0s" in res_b["long_subbins"] and ">=16.0s" in res_b["long_subbins"]

    res_c = evaluate_track_c_3impostor(
        pos_a, neg_a, spks, mat_e, par_df, ech_df, embs_cal, cohort_mat=cohort, asnorm_topk=10
    )
    assert res_c["achieved_tar_pct"] >= 95.0
    assert set(res_c["pools"].keys()) == {"child", "parent", "echo"}
    assert res_c["pools"]["parent"]["n_neg"] == n_spks * 12
    assert res_c["pools"]["echo"]["n_neg"] == n_spks * 12

    # Verify compute_tau_at_tar exactness
    tau, tar = compute_tau_at_tar(np.linspace(0.0, 1.0, 100), target_tar=0.95)
    assert tar >= 95.0 and abs(tau - 5.0 / 99.0) < 1e-6

    # Verify parse_ckpt_specs & markdown formatting
    specs = parse_ckpt_specs(["m1=/tmp/a.pt", "/tmp/b.pt"])
    assert specs == [("m1", Path("/tmp/a.pt")), ("b", Path("/tmp/b.pt"))]

    md = format_markdown_report({
        "generated_at": "2026-12-15T00:00:00Z",
        "benchmark_dir": "/tmp/bench",
        "zero_leakage_passed": True,
        "speech_mode": "vad",
        "calibrator": None,
        "asnorm_cohort": str(coh_path),
        "models": {"m1": {"track_a": res_a, "track_b": res_b, "track_c": res_c}},
    })
    assert "Elem-CrossLesson-v1" in md and "`child`" in md and "`parent`" in md and "`echo`" in md
