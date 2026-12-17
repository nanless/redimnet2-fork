import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import pytest
import soundfile as sf

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.varlen_data.build_v4_aug_lists import build_v4_aug_lists
from tools.varlen_data.build_v4_clean_index import (
    extract_gap_aware_word_islands_v4,
    is_asr_hallucination_text,
    purify_elem_c1_rttm_intervals,
    purify_elementary_c1_table,
)
from tools.varlen_train.augs_classroom import (
    ClassroomAugmentor,
    apply_rtc_digital_zero,
    apply_tablet_aec_residual_echo,
    apply_two_speaker_overlap,
)
from tools.varlen_train.dataset_varlen import (
    VarLenArrowIndex,
    VarLenAudioDataset,
)


def _make_speech_wave(dur_s: float, sr: int = 16000, f0: float = 220.0, amp: float = 0.25) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    return (
        amp * np.sin(2.0 * math.pi * f0 * t)
        + 0.45 * amp * np.sin(2.0 * math.pi * (2.0 * f0) * t)
        + 0.20 * amp * np.sin(2.0 * math.pi * (3.0 * f0) * t)
    ).astype(np.float32)


def _write_v4_test_arrow(path: Path, rows: dict) -> Path:
    schema = pa.schema([
        ("speaker_id", pa.string()),
        ("class_id", pa.int32()),
        ("dataset_id", pa.uint8()),
        ("domain_id", pa.uint8()),
        ("audio_path", pa.string()),
        ("rec_key", pa.string()),
        ("tier", pa.uint8()),
        ("sub_tier", pa.uint8()),
        ("dur_ms", pa.uint32()),
        ("rms_db", pa.float32()),
        ("snr_db", pa.float32()),
        ("mect_cos", pa.float32()),
        ("clip_sim", pa.float32()),
        ("iso_lang", pa.string()),
        ("vad_starts_ms", pa.list_(pa.uint32())),
        ("vad_ends_ms", pa.list_(pa.uint32())),
        ("word_starts_ms", pa.list_(pa.uint32())),
        ("word_ends_ms", pa.list_(pa.uint32())),
        ("word_flags", pa.list_(pa.uint8())),
        ("bucket_mask", pa.uint16()),
        ("needs_vad_trim", pa.bool_()),
        ("active_start_ms", pa.uint32()),
        ("active_end_ms", pa.uint32()),
    ])
    tbl = pa.table(rows, schema=schema)
    with pa.OSFile(str(path), "wb") as sink:
        with pa_ipc.new_file(sink, schema) as writer:
            writer.write_table(tbl)
    return path


def test_v4_augs_every_branch_fires_short_and_long(tmp_path):
    sr = 16000
    (tmp_path / "musan/noise").mkdir(parents=True)
    (tmp_path / "musan/music").mkdir(parents=True)
    (tmp_path / "musan/speech").mkdir(parents=True)
    (tmp_path / "rirs/smallroom").mkdir(parents=True)
    (tmp_path / "rirs/real").mkdir(parents=True)

    p_noise = tmp_path / "musan/noise/n0.wav"
    p_music = tmp_path / "musan/music/m0.wav"
    p_speech = tmp_path / "musan/speech/s0.wav"
    sf.write(str(p_noise), (0.1 * np.random.default_rng(1).standard_normal(sr * 5)).astype(np.float32), sr)
    sf.write(str(p_music), _make_speech_wave(5.0, sr, f0=330.0, amp=0.18), sr)
    sf.write(str(p_speech), _make_speech_wave(5.0, sr, f0=175.0, amp=0.22), sr)

    rir = np.zeros(8000, dtype=np.float32)
    rir[0] = 1.0
    rir[400] = 0.35
    rir[1200] = 0.15
    p_sim_rir = tmp_path / "rirs/smallroom/r0.wav"
    p_real_rir = tmp_path / "rirs/real/real_far0.wav"
    sf.write(str(p_sim_rir), rir, sr)
    sf.write(str(p_real_rir), rir, sr)

    cache_p = tmp_path / "aug_v4.json"
    cache_p.write_text(json.dumps({
        "musan": [str(p_noise), str(p_music), str(p_speech)],
        "sim_rirs": [str(p_sim_rir)],
        "real_rirs": [str(p_real_rir)],
        "farfield_rirs": [str(p_real_rir)],
        "classroom_rirs": [str(p_sim_rir)],
    }), encoding="utf-8")

    aug = ClassroomAugmentor(
        aug_cache=cache_p,
        enable_classroom_channel=True,
        stage3_gentle_long=True,
        enable_v4_augs=True,
    )

    # Verify EVERY branch fires on 4.0s clips under stage3_gentle_long=True!
    wav_4s = _make_speech_wave(4.0, sr, f0=240.0)
    fired_long = set()
    max_zero_frac_long = 0.0
    for sd in range(180):
        tr = {}
        out = aug(wav_4s, dur_s=4.0, sub_tier=10, rng=random.Random(1000 + sd), trace=tr)
        assert out.shape == wav_4s.shape and np.isfinite(out).all()
        fired_long.update(tr.keys())
        if tr.get("rtc_zero"):
            max_zero_frac_long = max(max_zero_frac_long, float((out == 0.0).mean()))

    expected_long = {"reverb", "noise", "bandlimit", "codec_agc", "two_spk_overlap", "aec_echo", "whisper", "rtc_zero"}
    assert expected_long.issubset(fired_long), f"Missing long branches: {expected_long - fired_long}"
    assert max_zero_frac_long > 0.36, f"Expected RTC zero frac > 0.36 (up to 0.50), got {max_zero_frac_long:.3f}"

    # Verify EVERY non-RTC branch fires on 0.5s clips, and RTC zero stays strictly guarded (<0.75s)!
    wav_05s = _make_speech_wave(0.5, sr, f0=260.0)
    fired_short = set()
    for sd in range(180):
        tr = {}
        out = aug(wav_05s, dur_s=0.5, sub_tier=10, rng=random.Random(2000 + sd), trace=tr)
        assert out.shape == wav_05s.shape and np.isfinite(out).all()
        fired_short.update(tr.keys())
    expected_short = {"reverb", "noise", "bandlimit", "codec_agc", "two_spk_overlap", "aec_echo", "whisper"}
    assert expected_short.issubset(fired_short), f"Missing short branches: {expected_short - fired_short}"
    assert "rtc_zero" not in fired_short, "RTC digital zero must NOT fire on 0.5s (<0.75s) clips!"

    # Verify skip_noise=True suppresses additive noise
    tr_skip = {}
    for sd in range(30):
        aug(wav_4s, dur_s=4.0, sub_tier=10, rng=random.Random(3000 + sd), skip_noise=True, trace=tr_skip)
    assert "noise" not in tr_skip

    # Direct checks for apply_two_speaker_overlap & apply_tablet_aec_residual_echo
    intf = _make_speech_wave(2.0, sr, f0=155.0, amp=0.25)
    ov = apply_two_speaker_overlap(wav_4s[: 2 * sr], intf, random.Random(7), sir_db_lo=5.0, sir_db_hi=15.0)
    assert ov.shape == (2 * sr,) and np.isfinite(ov).all() and not np.allclose(ov, wav_4s[: 2 * sr])

    echo = apply_tablet_aec_residual_echo(wav_4s[: 2 * sr], sr, random.Random(9), far_end_wav=intf)
    assert echo.shape == (2 * sr,) and np.isfinite(echo).all() and not np.allclose(echo, wav_4s[: 2 * sr])


def test_v4_aug_lists_builder_and_live_balance(tmp_path):
    sr = 16000
    rir_sig = np.zeros(4000, dtype=np.float32)
    rir_sig[0] = 1.0
    rir_sig[800] = 0.25

    sim_root = tmp_path / "simulated_rirs"
    for sz, alpha in (("smallroom", 0.70), ("mediumroom", 0.35), ("largeroom", 0.30)):
        rdir = sim_root / sz / "Room001"
        rdir.mkdir(parents=True)
        for i in range(6):
            sf.write(str(rdir / f"Room001-{i:05d}.wav"), rir_sig, sr)
        L = 5.0 if sz == "smallroom" else (18.0 if sz == "mediumroom" else 35.0)
        (sim_root / sz / "room_info").write_text(f"{sz}-Room001 {L} {L} 3.5 1.0 1.0 1.5 {alpha}\n", encoding="utf-8")

    real_root = tmp_path / "real_rirs"
    real_root.mkdir()
    sf.write(str(real_root / "RVB2014_type1_rir_largeroom1_far_angla.wav"), rir_sig, sr)
    sf.write(str(real_root / "RVB2014_type1_rir_smallroom1_near_angla.wav"), rir_sig, sr)
    (real_root / "rir_list").write_text(
        "--rir-id 1 --room-id r1 real/RVB2014_type1_rir_largeroom1_far_angla.wav\n"
        "--rir-id 2 --room-id r2 real/RVB2014_type1_rir_smallroom1_near_angla.wav\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "aug_file_lists_v4.json"
    stats = build_v4_aug_lists(
        out_json=out_json,
        musan_root=tmp_path / "no_musan",
        sim_rir_root=sim_root,
        real_rir_root=real_root,
        classroom_rir_root=tmp_path / "no_cls",
    )
    assert stats["sim_rirs"]["room_size_counts"] == {"smallroom": 6, "mediumroom": 6, "largeroom": 6}
    assert stats["real_rirs"]["total_real_rirs"] == 2
    assert stats["farfield_rirs"]["real_farfield_count"] >= 1

    live_v4 = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index/aug_file_lists_v4.json")
    if live_v4.exists():
        d = json.loads(live_v4.read_text(encoding="utf-8"))
        rc = d["stats"]["sim_rirs"]["room_size_counts"]
        assert rc["smallroom"] == 20000 and rc["mediumroom"] == 20000 and rc["largeroom"] == 20000
        assert len(d["real_rirs"]) == 325
        assert len(d["farfield_rirs"]) >= 12000
        assert len(d["classroom_rirs"]) == 30000


def test_trim_active_span_tolerance_and_short_gate_fallback(tmp_path):
    sr = 16000
    wav_sil = np.zeros(int(2.5 * sr), dtype=np.float32)
    wav_sil[int(0.8 * sr) : int(1.7 * sr)] = _make_speech_wave(0.9, sr, f0=250.0, amp=0.30)
    p_sil = tmp_path / "baai_margin.wav"
    sf.write(str(p_sil), wav_sil, sr, subtype="FLOAT")

    rng_np = np.random.default_rng(77)
    bad_wav = (0.0005 * rng_np.standard_normal(int(1.5 * sr))).astype(np.float32)
    p_bad = tmp_path / "bad_noise.wav"
    sf.write(str(p_bad), bad_wav, sr, subtype="FLOAT")

    p_good = tmp_path / "good_speech.wav"
    sf.write(str(p_good), _make_speech_wave(1.5, sr, f0=230.0, amp=0.28), sr, subtype="FLOAT")

    rows = {
        "speaker_id": ["S0", "S0", "S1", "S2"],
        "class_id": [0, 0, 1, 2],
        "dataset_id": [10, 10, 15, 2],
        "domain_id": [3, 3, 4, 2],
        "audio_path": [str(p_bad), str(p_good), str(p_bad), str(p_sil)],
        "rec_key": ["r0", "r1", "r2", "r3"],
        "tier": [1, 1, 1, 3],
        "sub_tier": [10, 10, 10, 31],
        "dur_ms": [1500, 1500, 1500, 2499],
        "rms_db": [-20.0, -20.0, -20.0, -20.0],
        "snr_db": [20.0, 20.0, 20.0, 5.0],
        "mect_cos": [0.8] * 4,
        "clip_sim": [0.8] * 4,
        "iso_lang": ["zh"] * 4,
        "vad_starts_ms": [[0], [0], [0], [0]],
        "vad_ends_ms": [[1500], [1500], [1500], [2499]],
        "word_starts_ms": [[], [], [], []],
        "word_ends_ms": [[], [], [], []],
        "word_flags": [[], [], [], []],
        "bucket_mask": [0b111111111] * 4,
        "needs_vad_trim": [False, False, False, False],
        "active_start_ms": [0, 0, 0, 0],
        "active_end_ms": [1500, 1500, 1500, 2499],
    }
    idx = VarLenArrowIndex(_write_v4_test_arrow(tmp_path / "idx.arrow", rows))
    ds = VarLenAudioDataset(idx, mode="varlen", augmentor=None)

    spans = ds._get_vad_spans(len(wav_sil), row_idx=3, wav=wav_sil)
    assert len(spans) == 1
    assert spans[0][0] >= int(0.60 * sr) and spans[0][1] <= int(1.90 * sr), f"Silence not trimmed: {spans}"

    item_rescued = ds.fetch_item(row_idx=0, min_s=0.25, max_s=0.50, pad_s=0.50, seed=42)
    assert item_rescued["label"] == 0
    assert item_rescued["sample_weight"] == 1.0

    item_zero = ds.fetch_item(row_idx=2, min_s=0.25, max_s=0.50, pad_s=0.50, seed=43)
    assert item_zero["label"] == 1
    assert item_zero["sample_weight"] == 0.0

    item_b1 = ds.fetch_item(row_idx=3, min_s=0.50, max_s=0.75, pad_s=0.75, seed=44)
    assert item_b1["sample_weight"] == 0.50


def test_dom3_dom4_subcorpus_quotas_and_long_bucket_caps(tmp_path):
    p_wav = tmp_path / "dummy.wav"
    sf.write(str(p_wav), _make_speech_wave(1.0), 16000)

    spks, cids, dsids, doms = [], [], [], []
    cid = 0
    for d_id, ds_id in [(0, 0), (1, 1), (2, 2), (5, 30)]:
        for s in range(10):
            for _ in range(4):
                spks.append(f"d{d_id}_s{s}")
                cids.append(cid)
                dsids.append(ds_id)
                doms.append(d_id)
            cid += 1
    for ds_id, n_s, n_u in [(10, 8, 4), (11, 8, 4), (12, 8, 4), (13, 60, 20), (14, 20, 10)]:
        for s in range(n_s):
            for _ in range(n_u):
                spks.append(f"d3_{ds_id}_s{s}")
                cids.append(cid)
                dsids.append(ds_id)
                doms.append(3)
            cid += 1
    for ds_id, n_s in [(15, 8), (16, 60), (17, 8), (18, 8), (19, 8)]:
        for s in range(n_s):
            for _ in range(4):
                spks.append(f"d4_{ds_id}_s{s}")
                cids.append(cid)
                dsids.append(ds_id)
                doms.append(4)
            cid += 1

    n = len(spks)
    rows = {
        "speaker_id": spks,
        "class_id": cids,
        "dataset_id": dsids,
        "domain_id": doms,
        "audio_path": [str(p_wav)] * n,
        "rec_key": [f"r{i}" for i in range(n)],
        "tier": [1] * n,
        "sub_tier": [10] * n,
        "dur_ms": [9000] * n,
        "rms_db": [-20.0] * n,
        "snr_db": [20.0] * n,
        "mect_cos": [0.8] * n,
        "clip_sim": [0.8] * n,
        "iso_lang": ["zh"] * n,
        "vad_starts_ms": [[0]] * n,
        "vad_ends_ms": [[9000]] * n,
        "word_starts_ms": [[]] * n,
        "word_ends_ms": [[]] * n,
        "word_flags": [[]] * n,
        "bucket_mask": [0b111111111] * n,
        "needs_vad_trim": [False] * n,
        "active_start_ms": [0] * n,
        "active_end_ms": [9000] * n,
    }
    idx = VarLenArrowIndex(_write_v4_test_arrow(tmp_path / "quotas.arrow", rows))

    pool_b1 = idx.build_reweighted_pool(epoch_seed=7, total_samples_per_epoch=20000, bucket_id=1)
    d3_sub = idx.dataset_id[pool_b1][idx.domain_id[pool_b1] == 3]
    ko_frac = float((d3_sub == 13).mean())
    sam_frac = float((d3_sub == 14).mean())
    cnen_frac = float(np.isin(d3_sub, [10, 11, 12]).mean())
    assert ko_frac <= 0.155, f"Korean child share too high: {ko_frac:.3f}"
    assert sam_frac <= 0.255, f"Samromur share too high: {sam_frac:.3f}"
    assert cnen_frac >= 0.595, f"CN+EN child share too low: {cnen_frac:.3f}"

    d4_sub = idx.dataset_id[pool_b1][idx.domain_id[pool_b1] == 4]
    for ds_id, lo, hi in [(15, 0.22, 0.30), (16, 0.22, 0.30), (17, 0.18, 0.26), (19, 0.10, 0.17)]:
        fr = float((d4_sub == ds_id).mean())
        assert lo <= fr <= hi, f"Dom 4 dataset {ds_id} share out of range: {fr:.3f}"

    pool_b7 = idx.build_reweighted_pool(epoch_seed=8, total_samples_per_epoch=20000, bucket_id=7)
    assert float((idx.domain_id[pool_b7] == 3).mean()) <= 0.065
    assert float((idx.domain_id[pool_b7] == 5).mean()) <= 0.055

    pool_b8 = idx.build_reweighted_pool(epoch_seed=9, total_samples_per_epoch=20000, bucket_id=8)
    assert float((idx.domain_id[pool_b8] == 3).mean()) <= 0.045
    assert float((idx.domain_id[pool_b8] == 5).mean()) <= 0.045


def test_elem_c1_rttm_purification_and_word_islands_v4(tmp_path):
    spans, dur, kept = purify_elem_c1_rttm_intervals(
        vad_intervals=[[0.2, 1.8]],
        rttm_segments=[[0.0, 2.0, "0"], [0.5, 1.0, "1"]],
        target_speaker_id=0,
        min_dur_s=0.35,
    )
    assert kept is True
    assert abs(dur - 1.10) < 1e-3
    assert len(spans) == 2

    _, dur_s, kept_s = purify_elem_c1_rttm_intervals(
        vad_intervals=[[0.0, 1.0]],
        rttm_segments=[[0.0, 1.0, "0"], [0.2, 1.0, "1"]],
        target_speaker_id=0,
        min_dur_s=0.35,
    )
    assert kept_s is False and dur_s < 0.35

    _, _, kept_unk = purify_elem_c1_rttm_intervals([[0.0, 2.0]], [[0.0, 2.0, "0"]], target_speaker_id=-1)
    assert kept_unk is False

    rows = []
    for _ in range(4):
        rows.append({
            "student_id": "stu_clean", "tier": "Tier-C1", "rttm_num_speakers": 1,
            "rttm_segments_json": '[[0.0,2.0,"0"]]', "tse_target_speaker_id": 0,
            "vad_intervals_json": "[[0.1,1.9]]", "vad_speech_sec": 1.8,
            "e_lt300": 0.15, "whole_rms_db": -22.0, "pred_age": 12.0,
        })
    rows.append({
        "student_id": "stu_clean", "tier": "Tier-C1", "rttm_num_speakers": 2,
        "rttm_segments_json": '[[0.0,2.0,"0"],[0.4,0.8,"1"]]', "tse_target_speaker_id": 0,
        "vad_intervals_json": "[[0.0,2.0]]", "vad_speech_sec": 2.0,
        "e_lt300": 0.14, "whole_rms_db": -22.0, "pred_age": 13.0,
    })
    rows.append({
        "student_id": "stu_clean", "tier": "Tier-C1", "rttm_num_speakers": 1,
        "rttm_segments_json": '[[0.0,2.0,"0"]]', "tse_target_speaker_id": 0,
        "vad_intervals_json": "[[0.0,2.0]]", "vad_speech_sec": 2.0,
        "e_lt300": 0.05, "whole_rms_db": -18.0, "pred_age": 12.0,
    })
    for _ in range(5):
        rows.append({
            "student_id": "stu_adult", "tier": "Tier-C1", "rttm_num_speakers": 1,
            "rttm_segments_json": '[[0.0,2.0,"0"]]', "tse_target_speaker_id": 0,
            "vad_intervals_json": "[[0.0,2.0]]", "vad_speech_sec": 2.0,
            "e_lt300": 0.20, "whole_rms_db": -22.0, "pred_age": 28.0,
        })

    in_pq = tmp_path / "stage2.parquet"
    out_pq = tmp_path / "c1_v4.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows)), in_pq)
    st = purify_elementary_c1_table(in_pq, out_pq, min_elt300=0.08, max_clip_age=22.0, max_spk_median_age=20.0)
    assert st["kept_v4_speakers"] == 1
    assert st["kept_v4_clips"] == 5
    assert st["multi_spk_rescued_with_pure_rttm"] == 1
    assert st["echo_dropped_elt300_lt"] == 1

    assert is_asr_hallucination_text("hello hello hello world") is True
    assert is_asr_hallucination_text("thank you for watching") is True
    assert is_asr_hallucination_text("good day good day good day") is True
    assert is_asr_hallucination_text("The cat sat on the warm mat") is False

    words_wide = json.dumps([{"w": "morning", "s": 0.5, "e": 0.95, "ds_ms": 40.0, "de_ms": 10.0, "pr": 0.95}])
    words_tight = json.dumps([{"w": "morning", "s": 0.5, "e": 0.95, "ds_ms": 15.0, "de_ms": 12.0, "pr": 0.95}])
    assert extract_gap_aware_word_islands_v4(words_wide, "en", 15.0, 2.0, [(0.0, 2.0)], [], raw_text="good morning") == []
    assert len(extract_gap_aware_word_islands_v4(words_tight, "en", 15.0, 2.0, [(0.0, 2.0)], [], raw_text="good morning")) == 1
    assert extract_gap_aware_word_islands_v4(words_tight, "en", 15.0, 2.0, [(0.0, 2.0)], [], raw_text="please subscribe") == []
