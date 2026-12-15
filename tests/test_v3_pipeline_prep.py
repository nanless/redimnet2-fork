import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import pytest
import soundfile as sf
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from redimnet2.layers.features_tf import MaskedSpecAug
from redimnet2.redimnet2 import ReDimNet2Wrap
from tools.varlen_data.build_v3_unified_index import (
    DOMAIN_CNC2,
    DOMAIN_ELEMENTARY_C1,
    DOMAIN_PUBLIC_CHILD,
    DOMAIN_PUBLIC_CN_MULTI,
    DOMAIN_VB2,
    DOMAIN_VOX2,
    V3_ARROW_SCHEMA,
    build_v3_unified_index,
)
from tools.varlen_data.build_varlen_index import SUB_B2, SUB_S, TIER_A, TIER_B, TIER_S
from tools.varlen_data.extract_v3_newclass_centroids import extract_newclass_centroids
from tools.varlen_data.subcenter_warmstart import (
    ChunkedAsymmetricSubCenterSphereFace2,
    build_expanded_subcenter_weights,
    build_subcenter_weights_from_ptn115,
)
from tools.varlen_train.augs_classroom import (
    ClassroomAugmentor,
    apply_rtc_digital_zero,
    apply_whisper_low_rms,
)
from tools.varlen_train.dataset_varlen import VarLenArrowIndex, VarLenAudioDataset
from tools.varlen_train.train_varlen_ddp import enable_masked_spec_aug_


def _write_tone_wav(path: Path, sr: int, dur_s: float, freq: float = 300.0, amp: float = 0.25) -> None:
    n = int(round(sr * dur_s))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    wav = (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)
    sf.write(str(path), wav, sr, subtype="PCM_16")


def _make_synthetic_v3_sources(tmp_path: Path):
    """Create tiny synthetic base v2 index, PTN spk2id, tier1 public manifest, and elementary scores."""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Create real audio files covering all V3 cases
    p_base = audio_dir / "base_16k.wav"
    _write_tone_wav(p_base, 16000, 3.0, freq=260.0, amp=0.25)

    # 3DSpeaker 8-channel 48kHz array file with distinct amplitude per channel (ch c -> amp (c+1)*0.1)
    p_3dspk = audio_dir / "3dspk_8ch_48k.wav"
    sr48 = 48000
    t48 = np.linspace(0.0, 3.0, int(3.0 * sr48), endpoint=False, dtype=np.float32)
    ch_arr = np.stack(
        [(((c + 1) * 0.10) * np.sin(2.0 * math.pi * (220.0 + 40.0 * c) * t48)).astype(np.float32) for c in range(8)],
        axis=1,
    )
    sf.write(str(p_3dspk), ch_arr, sr48, subtype="FLOAT")

    # King-ASR-EN-Kid file: [0..1.0s] silent/low, [1.0..2.5s] active 440Hz tone, [2.5..3.5s] silent/low
    p_king = audio_dir / "king_trim.wav"
    sr16 = 16000
    wav_k = np.zeros(int(3.5 * sr16), dtype=np.float32)
    t_mid = np.linspace(0.0, 1.5, int(1.5 * sr16), endpoint=False, dtype=np.float32)
    wav_k[int(1.0 * sr16) : int(2.5 * sr16)] = (0.35 * np.sin(2.0 * math.pi * 440.0 * t_mid)).astype(np.float32)
    sf.write(str(p_king), wav_k, sr16, subtype="FLOAT")

    p_cnc1 = audio_dir / "cnc1_16k.wav"
    _write_tone_wav(p_cnc1, 16000, 2.5, freq=330.0, amp=0.25)

    p_elem = audio_dir / "elem_16k.wav"
    _write_tone_wav(p_elem, 16000, 4.0, freq=500.0, amp=0.25)

    # 1. PTN-115 spk2id with 10 total slots (0..9); only 3 speakers active in base (non-contiguous PTN indices!)
    ptn_spk2id = {
        "A_id0": 0,
        "A_id1": 1,
        "A_id2": 2,
        "B_id0": 3,
        "B_id1": 4,
        "B_id2": 5,
        "C_id0": 6,
        "C_id1": 7,
        "C_id2": 8,
        "C_id3": 9,
    }
    ptn_spk2id_path = tmp_path / "ptn_spk2id.json"
    ptn_spk2id_path.write_text(json.dumps(ptn_spk2id), encoding="utf-8")

    # 2. Base v2 arrow index (older uint16 schema to test automatic uint32 upcasting + exact PTN alignment)
    # Include: A_id2 (ptn=2, 4 utts), B_id1 (ptn=4, 4 utts), C_id3 (ptn=9, 4 utts), A_id0 (ptn=0, only 2 utts -> pruned!)
    base_dir = tmp_path / "base_v2"
    base_dir.mkdir(parents=True, exist_ok=True)
    b_rows = []
    for spk, ds_id, n_u in [("A_id2", 0, 4), ("B_id1", 1, 4), ("C_id3", 2, 4), ("A_id0", 0, 2)]:
        for k in range(n_u):
            b_rows.append((spk, ds_id, str(p_base), f"rec_{k}", TIER_S, SUB_S, 3000, -20.0, 25.0, 0.8, 0.85, "en", [0], [3000], [], [], [], 0b11111, 0))
    v2_schema = pa.schema([
        ("speaker_id", pa.string()),
        ("dataset_id", pa.uint8()),
        ("audio_path", pa.string()),
        ("rec_key", pa.string()),
        ("tier", pa.uint8()),
        ("sub_tier", pa.uint8()),
        ("dur_ms", pa.uint16()),
        ("rms_db", pa.float32()),
        ("snr_db", pa.float32()),
        ("mect_cos", pa.float32()),
        ("clip_sim", pa.float32()),
        ("iso_lang", pa.string()),
        ("vad_starts_ms", pa.list_(pa.uint16())),
        ("vad_ends_ms", pa.list_(pa.uint16())),
        ("word_starts_ms", pa.list_(pa.uint16())),
        ("word_ends_ms", pa.list_(pa.uint16())),
        ("word_flags", pa.list_(pa.uint8())),
        ("bucket_mask", pa.uint16()),
        ("class_id", pa.int32()),
    ])
    v2_tbl = pa.table({f.name: [r[i] for r in b_rows] for i, f in enumerate(v2_schema)}, schema=v2_schema)
    with pa.OSFile(str(base_dir / "varlen_index.arrow"), "wb") as sink:
        with pa_ipc.new_file(sink, v2_tbl.schema) as w:
            w.write_table(v2_tbl)

    # 3. Tier-1 public manifest parquet
    pub_rows = []
    # 3dspeaker 8ch/48kHz (domain 4)
    for k in range(5):
        pub_rows.append({
            "corpus": "3dspeaker", "corpus_id": 6, "speaker_id": "3DSPK_0001", "raw_speaker_id": "0001",
            "utt_id": f"u{k}", "audio_path": str(p_3dspk), "rec_key": f"sess_{k}", "dur_ms": 3000,
            "sample_rate": 48000, "num_channels": 8, "active_start_ms": 0, "active_end_ms": 3000,
            "needs_vad_trim": False, "iso_lang": "zh", "age_raw": "", "age_years": -1,
            "age_group": "adult", "gender": "M", "device": "ARRAY", "genre_or_env": "indoor",
        })
    # King-ASR-EN-Kid with needs_vad_trim=True (domain 3)
    for k in range(5):
        pub_rows.append({
            "corpus": "king_asr_en_kid", "corpus_id": 1, "speaker_id": "KING_0001", "raw_speaker_id": "0001",
            "utt_id": f"k{k}", "audio_path": str(p_king), "rec_key": f"krec_{k}", "dur_ms": 3500,
            "sample_rate": 16000, "num_channels": 1, "active_start_ms": 1000, "active_end_ms": 2500,
            "needs_vad_trim": True, "iso_lang": "en", "age_raw": "8", "age_years": 8,
            "age_group": "child_le12", "gender": "F", "device": "mic", "genre_or_env": "read_child",
        })
    # CN-Celeb1 with 4 spoken + 2 singing clips (singing must be tagged SUB_B2!)
    for k in range(6):
        pub_rows.append({
            "corpus": "cnceleb1_dev", "corpus_id": 8, "speaker_id": "CNC1_0001", "raw_speaker_id": "0001",
            "utt_id": f"c{k}", "audio_path": str(p_cnc1), "rec_key": f"crec_{k}", "dur_ms": 2500,
            "sample_rate": 16000, "num_channels": 1, "active_start_ms": 0, "active_end_ms": 2500,
            "needs_vad_trim": False, "iso_lang": "zh", "age_raw": "", "age_years": -1,
            "age_group": "adult", "gender": "F", "device": "", "genre_or_env": "singing" if k >= 4 else "interview",
        })
    # Thin speaker (only 3 spoken + 2 singing -> <4 trainable -> must be pruned!)
    for k in range(5):
        pub_rows.append({
            "corpus": "cnceleb1_dev", "corpus_id": 8, "speaker_id": "CNC1_THIN", "raw_speaker_id": "THIN",
            "utt_id": f"t{k}", "audio_path": str(p_cnc1), "rec_key": f"trec_{k}", "dur_ms": 2500,
            "sample_rate": 16000, "num_channels": 1, "active_start_ms": 0, "active_end_ms": 2500,
            "needs_vad_trim": False, "iso_lang": "zh", "age_raw": "", "age_years": -1,
            "age_group": "adult", "gender": "M", "device": "", "genre_or_env": "singing" if k >= 3 else "speech",
        })
    # Short <250ms clip -> dropped cleanly
    pub_rows.append({
        "corpus": "seniortalk", "corpus_id": 5, "speaker_id": "CNC1_0001", "raw_speaker_id": "0001",
        "utt_id": "short0", "audio_path": str(p_cnc1), "rec_key": "s0", "dur_ms": 120,
        "sample_rate": 16000, "num_channels": 1, "active_start_ms": 0, "active_end_ms": 120,
        "needs_vad_trim": False, "iso_lang": "zh", "age_raw": "", "age_years": -1,
        "age_group": "senior", "gender": "F", "device": "", "genre_or_env": "read",
    })

    pub_parquet = tmp_path / "tier1_public_manifest.parquet"
    pq.write_table(pa.Table.from_pylist(pub_rows), pub_parquet)

    # 4. Elementary classroom stage2_clip_scores.parquet (Tier-C1, Tier-C2, and Drop)
    elem_dir = tmp_path / "elementary_v3"
    elem_dir.mkdir(parents=True, exist_ok=True)
    elem_rows = []
    for k in range(5):
        elem_rows.append({
            "student_id": "9001", "tier": "Tier-C1", "valid_emb": True,
            "audio_path": str(p_elem), "audio_duration_sec": 4.0, "samplerate": 16000,
            "track": "yw", "student_lesson_key": f"2026041{k}:lessonA", "lesson_id": f"l{k}",
            "vad_intervals_json": "[[0.25, 1.80], [2.40, 3.80]]",
            "whole_rms_db": -22.5, "cos_mect_centroid": 0.78, "cos_soup50_centroid": 0.86,
        })
    for k in range(5):
        elem_rows.append({
            "student_id": "9002", "tier": "Tier-C2", "valid_emb": True,
            "audio_path": str(p_elem), "audio_duration_sec": 4.0, "samplerate": 16000,
            "track": "yy", "student_lesson_key": f"2026041{k}:lessonB", "lesson_id": f"lb{k}",
            "vad_intervals_json": "[[0.50, 3.50]]",
            "whole_rms_db": -24.0, "cos_mect_centroid": 0.65, "cos_soup50_centroid": 0.74,
        })
    elem_rows.append({
        "student_id": "9003", "tier": "Drop", "valid_emb": True,
        "audio_path": str(p_elem), "audio_duration_sec": 4.0, "samplerate": 16000,
        "track": "yw", "student_lesson_key": "20260410:drop", "lesson_id": "ld0",
        "vad_intervals_json": "[[0.50, 3.50]]",
        "whole_rms_db": -24.0, "cos_mect_centroid": 0.30, "cos_soup50_centroid": 0.30,
    })
    pq.write_table(pa.Table.from_pylist(elem_rows), elem_dir / "stage2_clip_scores.parquet")

    return {
        "ptn_spk2id_path": ptn_spk2id_path,
        "ptn_spk2id": ptn_spk2id,
        "base_dir": base_dir,
        "pub_parquet": pub_parquet,
        "elem_dir": elem_dir,
        "p_3dspk": p_3dspk,
        "p_king": p_king,
    }


# 1. build_v3_unified_index schema, PTN-115 ID preservation, CN-Celeb1 singing, 3DSpk 8ch/48k, King trim, Elem C1/C2
def test_build_v3_unified_index_schema_alignment_and_filters(tmp_path):
    src = _make_synthetic_v3_sources(tmp_path)
    out_c1 = tmp_path / "v3_out_c1"
    summary = build_v3_unified_index(
        out_dir=out_c1,
        ptn_spk2id_path=src["ptn_spk2id_path"],
        base_index_dir=src["base_dir"],
        tier1_public_parquet=src["pub_parquet"],
        elementary_dir=src["elem_dir"],
        include_c2=False,
        min_utts_per_spk=4,
    )

    with pa.memory_map(str(out_c1 / "varlen_index.arrow"), "r") as mm:
        tbl = pa_ipc.open_file(mm).read_all()
    assert tbl.schema.equals(V3_ARROW_SCHEMA)
    # 12 base (A_id0 pruned) + 16 public (5 3DSPK + 5 KING + 6 CNC1; CNC1_THIN & short dropped) + 5 elem C1 = 33
    assert tbl.num_rows == 33
    assert summary["num_ptn_base_slots"] == 10
    assert summary["new_class_start"] == 10
    assert summary["num_new_classes"] == 4  # 3DSPK_0001, CNC1_0001, KING_0001, ELEM_9001
    assert summary["num_total_class_slots"] == 14

    d = tbl.to_pydict()
    ptn = src["ptn_spk2id"]
    for i in range(tbl.num_rows):
        spk = d["speaker_id"][i]
        cid = d["class_id"][i]
        dom = d["domain_id"][i]
        assert d["bucket_mask"][i] > 0
        if dom <= DOMAIN_CNC2:
            # Exact PTN-115 class_id preservation!
            assert cid == ptn[spk], f"Base speaker {spk} expected PTN id {ptn[spk]}, got {cid}"
            assert spk != "A_id0"  # pruned thin base speaker
        elif spk == "3DSPK_0001":
            assert dom == DOMAIN_PUBLIC_CN_MULTI
            assert d["num_channels"][i] == 8 and d["sample_rate"][i] == 48000
            assert d["needs_vad_trim"][i] is False
            assert cid >= 10
        elif spk == "KING_0001":
            assert dom == DOMAIN_PUBLIC_CHILD
            assert d["needs_vad_trim"][i] is True
            assert d["active_start_ms"][i] == 1000 and d["active_end_ms"][i] == 2500
            # Post-trim VAD span is [0, 1500]
            assert d["vad_starts_ms"][i] == [0] and d["vad_ends_ms"][i] == [1500]
            # 1.5s clip cannot fit in bucket 4 (2.0-3.0s)
            assert (d["bucket_mask"][i] & (1 << 4)) == 0
            assert (d["bucket_mask"][i] & (1 << 3)) != 0
        elif spk == "CNC1_0001":
            assert dom == DOMAIN_PUBLIC_CN_MULTI
            assert cid >= 10
        elif spk == "ELEM_9001":
            assert dom == DOMAIN_ELEMENTARY_C1
            assert d["tier"][i] == TIER_S and d["sub_tier"][i] == SUB_S
            assert d["vad_starts_ms"][i] == [250, 2400] and d["vad_ends_ms"][i] == [1800, 3800]
            assert cid == 13
        else:
            pytest.fail(f"Unexpected speaker {spk}")

    # Verify CN-Celeb1 singing tagged as SUB_B2 (exact 2 clips) and excluded by VarLenArrowIndex
    cnc1_subs = [d["sub_tier"][i] for i in range(tbl.num_rows) if d["speaker_id"][i] == "CNC1_0001"]
    assert cnc1_subs.count(SUB_B2) == 2 and cnc1_subs.count(SUB_S) == 4
    assert "CNC1_THIN" not in d["speaker_id"]
    assert "ELEM_9002" not in d["speaker_id"]  # Tier-C2 excluded by default

    # Verify --include-c2 merges Tier-C2 cleanly as TIER_A
    out_c2 = tmp_path / "v3_out_c2"
    sum_c2 = build_v3_unified_index(
        out_dir=out_c2,
        ptn_spk2id_path=src["ptn_spk2id_path"],
        base_index_dir=src["base_dir"],
        tier1_public_parquet=src["pub_parquet"],
        elementary_dir=src["elem_dir"],
        include_c2=True,
        min_utts_per_spk=4,
    )
    assert sum_c2["elementary"]["kept_c1_rows"] == 5
    assert sum_c2["elementary"]["kept_c2_rows"] == 5
    assert sum_c2["num_new_classes"] == 5


# 2. extract_v3_newclass_centroids + subcenter_warmstart expanded head shape, unit norm, and K=3 separation
def test_centroid_extraction_and_subcenter_warmstart_expanded_head(tmp_path):
    src = _make_synthetic_v3_sources(tmp_path)
    out_dir = tmp_path / "v3_idx"
    build_v3_unified_index(
        out_dir=out_dir,
        ptn_spk2id_path=src["ptn_spk2id_path"],
        base_index_dir=src["base_dir"],
        tier1_public_parquet=src["pub_parquet"],
        elementary_dir=src["elem_dir"],
        include_c2=False,
        min_utts_per_spk=4,
    )

    # Extract real new-class centroids with tiny CPU ReDimNet2Wrap (embed_dim=192)
    torch.manual_seed(7)
    tiny_bb = ReDimNet2Wrap(
        F=72, C=8, causal="none", block_1d_type="conv+att", block_2d_type="basic_resnet",
        stages_setup=[((1, 1), 1, 2, [(3, 3)], None)],
        group_divisor=4, out_channels=None, feat_type="tf",
        spec_params={"do_preemph": True, "do_spec_aug": False, "norm_signal": True},
        embed_dim=192, pooling_func="ASTP", global_context_att=True, emb_bn=False,
    ).eval()

    cent_path = out_dir / "newclass_centroids.pt"
    rep = extract_newclass_centroids(
        index_dir=out_dir,
        backbone_ckpt=Path("unused"),
        backbone_cfg=Path("unused"),
        out_path=cent_path,
        max_clips_per_spk=4,
        batch_size=4,
        num_workers=0,
        seed=42,
        model_override=tiny_bb,
        device=torch.device("cpu"),
    )
    assert rep["num_new_classes"] == 4
    assert rep["classes_with_real_centroid"] == 4
    assert rep["classes_missing_fallback"] == 0
    payload = torch.load(str(cent_path), map_location="cpu", weights_only=False)
    centroids = payload["centroids"]
    assert centroids.shape == (4, 192)
    assert torch.isfinite(centroids).all()
    assert torch.allclose(centroids.norm(dim=-1), torch.ones(4), atol=1e-5)

    # Test build_expanded_subcenter_weights + build_subcenter_weights_from_ptn115 + standalone CLI
    spk_meta = json.loads((out_dir / "spk2idx.json").read_text(encoding="utf-8"))
    class_to_ptn = spk_meta["class_to_ptn115_idx"]
    n_ptn = 10
    n_total = len(class_to_ptn)
    assert n_total == 14

    torch.manual_seed(11)
    ptn_w = torch.randn(3 * n_ptn, 192)
    expanded = build_subcenter_weights_from_ptn115(
        ptn_w,
        num_ptn_speakers=n_ptn,
        class_to_ptn115_idx=class_to_ptn,
        newclass_centroids=cent_path,
        perturb_std=0.02,
        seed=20261215,
    )
    assert expanded.shape == (n_total * 3, 192)
    assert torch.isfinite(expanded).all()

    # Every subcenter must have unit norm
    norms = expanded.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Check non-degenerate K=3 cosine separation for ALL classes and exact k=0 alignment for new classes
    w3 = expanded.view(n_total, 3, 192)
    for c in range(n_total):
        c01 = float((w3[c, 0] * w3[c, 1]).sum().item())
        c02 = float((w3[c, 0] * w3[c, 2]).sum().item())
        c12 = float((w3[c, 1] * w3[c, 2]).sum().item())
        assert c01 < 0.99995 and c02 < 0.99995 and c12 < 0.99995, (
            f"Degenerate K=3 subcenters at class {c}: {(c01, c02, c12)}"
        )
    # New classes: k=0 must match extracted centroid identically; k=1,2 at exact 1/sqrt(1+0.02^2) ~ 0.9998
    exp_cos0k = 1.0 / math.sqrt(1.0 + 0.02 * 0.02)
    exp_cos12 = 1.0 / (1.0 + 0.02 * 0.02)
    for j in range(4):
        c = 10 + j
        assert float((w3[c, 0] * centroids[j]).sum().item()) > 0.99999
        assert abs(float((w3[c, 0] * w3[c, 1]).sum().item()) - exp_cos0k) < 1e-4
        assert abs(float((w3[c, 0] * w3[c, 2]).sum().item()) - exp_cos0k) < 1e-4
        assert abs(float((w3[c, 1] * w3[c, 2]).sum().item()) - exp_cos12) < 1e-4

    # Backward compatibility check: original 3-arg call with no new classes is unchanged
    legacy_w = build_subcenter_weights_from_ptn115(ptn_w, n_ptn, [2, 4, 9])
    assert legacy_w.shape == (9, 192)
    assert torch.allclose(legacy_w[0], ptn_w[2])
    assert torch.allclose(legacy_w[1], ptn_w[n_ptn + 2])
    assert torch.allclose(legacy_w[2], ptn_w[2 * n_ptn + 2])

    # Verify E1_r2 single-center override into 0..n_ptn-1 works cleanly
    e1_head = torch.randn(3, 192)
    expanded_e1 = build_expanded_subcenter_weights(
        base_proj_weight=ptn_w,
        num_ptn_speakers=n_ptn,
        class_to_ptn115_idx=class_to_ptn,
        newclass_centroids=centroids,
        sub_k=3,
        perturb_std=0.02,
        base_override_weight=e1_head,
        base_override_ptn_indices=[2, 4, 9],
    )
    w3_e1 = expanded_e1.view(n_total, 3, 192)
    assert float((w3_e1[2, 0] * F.normalize(e1_head[0], dim=0)).sum().item()) > 0.99999
    assert float((w3_e1[9, 0] * F.normalize(e1_head[2], dim=0)).sum().item()) > 0.99999

    # Verify standalone CLI --newclass-centroids works
    ptn_ckpt_path = tmp_path / "ptn_mock.pt"
    torch.save({"model": {"projection.weight": ptn_w}}, str(ptn_ckpt_path))
    cli_out = tmp_path / "warmstart_head.pt"
    subprocess.run(
        [
            sys.executable,
            str(_ROOT / "tools/varlen_data/subcenter_warmstart.py"),
            "--ptn-ckpt", str(ptn_ckpt_path),
            "--spk2idx", str(out_dir / "spk2idx.json"),
            "--newclass-centroids", str(cent_path),
            "--out", str(cli_out),
        ],
        check=True,
    )
    cli_saved = torch.load(str(cli_out), map_location="cpu", weights_only=False)
    assert tuple(cli_saved["weight"].shape) == (n_total * 3, 192)

    # Zero-shock Step-0 loss check with ChunkedAsymmetricSubCenterSphereFace2
    head = ChunkedAsymmetricSubCenterSphereFace2(192, n_total, sub_k=3, margin_base=0.25, init_bias=-1.5)
    with torch.no_grad():
        head.weight.copy_(expanded)
    emb = centroids.clone().requires_grad_(True)
    labels = torch.tensor([10, 11, 12, 13], dtype=torch.long)
    pos_cos, loss = head(emb, labels, durations_sec=torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.isfinite(loss) and float(pos_cos.min().item()) > 0.999
    loss.backward()
    assert torch.isfinite(emb.grad).all() and torch.isfinite(head.weight.grad).all()


# 3. augs_classroom V3 augs (rtc_digital_zero, whisper_low_rms) & backward-compat opt-in
def test_augs_classroom_v3_rtc_zero_whisper_rms_and_backward_compat():
    sr = 16000
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    speech = (0.25 * np.sin(2.0 * math.pi * 260.0 * t) + 0.08 * np.sin(2.0 * math.pi * 520.0 * t)).astype(np.float32)

    # 3a. rtc_digital_zero zeroes 5%-35% of waveform samples
    zero_fracs = []
    for sd in range(20):
        out = apply_rtc_digital_zero(speech, sr, random.Random(100 + sd))
        assert out.shape == speech.shape and np.isfinite(out).all()
        z_frac = float((out == 0.0).mean())
        zero_fracs.append(z_frac)
        assert 0.04 <= z_frac <= 0.37, f"Out-of-range zero fraction {z_frac}"
        # Non-zero samples must remain intact
        nz = out != 0.0
        assert np.allclose(out[nz], speech[nz])
    assert max(zero_fracs) - min(zero_fracs) > 0.10

    # 3b. whisper_low_rms scales active speech to -36..-26 dBFS + low-SNR room floor + HF tilt + 16-bit PCM quant
    rms_dbs = []
    for sd in range(20):
        out = apply_whisper_low_rms(speech, sr, random.Random(200 + sd))
        assert out.shape == speech.shape and np.isfinite(out).all()
        assert float(np.max(np.abs(out))) <= 1.0
        rms = float(np.sqrt(np.mean(out * out) + 1e-12))
        db = 20.0 * math.log10(max(rms, 1e-8))
        rms_dbs.append(db)
        assert -37.5 <= db <= -24.5, f"Whisper RMS out of expected range: {db:.2f} dBFS"
    assert max(rms_dbs) - min(rms_dbs) > 4.0

    # 3c. Backward compatibility: default enable_v3_augs=False vs opt-in enable_v3_augs=True
    aug_v2 = ClassroomAugmentor(musan_root=None, sim_rir_root=None, classroom_rir_list=None, enable_classroom_channel=True)
    assert aug_v2.enable_v3_augs is False
    aug_v3 = ClassroomAugmentor(
        musan_root=None, sim_rir_root=None, classroom_rir_list=None,
        enable_classroom_channel=True, enable_v3_augs=True,
        rtc_zero_prob=1.0, whisper_rms_prob=1.0,
    )
    out_v3 = aug_v3(speech, dur_s=2.0, sub_tier=10, rng=random.Random(77))
    assert out_v3.shape == speech.shape and np.isfinite(out_v3).all()
    rms_v3_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(out_v3 * out_v3) + 1e-12)), 1e-8))
    assert -40.0 <= rms_v3_db <= -24.0
    # RTC digital zero runs AFTER whisper, so exact 0.0 dropout frames survive!
    assert float((out_v3 == 0.0).mean()) >= 0.04


# 4. dataset_varlen: random single-mic 8ch, 48kHz->16kHz resample, King VAD trim, 6-domain bucket stratification
def test_dataset_varlen_v3_multichannel_resample_trim_and_domain_stratification(tmp_path):
    src = _make_synthetic_v3_sources(tmp_path)
    out_dir = tmp_path / "v3_ds_test"
    build_v3_unified_index(
        out_dir=out_dir,
        ptn_spk2id_path=src["ptn_spk2id_path"],
        base_index_dir=src["base_dir"],
        tier1_public_parquet=src["pub_parquet"],
        elementary_dir=src["elem_dir"],
        include_c2=False,
        min_utts_per_spk=4,
    )

    idx = VarLenArrowIndex(out_dir / "varlen_index.arrow", allow_singing_b2=False, allow_gray_b3=False)
    assert idx.has_v3_domains is True
    ds = VarLenAudioDataset(idx, mode="varlen", augmentor=None)

    # 4a. 3DSpeaker 8ch/48kHz -> resampled to 16kHz AND random single channel picked (not constant ch0 or 8-ch mean)
    spks = idx.table["speaker_id"].to_pylist()
    row_3d = spks.index("3DSPK_0001")
    seen_rms = []
    for sd in range(25):
        item = ds.fetch_item(row_3d, min_s=2.0, max_s=2.0, pad_s=2.0, seed=500 + sd)
        assert item["sample_weight"] == 1.0
        assert item["length"] == 32000  # 2.0s at 16kHz (resampled from 48kHz!)
        seg = item["wav"][: item["length"]]
        rms = float(np.sqrt(np.mean(seg * seg)))
        seen_rms.append(round(rms, 3))
    # Channel amplitudes are 0.1..0.8 (RMS ~0.071..0.566); mean of 8 channels would be constant (~0.194)
    assert len(set(seen_rms)) >= 4, f"Expected multiple distinct single channels selected, got RMS set {set(seen_rms)}"
    # Verify high-amplitude channels (>0.40 RMS -> ch 6/7) are selected (impossible if always ch0 or mean)
    assert max(seen_rms) > 0.40 and min(seen_rms) < 0.15

    # 4b. King-ASR-EN-Kid needs_vad_trim=True -> slices [1.0s, 2.5s] active tone before cropping
    row_king = spks.index("KING_0001")
    for sd in range(10):
        item = ds.fetch_item(row_king, min_s=0.75, max_s=1.25, pad_s=1.25, seed=800 + sd)
        assert item["sample_weight"] == 1.0
        seg = item["wav"][: item["length"]]
        # Outside [1.0, 2.5] is pure 0.0; inside is 0.35*sin (RMS ~0.247).
        # After trim, EVERY crop must be pure active speech with RMS ~0.247!
        rms = float(np.sqrt(np.mean(seg * seg)))
        assert rms > 0.20, f"King trim failed; captured silent margin with RMS={rms:.4f}"

    # 4c. Per-bucket domain stratification across all 6 domains (0..5)
    custom_ratios = (0.15, 0.25, 0.10, 0.20, 0.15, 0.15)
    pools = idx.build_stratified_bucket_pools(epoch_seed=123, target_ratios=custom_ratios, samples_per_bucket=1000)
    for b_id in (0, 1, 2, 3, 4):
        doms = idx.domain_id[pools[b_id]]
        counts = {d: int((doms == d).sum()) for d in range(6)}
        for d_id, expected_r in enumerate(custom_ratios):
            assert abs(counts[d_id] / 1000.0 - expected_r) < 0.02, (
                f"Bucket {b_id} domain {d_id} ratio mismatch: {counts}"
            )


# 5. MaskedSpecAug: length-adaptive (T_valid >= 1.0s only) and strictly masked within valid frames
def test_masked_spec_aug_length_adaptive_and_valid_frame_bounded():
    torch.manual_seed(0)
    spec_aug = MaskedSpecAug(
        freq_mask_width=(4, 8),
        time_mask_width=(5, 10),
        num_freq_masks=1,
        num_time_masks=1,
        min_valid_frames=100,
        max_time_mask_ratio=0.15,
    ).train()

    # Batch of 2: sample 0 has T_valid=60 (<1.0s, must NOT be masked), sample 1 has T_valid=220 (>=1.0s, masked in [0..220))
    B, F_bins, T = 2, 72, 300
    x = torch.ones((B, F_bins, T), dtype=torch.float32) * 2.5
    mask = torch.zeros((B, 1, T), dtype=torch.float32)
    mask[0, 0, :60] = 1.0
    mask[1, 0, :220] = 1.0
    x = x * mask

    y = spec_aug(x, mask)
    # Sample 0 (<1.0s): untouched inside valid frames AND zero in padded tail
    assert torch.equal(y[0], x[0])
    # Sample 1 (>=1.0s): masked strictly inside [0, 220), padded tail [220, 300) strictly zero
    assert float((y[1, :, :220] == 0.0).float().mean().item()) > 0.02
    assert float(y[1, :, 220:].abs().max().item()) == 0.0

    # Eval mode: bit-for-bit no-op
    spec_aug.eval()
    assert torch.equal(spec_aug(x, mask), x)

    # Integration with ReDimNet2Wrap via enable_masked_spec_aug_: zero state_dict diff and eval-mode identity
    bb = ReDimNet2Wrap(
        F=72, C=8, causal="none", block_1d_type="conv+att", block_2d_type="basic_resnet",
        stages_setup=[((1, 1), 1, 2, [(3, 3)], None)],
        group_divisor=4, out_channels=None, feat_type="tf",
        spec_params={"do_preemph": True, "do_spec_aug": False, "norm_signal": True},
        embed_dim=32, pooling_func="ASTP", global_context_att=True, emb_bn=False,
    )
    keys_before = list(bb.state_dict().keys())
    assert enable_masked_spec_aug_(bb, min_valid_frames=100) is True
    assert list(bb.state_dict().keys()) == keys_before
    wav = torch.randn(2, 32000)
    lens = torch.tensor([8000, 32000], dtype=torch.long)
    bb.train()
    emb_tr = bb(wav, lengths=lens)
    assert emb_tr.shape == (2, 32) and torch.isfinite(emb_tr).all()
    bb.eval()
    emb_ev1 = bb(wav, lengths=lens)
    emb_ev2 = bb(wav, lengths=lens)
    assert torch.equal(emb_ev1, emb_ev2)
