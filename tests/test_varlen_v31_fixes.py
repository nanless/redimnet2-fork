import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest
import soundfile as sf
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from redimnet2.layers.features_tf import MaskedSpecAug, NormalizeAudio
from tools.varlen_data.subcenter_warmstart import (
    ChunkedAsymmetricSubCenterSphereFace2,
    build_expanded_subcenter_weights,
)
from tools.varlen_train.augs_classroom import (
    ClassroomAugmentor,
    apply_rtc_digital_zero,
    apply_whisper_low_rms,
)
from tools.varlen_train.dataset_varlen import (
    VarLenArrowIndex,
    VarLenAudioDataset,
    _trim_active_span,
)
from tools.varlen_train.train_varlen_ddp import (
    build_epoch_microbatches,
    compute_dead_class_ids,
    register_base_head_grad_hook,
)


def _write_arrow(path: Path, rows: dict) -> Path:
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
    ])
    tbl = pa.table(rows, schema=schema)
    with pa.OSFile(str(path), "wb") as sink:
        with pa_ipc.new_file(sink, schema) as writer:
            writer.write_table(tbl)
    return path


def test_subcenter_warmstart_v31_gamma_target_norm_and_new_perturb():
    torch.manual_seed(42)
    n_base, n_new, dim = 10, 24, 32
    # Give PTN base weights varied native norms ~0.25..0.55 (NOT 1.0)
    scales = torch.linspace(0.25, 0.55, n_base * 3).unsqueeze(1)
    base_w = F.normalize(torch.randn(n_base * 3, dim), dim=-1) * scales

    # Build a realistic moderate cone (||mu|| ~ 0.75, off-diag mean cos ~ 0.55)
    mu = F.normalize(torch.ones(1, dim), dim=-1)
    raw_c = F.normalize(0.75 * mu + 0.65 * F.normalize(torch.randn(n_new, dim), dim=-1), dim=-1)
    c2ptn = list(range(n_base)) + [-1] * n_new
    names = [f"ELEM_{i:04d}" for i in range(n_new)]

    w_g0 = build_expanded_subcenter_weights(
        base_proj_weight=base_w, num_ptn_speakers=n_base, class_to_ptn115_idx=c2ptn,
        newclass_centroids=raw_c, sub_k=3, perturb_std=0.0, new_perturb_std=0.15,
        newclass_speaker_names=names, center_new_by_corpus=True, center_gamma=0.0,
        target_norm=0.355, normalize=False,
    ).view(n_base + n_new, 3, dim)

    w_g50 = build_expanded_subcenter_weights(
        base_proj_weight=base_w, num_ptn_speakers=n_base, class_to_ptn115_idx=c2ptn,
        newclass_centroids=raw_c, sub_k=3, perturb_std=0.0, new_perturb_std=0.15,
        newclass_speaker_names=names, center_new_by_corpus=True, center_gamma=0.50,
        target_norm=0.355, normalize=False,
    ).view(n_base + n_new, 3, dim)

    w_g100 = build_expanded_subcenter_weights(
        base_proj_weight=base_w, num_ptn_speakers=n_base, class_to_ptn115_idx=c2ptn,
        newclass_centroids=raw_c, sub_k=3, perturb_std=0.0, new_perturb_std=0.15,
        newclass_speaker_names=names, center_new_by_corpus=True, center_gamma=1.0,
        target_norm=0.355, normalize=False,
    ).view(n_base + n_new, 3, dim)

    # 1) PTN base slots keep EXACT native PTN weights & norms (untouched by perturb_std=0.0 & target_norm)
    expected_base = base_w.view(3, n_base, dim).transpose(0, 1).contiguous()
    assert torch.allclose(w_g50[:n_base], expected_base, atol=1e-6)
    assert not torch.allclose(w_g50[:n_base].norm(dim=-1), torch.ones(n_base, 3), atol=1e-2)

    # 2) New-class subcenter weights have exact norm 0.355
    new_norms = w_g50[n_base:].norm(dim=-1)
    assert torch.allclose(new_norms, torch.full_like(new_norms, 0.355), atol=1e-5)

    # 3) New-class k=0,1,2 have orthogonal 0.15 perturbation separation (~1/sqrt(1+0.15^2) = 0.9889)
    new_unit = F.normalize(w_g50[n_base:], dim=-1)
    cos01 = (new_unit[:, 0, :] * new_unit[:, 1, :]).sum(dim=-1)
    cos02 = (new_unit[:, 0, :] * new_unit[:, 2, :]).sum(dim=-1)
    cos12 = (new_unit[:, 1, :] * new_unit[:, 2, :]).sum(dim=-1)
    exp_0k = 1.0 / math.sqrt(1.0 + 0.15 * 0.15)
    exp_12 = 1.0 / (1.0 + 0.15 * 0.15)
    assert torch.allclose(cos01, torch.full_like(cos01, exp_0k), atol=1e-4)
    assert torch.allclose(cos02, torch.full_like(cos02, exp_0k), atol=1e-4)
    assert torch.allclose(cos12, torch.full_like(cos12, exp_12), atol=1e-4)

    # 4) Soft centering (gamma=0.50) reduces cone pairwise cosine vs raw AND warps less than gamma=1.0
    u0 = F.normalize(w_g0[n_base:, 0, :], dim=-1)
    u50 = F.normalize(w_g50[n_base:, 0, :], dim=-1)
    u100 = F.normalize(w_g100[n_base:, 0, :], dim=-1)
    def _offdiag_mean(u):
        s = u @ u.T
        s.fill_diagonal_(0.0)
        return float(s.sum().item() / (u.size(0) * (u.size(0) - 1)))
    assert _offdiag_mean(u50) < _offdiag_mean(u0) - 0.15
    # Less warp from original raw_c under gamma=0.50 than gamma=1.0
    cos_to_raw_50 = float((u50 * raw_c).sum(dim=-1).mean().item())
    cos_to_raw_100 = float((u100 * raw_c).sum(dim=-1).mean().item())
    assert cos_to_raw_50 > cos_to_raw_100 + 0.05


def test_dead_class_exclusion_and_base_head_lr_mult_hook(tmp_path):
    sr = 16000
    wav_p = tmp_path / "a.wav"
    sf.write(str(wav_p), 0.2 * np.sin(2 * np.pi * 300 * np.linspace(0, 2.0, 2 * sr, dtype=np.float32)), sr)

    # Total 10 classes: active={0, 2, 7, 8}; dead={1, 3, 4, 5, 6, 9}
    rows = {
        "speaker_id": ["s0", "s2", "s7", "s8"],
        "class_id": [0, 2, 7, 8],
        "dataset_id": [0, 0, 1, 1],
        "domain_id": [0, 0, 4, 5],
        "audio_path": [str(wav_p)] * 4,
        "rec_key": ["r0", "r1", "r2", "r3"],
        "tier": [1] * 4,
        "sub_tier": [10] * 4,
        "dur_ms": [2000] * 4,
        "rms_db": [-20.0] * 4,
        "snr_db": [20.0] * 4,
        "mect_cos": [0.8] * 4,
        "clip_sim": [0.8] * 4,
        "iso_lang": ["zh"] * 4,
        "vad_starts_ms": [[0]] * 4,
        "vad_ends_ms": [[2000]] * 4,
        "word_starts_ms": [[]] * 4,
        "word_ends_ms": [[]] * 4,
        "word_flags": [[]] * 4,
        "bucket_mask": [0b11111] * 4,
    }
    arrow_path = _write_arrow(tmp_path / "idx.arrow", rows)
    idx = VarLenArrowIndex(arrow_path, excluded_classes={2})
    dead = compute_dead_class_ids(idx, num_classes=10)
    assert dead == {1, 2, 3, 4, 5, 6, 9}

    # Verify dead classes get identically zero grad in SphereFace2 AND base_head_lr_mult scales base rows by 0.25x
    torch.manual_seed(3)
    emb = F.normalize(torch.randn(2, 16), dim=-1)
    labels = torch.tensor([0, 8], dtype=torch.long)

    h_ref = ChunkedAsymmetricSubCenterSphereFace2(16, 10, sub_k=3, margin_base=0.25, init_bias=-2.0, excluded_classes=sorted(dead))
    h_hook = ChunkedAsymmetricSubCenterSphereFace2(16, 10, sub_k=3, margin_base=0.25, init_bias=-2.0, excluded_classes=sorted(dead))
    h_hook.load_state_dict(h_ref.state_dict())
    # Base classes = 0..5 (new_class_start=6), base_head_lr_mult=2.0 vs head_lr_mult=8.0 -> 0.25x
    register_base_head_grad_hook(h_hook, new_class_start=6, sub_k=3, base_head_lr_mult=2.0, head_lr_mult=8.0)

    _, l_ref = h_ref(emb, labels)
    l_ref.backward()
    _, l_hook = h_hook(emb, labels)
    l_hook.backward()

    for dc in dead:
        assert h_hook.weight.grad[dc * 3 : dc * 3 + 3].abs().max().item() == 0.0
    assert torch.allclose(h_hook.weight.grad[: 6 * 3], 0.25 * h_ref.weight.grad[: 6 * 3], atol=1e-6)
    assert torch.allclose(h_hook.weight.grad[6 * 3 :], h_ref.weight.grad[6 * 3 :], atol=1e-6)


def test_dataset_enable_kd_a1_prob_and_bucket4_gate(tmp_path):
    sr = 16000
    t = np.linspace(0, 5.0, 5 * sr, dtype=np.float32)
    wav_p = tmp_path / "tone5s.wav"
    sf.write(str(wav_p), (0.25 * np.sin(2 * np.pi * 260 * t)).astype(np.float32), sr)
    rows = {
        "speaker_id": ["s0"], "class_id": [0], "dataset_id": [0], "domain_id": [0],
        "audio_path": [str(wav_p)], "rec_key": ["r0"], "tier": [1], "sub_tier": [10],
        "dur_ms": [5000], "rms_db": [-18.0], "snr_db": [20.0], "mect_cos": [0.8], "clip_sim": [0.8],
        "iso_lang": ["en"], "vad_starts_ms": [[0]], "vad_ends_ms": [[5000]],
        "word_starts_ms": [[]], "word_ends_ms": [[]], "word_flags": [[]], "bucket_mask": [0b111111111],
    }
    idx = VarLenArrowIndex(_write_arrow(tmp_path / "idx.arrow", rows))

    flags = []
    def spy_aug(seg, dur_s, sub_tier, rng, strong_decouple=False):
        flags.append((dur_s, strong_decouple))
        return seg

    # 1) enable_kd=False: ZERO anchor1_len and ZERO strong_decouple even in varlen_distill
    ds_nokd = VarLenAudioDataset(idx, mode="varlen_distill", augmentor=spy_aug, loo_store=None, enable_kd=False)
    for sd in range(40):
        it = ds_nokd.fetch_item(0, 0.50, 0.75, 0.75, seed=100 + sd)
        assert it["anchor1_len"] == 0
        assert it["has_anchor"] is False
    assert all(not sd_flag for _, sd_flag in flags)

    # 2) enable_kd=True, loo_store=None, a1_prob=0.35:
    #    - Short (<2.0s) triggers ~35% (NOT 100%)
    flags.clear()
    ds_kd = VarLenAudioDataset(idx, mode="varlen_distill", augmentor=spy_aug, loo_store=None, enable_kd=True, a1_prob=0.35)
    a1_hits = 0
    for sd in range(200):
        it = ds_kd.fetch_item(0, 0.50, 0.75, 0.75, seed=1000 + sd)
        if it["anchor1_len"] > 0:
            a1_hits += 1
            assert flags[-1][1] is True
        else:
            assert flags[-1][1] is False
    rate = a1_hits / 200.0
    assert 0.22 <= rate <= 0.48, f"Expected ~0.35 Anchor-1 fire rate, got {rate:.3f}"

    #    - Bucket 4 (2.0-3.0s) NEVER triggers Anchor-1 or strong_decouple when loo_store=None!
    flags.clear()
    for sd in range(50):
        it = ds_kd.fetch_item(0, 2.00, 3.00, 3.00, seed=2000 + sd)
        assert it["anchor1_len"] == 0
        assert flags[-1][1] is False

    # 3) Even with a LOO store present (returning None for single-rec speaker), Bucket 4 NEVER sets strong_decouple=True
    class _EmptyLOO:
        def get_loo_centroid(self, cls_id, rec_key):
            return None

    flags.clear()
    ds_loo = VarLenAudioDataset(idx, mode="varlen_distill", augmentor=spy_aug, loo_store=_EmptyLOO(), enable_kd=True, a1_prob=0.35)
    for sd in range(30):
        it = ds_loo.fetch_item(0, 2.00, 3.00, 3.00, seed=3000 + sd)
        assert flags[-1][1] is False


def test_dynamic_rms_active_trim_and_seek_read(tmp_path, monkeypatch):
    sr = 16000
    # 1) Quiet clip (-36 dBFS) with hardcoded rms_db=-24.0: dynamic RMS prevents short-gate failure
    t2 = np.linspace(0, 2.0, 2 * sr, dtype=np.float32)
    quiet = (0.022 * np.sin(2 * np.pi * 240 * t2)).astype(np.float32)  # ~ -36 dBFS
    p_quiet = tmp_path / "quiet.wav"
    sf.write(str(p_quiet), quiet, sr, subtype="FLOAT")

    # 2) Leading/trailing silence clip with trivial VAD [(0, 4000)]: 1.5s zero + 1.0s tone + 1.5s zero
    sil_wav = np.zeros(4 * sr, dtype=np.float32)
    t1 = np.linspace(0, 1.0, sr, dtype=np.float32)
    sil_wav[int(1.5 * sr) : int(2.5 * sr)] = (0.30 * np.sin(2 * np.pi * 320 * t1)).astype(np.float32)
    p_sil = tmp_path / "sil_pad.wav"
    sf.write(str(p_sil), sil_wav, sr, subtype="FLOAT")
    s_i, e_i = _trim_active_span(sil_wav, sr)
    assert int(1.3 * sr) <= s_i <= int(1.55 * sr) and int(2.45 * sr) <= e_i <= int(2.7 * sr)

    # 3) Long 35.0s uncompressed WAV -> must use seek-based partial read (NOT full sf.read!)
    t35 = np.linspace(0, 35.0, 35 * sr, dtype=np.float32)
    long_wav = (0.20 * np.sin(2 * np.pi * 280 * t35)).astype(np.float32)
    p_long = tmp_path / "long35s.wav"
    sf.write(str(p_long), long_wav, sr, subtype="PCM_16")

    rows = {
        "speaker_id": ["q0", "s0", "l0"],
        "class_id": [0, 1, 2],
        "dataset_id": [0, 0, 0],
        "domain_id": [4, 4, 4],
        "audio_path": [str(p_quiet), str(p_sil), str(p_long)],
        "rec_key": ["r0", "r1", "r2"],
        "tier": [1, 1, 1],
        "sub_tier": [10, 10, 10],
        "dur_ms": [2000, 4000, 35000],
        "rms_db": [-24.0, -24.0, -24.0],
        "snr_db": [20.0, 20.0, 20.0],
        "mect_cos": [0.8, 0.8, 0.8],
        "clip_sim": [0.8, 0.8, 0.8],
        "iso_lang": ["zh", "zh", "zh"],
        "vad_starts_ms": [[0], [0], [10000]],
        "vad_ends_ms": [[2000], [4000], [25000]],
        "word_starts_ms": [[], [], []],
        "word_ends_ms": [[], [], []],
        "word_flags": [[], [], []],
        "bucket_mask": [0b11111, 0b11111, 0b111111111],
    }
    idx = VarLenArrowIndex(_write_arrow(tmp_path / "idx.arrow", rows))
    ds = VarLenAudioDataset(idx, mode="varlen", augmentor=None, enable_kd=False)

    # Check quiet clip passes and crops cleanly
    it_q = ds.fetch_item(0, 0.50, 0.75, 0.75, seed=7)
    assert it_q["sample_weight"] == 1.0 and float(np.sqrt(np.mean(it_q["wav"][: it_q["length"]] ** 2))) > 0.01

    # Check silence-padded clip crops inside active region (never pure silence)
    for sd in range(10):
        it_s = ds.fetch_item(1, 0.50, 0.75, 0.75, seed=50 + sd)
        seg_s = it_s["wav"][: it_s["length"]]
        assert float(np.sqrt(np.mean(seg_s * seg_s))) > 0.12

    # Check >30s WAV uses sf.SoundFile seek read instead of sf.read!
    orig_read = sf.read
    def _forbid_full_read(path, *a, **kw):
        if str(path) == str(p_long):
            raise AssertionError("sf.read must NOT be called for >30s WAV; use SoundFile seek!")
        return orig_read(path, *a, **kw)

    monkeypatch.setattr(sf, "read", _forbid_full_read)
    it_l = ds.fetch_item(2, 2.0, 3.0, 3.0, seed=99)
    assert it_l["sample_weight"] == 1.0
    assert it_l["length"] >= int(2.0 * sr)
    assert float(np.sqrt(np.mean(it_l["wav"][: it_l["length"]] ** 2))) > 0.10


def test_vectorized_masked_spec_aug_batch_mixed_lengths():
    torch.manual_seed(12)
    aug = MaskedSpecAug(
        freq_mask_width=(4, 8),
        time_mask_width=(5, 12),
        num_freq_masks=2,
        num_time_masks=2,
        min_valid_frames=100,
        max_time_mask_ratio=0.15,
    ).train()
    lens = [40, 99, 100, 180, 260]
    B, F_bins, T = len(lens), 72, 300
    x = torch.ones((B, F_bins, T), dtype=torch.float32) * 3.0
    mask = torch.zeros((B, 1, T), dtype=torch.float32)
    for i, lv in enumerate(lens):
        mask[i, 0, :lv] = 1.0
    x = x * mask

    y = aug(x, mask)
    # Samples with t_valid < 100 untouched
    assert torch.equal(y[0], x[0])
    assert torch.equal(y[1], x[1])
    # Samples with t_valid >= 100 masked strictly inside [0, t_valid) and tail stays exact 0.0
    for i in (2, 3, 4):
        lv = lens[i]
        assert float((y[i, :, :lv] == 0.0).float().mean().item()) > 0.03
        assert float(y[i, :, lv:].abs().max().item()) == 0.0

    # Eval mode is exact identity
    aug.eval()
    assert torch.equal(aug(x, mask), x)


def test_v31_augs_short_guard_whisper_survives_normalize_and_spot_check(tmp_path):
    sr = 16000
    # 1) Short guard: 0.40s clip must NEVER be zeroed by apply_rtc_digital_zero
    short_wav = (0.25 * np.sin(2 * np.pi * 250 * np.linspace(0, 0.40, int(0.40 * sr), dtype=np.float32))).astype(np.float32)
    for sd in range(10):
        out_s = apply_rtc_digital_zero(short_wav, sr, random.Random(sd))
        assert np.array_equal(out_s, short_wav)
    aug_short = ClassroomAugmentor(
        musan_root=None, sim_rir_root=None, classroom_rir_list=None,
        enable_classroom_channel=False, enable_v3_augs=True,
        rtc_zero_prob=1.0, whisper_rms_prob=0.0,
    )
    out_aug_s = aug_short(short_wav, dur_s=0.40, sub_tier=10, rng=random.Random(1), strong_decouple=True)
    assert float((out_aug_s == 0.0).mean()) < 0.01

    # 2) Whisper survives NormalizeAudio (norm_signal: true)
    t2 = np.linspace(0, 2.0, 2 * sr, dtype=np.float32)
    clean = (
        0.22 * np.sin(2 * np.pi * 220 * t2)
        + 0.12 * np.sin(2 * np.pi * 1200 * t2)
        + 0.08 * np.sin(2 * np.pi * 3600 * t2)
    ).astype(np.float32)
    whisper = apply_whisper_low_rms(clean, sr, random.Random(42))
    norm = NormalizeAudio()
    n_clean = norm(torch.from_numpy(clean).unsqueeze(0))
    n_whisper = norm(torch.from_numpy(whisper).unsqueeze(0))
    cos = float(F.cosine_similarity(n_clean, n_whisper, dim=-1).item())
    assert cos < 0.985, f"Whisper aug did not survive NormalizeAudio (cos={cos:.5f})"

    # 3) Startup spot-check raises FileNotFoundError when aug_cache has missing files
    bad_cache = tmp_path / "bad_aug_lists.json"
    bad_cache.write_text(json.dumps({
        "musan": [str(tmp_path / "missing_musan.wav")],
        "sim_rirs": [str(tmp_path / "missing_sim.wav")],
        "classroom_rirs": [str(tmp_path / "missing_cls.pkl")],
    }), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        ClassroomAugmentor(aug_cache=bad_cache, enable_classroom_channel=True)


def test_seniortalk_regex_and_stage3_weights(tmp_path):
    spk_re = re.compile(r"_[DS]0*(\d+)")
    for d_name, s_name, expected in [
        ("seniortalk_mossformergan_D033", "seniortalk_mossformergan_S0033", "D033"),
        ("seniortalk_mossformergan_D168", "seniortalk_mossformergan_S0168", "D168"),
        ("seniortalk_mossformergan_D248", "seniortalk_mossformergan_S0248", "D248"),
    ]:
        assert f"D{int(spk_re.search(d_name).group(1)):03d}" == expected
        assert f"D{int(spk_re.search(s_name).group(1)):03d}" == expected

    # Verify build_epoch_microbatches Stage-3 l_weights gives ~80% >= 4.5s on long half
    sr = 16000
    wav_p = tmp_path / "a.wav"
    sf.write(str(wav_p), 0.2 * np.sin(2 * np.pi * 250 * np.linspace(0, 1.0, sr, dtype=np.float32)), sr)
    rows = {
        "speaker_id": [f"s{i}" for i in range(4)],
        "class_id": [0, 1, 2, 3],
        "dataset_id": [0, 0, 1, 2],
        "domain_id": [0, 0, 1, 2],
        "audio_path": [str(wav_p)] * 4,
        "rec_key": [f"r{i}" for i in range(4)],
        "tier": [1] * 4, "sub_tier": [10] * 4, "dur_ms": [10000] * 4, "rms_db": [-20.0] * 4,
        "snr_db": [20.0] * 4, "mect_cos": [0.8] * 4, "clip_sim": [0.8] * 4, "iso_lang": ["zh"] * 4,
        "vad_starts_ms": [[0]] * 4, "vad_ends_ms": [[10000]] * 4,
        "word_starts_ms": [[]] * 4, "word_ends_ms": [[]] * 4, "word_flags": [[]] * 4,
        "bucket_mask": [0b111111111] * 4,
    }
    idx = VarLenArrowIndex(_write_arrow(tmp_path / "idx.arrow", rows))
    mbs = build_epoch_microbatches(
        index=idx, mode="e4_stage3", epoch=1, steps_per_epoch=400, rank=0, world_size=1,
        bucket_scale=0.5, total_pool_size=2000, spk_temp_alpha=0.75,
    )
    long_mbs = [mb for mb in mbs if mb[0][3] >= 3.0]
    assert len(long_mbs) == 400
    ge_45 = sum(1 for mb in long_mbs if mb[0][1] >= 4.5)
    assert 0.72 <= (ge_45 / 400.0) <= 0.88, f"Expected ~80% >= 4.5s in Stage-3 long half, got {ge_45/400:.3f}"
