import builtins
import copy
import hashlib
import json
import os
import random
import socket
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
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_WESPEAKER = _ROOT / "applications" / "speaker_rec"
if str(_WESPEAKER) not in sys.path:
    sys.path.insert(0, str(_WESPEAKER))

from redimnet2.layers.blocks import SymmetricalDWMixer
from redimnet2.layers.features import MelBanks, NormalizeAudio as MelNormalizeAudio
from redimnet2.layers.features_tf import SpectralFeaturesTF, TFSpectrogram
from redimnet2.layers.layernorm import LayerNorm, MaskedLayerNorm
from redimnet2.layers.masking import (
    MaskSequential,
    MaskedBatchNorm1d,
    make_sample_mask,
)
from redimnet2.layers.poolings import ASTP
from redimnet2.redimnet2 import ReDimNet2Wrap
from tools.varlen_data.build_varlen_index import (
    SUB_B2,
    SUB_S,
    TIER_B,
    TIER_S,
    _process_one_shard,
    extract_gap_aware_word_islands,
)
from tools.varlen_data.subcenter_warmstart import ChunkedAsymmetricSubCenterSphereFace2
from tools.varlen_eval.run_e0_four_tier_eval import (
    append_eval_ledger,
    collect_provenance,
    compute_verification_metrics,
    energy_onset_crop,
    load_b6_any_checkpoint,
    sustained_energy_crop,
    verify_onnx_parity,
)
from tools.varlen_train.dataset_varlen import VarLenArrowIndex, VarLenAudioDataset
from tools.varlen_train.train_varlen_ddp import (
    CombinedModel,
    build_optimizer_param_groups,
    load_rolling_state,
    mix_sample_seed,
    prepare_metrics_log,
    save_rolling_state,
    update_ema_backbone_,
)

SOUP_CKPT = Path("/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e4_candidates/soup_50_e1_e4.pt")
PTN115_CKPT = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/ptn_115.pt")
LM_CFG = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/lm_config.yaml")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _sync_bn_worker(rank: int, world_size: int, port: int, x_full_list, grad_out_list, w_list, b_list, out_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        x_full = torch.tensor(x_full_list, dtype=torch.float32)
        g_full = torch.tensor(grad_out_list, dtype=torch.float32)
        b_half = x_full.size(0) // world_size
        x_loc = x_full[rank * b_half : (rank + 1) * b_half].clone().detach().requires_grad_(True)
        g_loc = g_full[rank * b_half : (rank + 1) * b_half]

        bn = MaskedBatchNorm1d(x_full.size(1), momentum=0.1, eps=1e-5).train()
        bn.sync_bn = True
        with torch.no_grad():
            bn.weight.copy_(torch.tensor(w_list, dtype=torch.float32))
            bn.bias.copy_(torch.tensor(b_list, dtype=torch.float32))

        y_loc = bn(x_loc)
        loss = (y_loc * g_loc).sum()
        loss.backward()

        out_queue.put((
            rank,
            y_loc.detach().numpy(),
            x_loc.grad.detach().numpy(),
            bn.weight.grad.detach().numpy(),
            bn.bias.grad.detach().numpy(),
            bn.running_mean.detach().numpy(),
            bn.running_var.detach().numpy(),
        ))
    finally:
        dist.destroy_process_group()


# 1. MaskedBatchNorm differentiable sync_bn gradient check
def test_masked_bn_sync_bn_differentiable_gradient_exact():
    torch.manual_seed(123)
    B, C = 8, 12
    x_full = torch.randn(B, C, requires_grad=True)
    g_full = torch.randn(B, C)
    w = torch.randn(C) + 1.0
    b = torch.randn(C) * 0.3

    ref_bn = nn.BatchNorm1d(C, momentum=0.1, eps=1e-5).train()
    with torch.no_grad():
        ref_bn.weight.copy_(w)
        ref_bn.bias.copy_(b)
    y_ref = ref_bn(x_full)
    (y_ref * g_full).sum().backward()

    port = _find_free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(
        _sync_bn_worker,
        args=(2, port, x_full.detach().tolist(), g_full.tolist(), w.tolist(), b.tolist(), q),
        nprocs=2,
        join=True,
    )
    results = {}
    for _ in range(2):
        r, y_l, xg_l, wg_l, bg_l, rm_l, rv_l = q.get()
        results[r] = (y_l, xg_l, wg_l, bg_l, rm_l, rv_l)

    y_sync = torch.from_numpy(np.concatenate([results[0][0], results[1][0]], axis=0))
    xg_sync = torch.from_numpy(np.concatenate([results[0][1], results[1][1]], axis=0))
    wg_sync = torch.from_numpy(results[0][2] + results[1][2])
    bg_sync = torch.from_numpy(results[0][3] + results[1][3])
    rm_sync = torch.from_numpy(results[0][4])
    rv_sync = torch.from_numpy(results[0][5])

    assert (y_sync - y_ref.detach()).abs().max().item() < 1e-5
    assert (xg_sync - x_full.grad).abs().max().item() < 1e-5, (
        f"sync_bn cross-rank dL/dx mismatch: {(xg_sync - x_full.grad).abs().max().item()}"
    )
    assert (wg_sync - ref_bn.weight.grad).abs().max().item() < 1e-5
    assert (bg_sync - ref_bn.bias.grad).abs().max().item() < 1e-5
    assert (rm_sync - ref_bn.running_mean).abs().max().item() < 1e-5
    assert (rv_sync - ref_bn.running_var).abs().max().item() < 1e-5


# 2. MaskedLayerNorm channels_first (dim=1 FP32) & channels_last zero-leak
def test_masked_layernorm_channels_first_and_last_zero_leak():
    torch.manual_seed(7)
    B, C, F_dim, T_real, T_pad = 2, 16, 4, 6, 10
    mask = make_sample_mask([T_real, T_real], T_pad)

    # channels_first
    ref_cf = LayerNorm(C, eps=1e-6, data_format="channels_first")
    mln_cf = MaskedLayerNorm(C, eps=1e-6, data_format="channels_first")
    with torch.no_grad():
        ref_cf.weight.copy_(torch.randn(C) + 1.0)
        ref_cf.bias.copy_(torch.randn(C) + 0.5)  # non-zero bias to catch zero-leak
    mln_cf.load_state_dict(ref_cf.state_dict())

    x_real = torch.randn(B, C, F_dim, T_real)
    x_pad = torch.randn(B, C, F_dim, T_pad) * 5.0
    x_pad[..., :T_real] = x_real

    y_ref = ref_cf(x_real)
    y_pad, m_out = mln_cf(x_pad, mask)
    assert torch.equal(m_out, mask)
    assert (y_pad[..., :T_real] - y_ref).abs().max().item() < 1e-5
    assert y_pad[..., T_real:].abs().max().item() == 0.0

    # BF16 channels_first still finite and accurate
    y_bf16, _ = mln_cf.to(torch.bfloat16)(x_pad.to(torch.bfloat16), mask)
    assert torch.isfinite(y_bf16).all()
    assert y_bf16[..., T_real:].abs().max().item() == 0.0

    # channels_last
    ref_cl = LayerNorm(C, eps=1e-6, data_format="channels_last")
    mln_cl = MaskedLayerNorm(C, eps=1e-6, data_format="channels_last")
    with torch.no_grad():
        ref_cl.weight.copy_(torch.randn(C) + 1.0)
        ref_cl.bias.copy_(torch.randn(C) + 0.5)
    mln_cl.load_state_dict(ref_cl.state_dict())

    xl_real = torch.randn(B, T_real, C)
    xl_pad = torch.randn(B, T_pad, C) * 5.0
    xl_pad[:, :T_real, :] = xl_real

    yl_ref = ref_cl(xl_real)
    yl_pad, ml_out = mln_cl(xl_pad, mask)
    assert torch.equal(ml_out, mask)
    assert (yl_pad[:, :T_real, :] - yl_ref).abs().max().item() < 1e-5
    assert yl_pad[:, T_real:, :].abs().max().item() == 0.0


# 3. SymmetricalDWMixer mask contract & post-norm re-zeroing
def test_symmetrical_dwmixer_mask_contract_and_zero_leak():
    torch.manual_seed(11)
    B, C, F_dim, T_real, T_pad = 2, 8, 6, 12, 20
    blk = SymmetricalDWMixer(C=C, F=F_dim, hC=12, block_type="att").eval()
    assert getattr(blk, "mask_aware", False) is True
    # Set non-zero biases on all 3 norms to verify post-norm re-zeroing
    with torch.no_grad():
        for norm in (blk.reduce_norm, blk.post_tcm_norm, blk.expand_norm):
            norm.bias.fill_(0.75)

    x_real = torch.randn(B, C, F_dim, T_real)
    x_pad = torch.zeros(B, C, F_dim, T_pad)
    x_pad[..., :T_real] = x_real
    mask = make_sample_mask([T_real, T_real], T_pad)

    out_tuple = blk(x_pad, mask)
    assert isinstance(out_tuple, tuple) and len(out_tuple) == 2
    y_pad, m_out = out_tuple
    assert torch.equal(m_out, mask)
    assert y_pad[..., T_real:].abs().max().item() == 0.0

    # Verify MaskSequential threads SymmetricalDWMixer without error
    seq = MaskSequential(blk)
    y_seq, m_seq = seq(x_pad, mask)
    assert torch.allclose(y_seq, y_pad)
    assert torch.equal(m_seq, mask)


# 4. MelBanks spec_norm=bn uses MaskedBatchNorm1d and NormalizeAudio never leaks padding
def test_melbanks_spec_norm_bn_and_masked_normalize_audio_zero_leak():
    torch.manual_seed(5)
    norm_a = MelNormalizeAudio()
    wav_real = torch.randn(2, 4800) + 0.5
    wav_pad = torch.zeros(2, 9600)
    wav_pad[:, :4800] = wav_real
    smask = make_sample_mask([4800, 4800], 9600)

    n_real = norm_a(wav_real)
    n_pad, _ = norm_a(wav_pad, smask)
    assert (n_pad[:, :, :4800] - n_real).abs().max().item() < 1e-5
    assert n_pad[:, :, 4800:].abs().max().item() == 0.0

    mel = MelBanks(n_mels=40, norm_signal=True, spec_norm="bn").train()
    assert isinstance(mel.spec_norm, MaskedBatchNorm1d)
    feat, fmask = mel(wav_pad, smask)
    assert torch.isfinite(feat).all()
    assert (feat * (1.0 - fmask)).abs().max().item() == 0.0


# 5. features_tf: L=4560 arbitrary length cos>=0.99999, normalize_spectrogram 3D, TFSpectrogram unified mean
def test_features_tf_l4560_normalize_spec_and_tfspectrogram():
    torch.manual_seed(17)
    # 5a. SpectralFeaturesTF normalize_spectrogram=True (3D broadcast fix)
    sf_tf = SpectralFeaturesTF(
        frame_length=400, frame_step=160, fft_length=512,
        mode="melbanks", num_bins=72, normalize_spectrogram=True,
        normalize_signal=True, return_img=False,
    ).eval()
    wav_4560 = torch.randn(2, 4560)
    wav_pad = torch.zeros(2, 16000)
    wav_pad[:, :4560] = wav_4560
    smask = make_sample_mask([4560, 4560], 16000)

    f_ref = sf_tf(wav_4560)
    f_pad, f_mask = sf_tf(wav_pad, smask)
    t_ref = f_ref.size(-1)
    assert int(f_mask[0].sum().item()) == t_ref
    assert (f_pad[..., :t_ref] - f_ref).abs().max().item() < 1e-5
    assert f_pad[..., t_ref:].abs().max().item() == 0.0

    # 5b. TFSpectrogram unifies mean subtraction between mask=None and mask!=None
    tf_spec = TFSpectrogram(do_spec_aug=False, norm_signal=True, pool_freqs=(2, 1)).eval()
    full_mask = make_sample_mask([4560, 4560], 4560)
    s_unmasked = tf_spec(wav_4560)
    s_masked, _ = tf_spec(wav_4560, full_mask)
    assert (s_unmasked - s_masked).abs().max().item() < 5e-4
    assert (s_unmasked.mean() - s_masked.mean()).abs().item() < 1e-5

    # 5c. Full B6 ReDimNet2Wrap on L=4560 padded to 16000 achieves cos >= 0.99999 (no 40ms truncation cliff!)
    if LM_CFG.exists() and PTN115_CKPT.exists():
        model = load_b6_any_checkpoint(PTN115_CKPT, LM_CFG, torch.device("cpu"))
    else:
        model = ReDimNet2Wrap(
            F=72, C=8, block_1d_type="conv+att", block_2d_type="basic_resnet",
            stages_setup=[(1, 1, 2, [(3, 3)], None), (2, 1, 2, [(3, 3)], 8), (2, 1, 2, [(3, 3)], 8)],
            group_divisor=4, out_channels=None, feat_type="tf",
            spec_params={"do_preemph": True, "do_spec_aug": False, "norm_signal": True},
            embed_dim=64, pooling_func="ASTP", global_context_att=True, emb_bn=False,
        ).eval()

    with torch.no_grad():
        e_ref = model(wav_4560)
        e_pad = model(wav_pad, lengths=torch.tensor([4560, 4560], dtype=torch.long))
    cos = F.cosine_similarity(e_ref, e_pad, dim=-1).min().item()
    assert cos >= 0.99999, f"L=4560 padded vs unpadded cos={cos} < 0.99999"


# 6. before_pool_offset ensure_nonempty guard
def test_before_pool_offset_ensure_nonempty():
    torch.manual_seed(3)
    model = ReDimNet2Wrap(
        F=72, C=8, causal="none", block_1d_type="conv+att", block_2d_type="basic_resnet",
        stages_setup=[((1, 1), 1, 2, [(3, 3)], None), ((2, 1), 1, 2, [(3, 3)], 8)],
        group_divisor=4, out_channels=None, feat_type="tf",
        spec_params={"do_preemph": True, "do_spec_aug": False, "norm_signal": True},
        embed_dim=32, pooling_func="ASTP", global_context_att=True, emb_bn=False,
        before_pool_offset=6,
    ).eval()
    # First utterance is very short (only 3 frames after stride-2 -> all 0 after offset=6 without ensure_nonempty)
    wav = torch.randn(2, 8000)
    lengths = torch.tensor([800, 8000], dtype=torch.long)
    out = model(wav, lengths=lengths)
    assert torch.isfinite(out).all()


# 7. ASTP T=1 guard, Inf/NaN pad guard, and unified FP32/BF16 centered variance
def test_astp_t1_inf_pad_and_centered_variance():
    torch.manual_seed(9)
    pool = ASTP(in_dim=32, bottleneck_dim=8, global_context_att=True)

    # T=1 unmasked
    x_t1 = torch.randn(2, 32, 1, requires_grad=True)
    out_t1 = pool(x_t1)
    assert torch.isfinite(out_t1).all()
    out_t1.sum().backward()
    assert torch.isfinite(x_t1.grad).all()

    # count==1 masked
    x_m1 = torch.randn(2, 32, 5, requires_grad=True)
    m_1 = torch.zeros(2, 5)
    m_1[:, 0] = 1.0
    out_m1, _ = pool(x_m1, m_1)
    assert torch.isfinite(out_m1).all()
    out_m1.sum().backward()
    assert torch.isfinite(x_m1.grad).all()

    # Inf and NaN in padded region must NOT poison forward or real-frame backward
    x_clean = torch.randn(2, 32, 8)
    x_poison = x_clean.clone()
    x_poison[0, :, 5:] = float("inf")
    x_poison[1, :, 4:] = float("nan")
    mask = make_sample_mask([5, 4], 8).squeeze(1)

    x_clean_req = x_clean.clone().detach().requires_grad_(True)
    x_poison_req = x_poison.clone().detach().requires_grad_(True)
    out_clean, _ = pool(x_clean_req, mask)
    out_poison, _ = pool(x_poison_req, mask)
    assert torch.isfinite(out_poison).all()
    assert (out_poison - out_clean).abs().max().item() < 1e-6

    out_clean.sum().backward()
    out_poison.sum().backward()
    assert torch.isfinite(x_poison_req.grad).all()
    assert (x_poison_req.grad[0, :, :5] - x_clean_req.grad[0, :, :5]).abs().max().item() < 1e-6
    assert (x_poison_req.grad[1, :, :4] - x_clean_req.grad[1, :, :4]).abs().max().item() < 1e-6

    # Large DC offset in FP32 (catastrophic cancellation check for one-pass E[x^2]-E[x]^2)
    x_dc = 1e4 + 0.5 * torch.randn(2, 32, 16)
    out_dc = pool(x_dc)
    assert torch.isfinite(out_dc).all()
    assert out_dc[:, 32:].min().item() > 0.1


# 8. mix_augs last_perm, lengths support, and executor bf16 GradScaler disable
def test_mix_augs_and_executor_bf16_scaler():
    from wespeaker_lite.models.mix_augs import Cutmix, MixCutUp, OverlapMix, rms_normalize
    from wespeaker_lite.utils.executor import run_epoch

    torch.manual_seed(21)
    B, T = 4, 2000
    wav_real = torch.randn(B, 1000) * torch.tensor([[0.1], [2.0], [0.5], [4.0]])
    wav_pad = torch.zeros(B, T)
    wav_pad[:, :1000] = wav_real
    lengths = torch.tensor([1000, 1000, 1000, 1000], dtype=torch.long)

    r1 = rms_normalize(wav_real)
    r2 = rms_normalize(wav_pad, lengths=lengths)
    assert (r2[:, :1000] - r1).abs().max().item() < 1e-5
    assert r2[:, 1000:].abs().max().item() == 0.0

    # Cutmix with varying real lengths cuts within min(L_i, L_p) and zeros tail
    Y = torch.eye(B)
    var_lens = torch.tensor([600, 1200, 800, 1600], dtype=torch.long)
    x_var = torch.zeros(B, T)
    for i, l in enumerate(var_lens.tolist()):
        x_var[i, :l] = torch.randn(l) + 1.0
    cm = Cutmix(mix_beta=1.0, energy_normalized=True)
    x_cm, y_cm = cm(x_var, Y, lengths=var_lens)
    assert hasattr(cm, "last_perm") and cm.last_perm.shape == (B,)
    assert hasattr(cm, "last_lengths") and cm.last_lengths.shape == (B,)
    for i in range(B):
        l_eff = int(cm.last_lengths[i].item())
        assert l_eff == min(int(var_lens[i].item()), int(var_lens[cm.last_perm[i]].item()))
        if l_eff < T:
            assert x_cm[i, l_eff:].abs().max().item() == 0.0
        assert abs(float(y_cm[i].sum().item()) - 1.0) < 1e-5

    # MixCutUp and OverlapMix set last_perm
    mcu = MixCutUp()
    mcu(x_var, Y)
    assert hasattr(mcu, "last_perm") and mcu.last_perm.shape == (B,)

    om = OverlapMix()
    om(x_var, Y)
    assert hasattr(om, "last_perm") and om.last_perm.shape == (B,)

    # Executor disables GradScaler when amp_dtype == torch.bfloat16
    class _TinyProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.out_features = 4
            self.fc = nn.Linear(8, 4)

        def forward(self, emb, targets, target_mask=None):
            logits = self.fc(emb)
            loss = F.cross_entropy(logits, targets)
            return logits, loss

    class _TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Linear(16, 8)
            self.projection = _TinyProj()

        def forward(self, wav, lengths=None):
            return self.enc(wav)

    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.module = _TinyModel()

        def forward(self, wav, lengths=None):
            return self.module(wav, lengths=lengths)

    m = _Wrap()
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)

    class _DummySched:
        def step(self, _):
            pass

        def get_lr(self):
            return 1e-2

        def get_margin(self):
            return 0.0

    class _DummyLogger:
        def info(self, *_a, **_kw):
            pass

        def warning(self, *_a, **_kw):
            pass

    class _SpyScaler:
        def __init__(self):
            self.scale_called = False

        def is_enabled(self):
            return True

        def scale(self, loss):
            self.scale_called = True
            return loss

        def step(self, opt):
            opt.step()

        def update(self):
            pass

        def get_scale(self):
            return 65536.0

    spy = _SpyScaler()
    dl = [{"key": ["u0", "u1"], "wav": torch.randn(2, 16), "label": torch.tensor([0, 1])}]
    run_epoch(
        dataloader=dl, epoch_iter=1, model=m, criterion=nn.CrossEntropyLoss(),
        optimizer=opt, scheduler=_DummySched(), margin_scheduler=_DummySched(),
        epoch=1, rank=0, logger=_DummyLogger(), scaler=spy, mix_aug=None,
        enable_amp=False, device=torch.device("cpu"), amp_dtype=torch.bfloat16,
    )
    assert spy.scale_called is False, "GradScaler should be replaced with enabled=False for bfloat16!"


# 9. bounded_speed_runtime v1 route enforces lease when require_lease=True
def test_bounded_speed_runtime_v1_route_enforces_lease(monkeypatch):
    oa_dir = str(_ROOT / "tools" / "open_annotation")
    if oa_dir not in sys.path:
        sys.path.insert(0, oa_dir)
    import bounded_speed_runtime as bsr

    contract = {
        "purpose": "silver_annotation",
        "runtime": {
            "execution_policy": "asr_fixed_cohort_fa_single/v1",
            "asr_batch_profile": {"batch_size": 8},
        },
    }
    import contracts as oa_contracts
    monkeypatch.setattr(oa_contracts, "asr_batch_profile", lambda _c: {"batch_size": 8})
    monkeypatch.setenv("REDIMNET2_NATIVE_V1_ROUTE", "1")

    assert bsr.guard_native_formal_route(contract, None, require_lease=False) is True

    with pytest.raises(Exception):
        bsr.guard_native_formal_route(contract, None, lease=None, require_lease=True)

    class _UnheldLease:
        def assert_held(self):
            raise RuntimeError("lease lost")

    with pytest.raises(RuntimeError, match="lease lost"):
        bsr.guard_native_formal_route(contract, None, lease=_UnheldLease(), require_lease=True)

    called = {"ok": False}

    class _HeldLease:
        def assert_held(self):
            called["ok"] = True

    assert bsr.guard_native_formal_route(contract, None, lease=_HeldLease(), require_lease=True) is True
    assert called["ok"] is True


# 10. train_varlen_ddp: RNG collision <0.01%, EMA BN buffer update, rolling save/resume, log rotation, V3 param groups
def test_train_varlen_rng_ema_resume_and_v3_groups(tmp_path):
    # RNG collision test across 100,000 samples spanning ranks, steps, sub_i, j
    seeds = []
    for ep in (1, 2):
        for st in range(100):
            for sub_i in (0, 1):
                for rk in range(8):
                    for j in range(32):
                        seeds.append(mix_sample_seed(ep, st, sub_i, rk, j))
    n_tot = len(seeds)
    n_uniq = len(set(seeds))
    coll_rate = (n_tot - n_uniq) / float(n_tot)
    assert coll_rate < 1e-4, f"Collision rate {coll_rate} >= 0.01%"
    assert n_uniq == n_tot

    # EMA updates BN running_mean/running_var AND parameters without drifting constant buffers
    torch.manual_seed(0)
    backbone = ReDimNet2Wrap(
        F=72, C=8, causal="none", block_1d_type="conv+att", block_2d_type="basic_resnet",
        stages_setup=[((1, 1), 1, 2, [(3, 3)], None), ((2, 1), 1, 2, [(3, 3)], 8)],
        group_divisor=4, out_channels=None, feat_type="tf",
        spec_params={"do_preemph": True, "do_spec_aug": False, "norm_signal": True},
        embed_dim=32, pooling_func="ASTP", global_context_att=True, emb_bn=False,
    ).train()
    ema = copy.deepcopy(backbone).eval()
    rm_before = ema.bn.running_mean.clone()
    rv_before = ema.bn.running_var.clone()
    _ = backbone(torch.randn(2, 8000) + 1.0)  # mutates backbone BN running stats
    update_ema_backbone_(ema, backbone, decay=0.9)
    assert not torch.equal(ema.bn.running_mean, rm_before), "EMA running_mean did not update!"
    assert not torch.equal(ema.bn.running_var, rv_before), "EMA running_var did not update!"
    assert torch.allclose(ema.bn.running_mean, 0.9 * rm_before + 0.1 * backbone.bn.running_mean, atol=1e-6)

    # V3 param groups: --head-lr-mult & --bias-no-wd
    head = ChunkedAsymmetricSubCenterSphereFace2(32, num_classes=8, sub_k=3, lanbuda=0.6)
    comb = CombinedModel(backbone, head)
    groups = build_optimizer_param_groups(comb, weight_decay=4e-5, head_lr_mult=2.5, bias_no_wd=True)
    assert len(groups) == 4
    nodecay_groups = [g for g in groups if g["weight_decay"] == 0.0]
    head_groups = [g for g in groups if abs(g["lr_mult"] - 2.5) < 1e-8]
    assert len(nodecay_groups) == 2 and len(head_groups) == 2

    # Rolling state save & resume round-trip
    opt = torch.optim.SGD(groups, lr=1e-3, momentum=0.9, nesterov=True)
    state_path = tmp_path / "last_state.pt"
    save_rolling_state(state_path, comb, opt, ema, epoch=2, step_in_epoch=500, global_step=3000, mode="e4_stage3")
    with torch.no_grad():
        for p in comb.parameters():
            p.zero_()
    ep_r, st_r, gs_r = load_rolling_state(state_path, comb, opt, ema)
    assert (ep_r, st_r, gs_r) == (2, 500, 3000)

    # Metrics log rotation on fresh run and stale-line trim on resume
    log_file = tmp_path / "train_metrics.jsonl"
    log_file.write_text(
        json.dumps({"global_step": 100}) + "\n"
        + json.dumps({"global_step": 500}) + "\n"
        + json.dumps({"global_step": 750}) + "\n",
        encoding="utf-8",
    )
    prepare_metrics_log(log_file, resume_global_step=500)
    lines = [json.loads(l) for l in log_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [x["global_step"] for x in lines] == [100, 500]
    prepare_metrics_log(log_file, resume_global_step=None)
    assert not log_file.exists()
    assert len(list(tmp_path.glob("train_metrics.*.bak.jsonl"))) == 1


# 11. dataset_varlen: clean non-overlapping teacher anchor, short View 2/3 gate+fade, decode retry, bucket stratification
def test_dataset_varlen_clean_teacher_anchor_retry_and_stratification(tmp_path):
    sr = 16000
    t = np.linspace(0, 5.0, 5 * sr, dtype=np.float32)
    # Distinct frequency per second so we can verify teacher anchor is exact clean slice from raw wav!
    wav_clean = (0.20 * np.sin(2 * np.pi * (200 + 80 * t) * t)).astype(np.float32)
    good_paths = []
    for idx in range(6):
        p = tmp_path / f"spk_{idx}.wav"
        sf.write(str(p), wav_clean, sr)
        good_paths.append(str(p))
    bad_path = str(tmp_path / "missing_corrupt.wav")

    # Rows span all 3 datasets (0, 1, 2) with different bucket eligibility (b0 and b8)
    rows = {
        "speaker_id": [f"s{i}" for i in range(7)],
        "class_id": [0, 1, 2, 3, 4, 5, 6],
        "dataset_id": [0, 0, 1, 1, 2, 2, 0],
        "audio_path": good_paths + [bad_path],
        "rec_key": [f"r{i}" for i in range(7)],
        "tier": [1] * 7,
        "sub_tier": [10] * 7,
        "dur_ms": [5000] * 7,
        "rms_db": [-18.0] * 7,
        "snr_db": [20.0] * 7,
        "mect_cos": [0.8] * 7,
        "clip_sim": [0.8] * 7,
        "iso_lang": ["en"] * 7,
        "vad_starts_ms": [[0]] * 7,
        "vad_ends_ms": [[5000]] * 7,
        "word_starts_ms": [[]] * 7,
        "word_ends_ms": [[]] * 7,
        "word_flags": [[]] * 7,
        # Rows 0,2,4 have b0+b8; rows 1,3,5 have b0 only; row 6 is corrupt
        "bucket_mask": [(1 << 0) | (1 << 8), (1 << 0), (1 << 0) | (1 << 8), (1 << 0), (1 << 0) | (1 << 8), (1 << 0), (1 << 0)],
    }
    schema = pa.schema([
        ("speaker_id", pa.string()),
        ("class_id", pa.int32()),
        ("dataset_id", pa.uint8()),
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
    arrow_path = tmp_path / "varlen_index.arrow"
    tbl = pa.table(rows, schema=schema)
    with pa.OSFile(str(arrow_path), "wb") as sink:
        with pa_ipc.new_file(sink, schema) as writer:
            writer.write_table(tbl)

    index = VarLenArrowIndex(arrow_path)

    # Per-bucket corpus stratification keeps ~25/55/20 in both b0 and b8
    bpools = index.build_stratified_bucket_pools(epoch_seed=42, samples_per_bucket=2000)
    for b_id in (0, 8):
        ds_ids = index.dataset_id[bpools[b_id]]
        ratios = [float((ds_ids == d).mean()) for d in (0, 1, 2)]
        assert abs(ratios[0] - 0.25) < 0.05 and abs(ratios[1] - 0.55) < 0.05 and abs(ratios[2] - 0.20) < 0.05, ratios

    # Spy augmentor tags student with +50.0 and records strong_decouple flag
    aug_calls = []

    def spy_aug(seg, dur_s, sub_tier, rng, strong_decouple=False):
        aug_calls.append({"len": len(seg), "dur_s": dur_s, "strong_decouple": strong_decouple})
        return seg + 50.0

    ds = VarLenAudioDataset(index=index, mode="varlen_distill", augmentor=spy_aug, loo_store=None, a1_prob=1.0)

    # Fetch short crop (0.5-1.0s) from valid row 0 -> Anchor 1 triggers
    item = ds.fetch_item(0, 0.50, 0.75, 0.75, seed=99)
    assert item["anchor1_len"] >= int(1.5 * sr)
    assert len(aug_calls) == 1, "Augmentor must run ONLY on student view, never on teacher anchor!"
    assert aug_calls[0]["strong_decouple"] is True
    # Teacher anchor1_wav MUST be clean (unaugmented, amplitude <= 0.25, NOT shifted by +50.0!)
    a1 = item["anchor1_wav"][: item["anchor1_len"]]
    assert float(np.max(np.abs(a1))) < 0.25, f"Teacher anchor was augmented! max={np.max(np.abs(a1))}"
    # Student view WAS augmented (+50.0)
    stu = item["wav"][: item["length"]]
    assert float(np.mean(stu)) > 40.0

    # Verify View 2/3 short crop applies Hann edge fade (without augmentor)
    ds_clean = VarLenAudioDataset(index=index, mode="varlen", augmentor=None, loo_store=None)
    item_s = ds_clean.fetch_item(0, 0.50, 0.75, 0.75, seed=7)
    stu_s = item_s["wav"][: item_s["length"]]
    assert abs(float(stu_s[0])) < 1e-4 or abs(float(stu_s[-1])) < 1e-4

    # Decode retry: requesting corrupt row 6 retries a valid row instead of returning zeros!
    item_retry = ds_clean.fetch_item(6, 0.25, 0.50, 0.50, seed=123)
    assert item_retry["sample_weight"] == 1.0
    assert float(np.max(np.abs(item_retry["wav"]))) > 0.05


# 12. build_varlen_index: uint32 ms (>65.5s), CN k=2..10, post-filter word_islands & --min-utts-per-spk
def test_build_varlen_index_uint32_cn_k10_and_min_utts(tmp_path):
    # 12a. CN word islands k=2..10
    words_10 = [
        {"w": ch, "s": 0.20 + i * 0.16, "e": 0.20 + (i + 1) * 0.16, "ds_ms": 10.0, "de_ms": 10.0, "pr": 0.95}
        for i, ch in enumerate("今天天气真的非常不错")
    ]
    islands = extract_gap_aware_word_islands(
        json.dumps(words_10, ensure_ascii=False),
        iso_lang="zh", median_disag_ms=15.0, dur_s=3.0,
        safe_spans=[(0.0, 3.0)], nvv_spans=[], max_islands=16,
    )
    max_dur_ms = max(e - s for s, e, _ in islands)
    # 4 chars = 640ms; with k up to 10, max island duration MUST exceed 4-char limit (>900ms)
    assert max_dur_ms > 900, f"Expected CN k>4 island (>900ms), got max={max_dur_ms}ms from {islands}"

    # 12b. uint32 schema handles >65.5s clip (120s = 120000 ms) without overflow
    shard_path = tmp_path / "shard_000_v7_final.parquet"
    long_words = [{"w": "hello", "s": 90.0, "e": 90.6, "ds_ms": 10.0, "de_ms": 10.0, "pr": 0.95}]
    n_rows = 8  # 4 clean clips for spk_keep, 1 spoken + 3 singing for spk_drop_dead
    spks = ["spk_keep"] * 4 + ["spk_dead"] * 4
    chans = ["spoken"] * 5 + ["singing"] * 3
    durs = [120.0] + [4.0] * 7
    vspans = [json.dumps([[80.0, 118.0]])] + [json.dumps([[0.0, 4.0]])] * 7
    wjsons = [json.dumps(long_words)] + [json.dumps([{"w": "world", "s": 0.5, "e": 1.0, "ds_ms": 10.0, "de_ms": 10.0, "pr": 0.95}])] * 7
    tbl = pa.table({
        "dataset": ["voxceleb2"] * n_rows,
        "speaker_id": spks,
        "audio_path": [f"/tmp/voxceleb2/{s}/vid00000001/{i:05d}.wav" for i, s in enumerate(spks)],
        "audio_ok": [True] * n_rows,
        "dur_s": durs,
        "rms_db": [-20.0] * n_rows,
        "snr_est_db": [20.0] * n_rows,
        "voice_spans_json": vspans,
        "active_voice_ratio": [0.9] * n_rows,
        "overlap_spans_json": ["[]"] * n_rows,
        "overlap_ratio": [0.0] * n_rows,
        "n3_num_speakers": [1] * n_rows,
        "channel": chans,
        "is_choir_suspect": [False] * n_rows,
        "clip_speaker_sim": [0.85] * n_rows,
        "clip_speaker_mismatch": [False] * n_rows,
        "sv_mect_cos": [0.85] * n_rows,
        "w2vb_speaker_sim": [0.85] * n_rows,
        "sv_tiger_rescued": [False] * n_rows,
        "non_target_spans_json": ["[]"] * n_rows,
        "iso_lang": ["en"] * n_rows,
        "words_json": wjsons,
        "median_disag_ms": [15.0] * n_rows,
        "nvv_events_json": ["[]"] * n_rows,
    })
    pq.write_table(tbl, shard_path)

    res = _process_one_shard(str(shard_path))
    out_t = res["table"]
    assert out_t.schema.field("dur_ms").type == pa.uint32()
    assert out_t.schema.field("vad_ends_ms").type == pa.list_(pa.uint32())
    assert out_t.schema.field("word_ends_ms").type == pa.list_(pa.uint32())
    assert int(out_t["dur_ms"][0].as_py()) == 120000
    assert int(out_t["vad_ends_ms"][0].as_py()[0]) == 118000
    assert int(out_t["word_starts_ms"][0].as_py()[0]) >= 89900

    # End-to-end CLI check for --min-utts-per-spk and post-filter total_word_islands
    ptn_spk2id = tmp_path / "ptn_spk2id.json"
    ptn_spk2id.write_text(json.dumps({"spk_keep": 0, "spk_dead": 1}), encoding="utf-8")
    ptn_ckpt = tmp_path / "ptn.pt"
    torch.save({"model": {"projection.weight": torch.randn(6, 16)}}, ptn_ckpt)
    out_dir = tmp_path / "idx_out"
    cmd = [
        sys.executable, str(_ROOT / "tools" / "varlen_data" / "build_varlen_index.py"),
        "--shards-dir", str(tmp_path),
        "--vox1-protocols", str(tmp_path / "no_vox1"),
        "--ptn-ckpt", str(ptn_ckpt),
        "--ptn-spk2id", str(ptn_spk2id),
        "--out-dir", str(out_dir),
        "--workers", "1",
        "--min-utts-per-spk", "4",
    ]
    subprocess.run(cmd, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    summary = json.loads((out_dir / "build_summary.json").read_text(encoding="utf-8"))
    final_tbl = pq.read_table(out_dir / "varlen_index.parquet")
    assert set(final_tbl["speaker_id"].to_pylist()) == {"spk_keep"}, "spk_dead (<4 spoken clips) must be pruned!"
    actual_islands = sum(len(x) for x in final_tbl["word_starts_ms"].to_pylist())
    assert summary["total_word_islands"] == actual_islands
    assert summary["pre_filter_total_word_islands"] >= actual_islands


# 13. run_e0_four_tier_eval: onnx fail-closed, real soup_50_e1_e4 ONNX parity, sustained crop, metrics, provenance & ledger
def test_eval_onnx_fail_closed_metrics_sustained_crop_and_ledger(monkeypatch, tmp_path):
    # 13a. sustained_energy_crop resists single-frame click at 0.05s while energy_onset_crop triggers on click
    sr = 16000
    wav = np.zeros(3 * sr, dtype=np.float32)
    wav[800:1000] = 0.8  # 12.5ms single-frame impulse click at 0.05s
    t_sp = np.linspace(0, 1.0, sr, dtype=np.float32)
    wav[sr : 2 * sr] = 0.25 * np.sin(2 * np.pi * 300 * t_sp)  # sustained speech at 1.0s..2.0s

    c_onset = energy_onset_crop(wav, 0.5, sr=sr)
    c_sus = sustained_energy_crop(wav, 0.5, sr=sr)
    # Onset crop catches the click + mostly silence; sustained crop skips click and captures real speech
    assert float((np.abs(c_sus) > 0.01).mean()) > 0.80
    assert float((np.abs(c_onset) > 0.01).mean()) < 0.10

    # 13b. compute_verification_metrics
    rng = np.random.RandomState(42)
    pos = rng.normal(loc=0.70, scale=0.12, size=500)
    neg = rng.normal(loc=0.10, scale=0.12, size=1500)
    labels = np.concatenate([np.ones(500, dtype=np.int32), np.zeros(1500, dtype=np.int32)])
    scores = np.concatenate([pos, neg])
    m = compute_verification_metrics(labels, scores, ref_thresh=0.45)
    for k in ("eer", "eer_thresh", "minDCF05", "minDCF01", "far_at_tar95", "frr_at_far1", "abs_delta_tau"):
        assert k in m and np.isfinite(m[k]), f"Missing/non-finite metric {k}: {m}"
    assert 0.0 <= m["eer"] < 5.0
    assert abs(m["abs_delta_tau"] - abs(m["eer_thresh"] - 0.45)) < 1e-5

    # 13c. provenance & ledger append
    dummy_ckpt = tmp_path / "dummy.pt"
    dummy_ckpt.write_bytes(b"checkpoint-bytes")
    prov = collect_provenance(dummy_ckpt)
    assert prov["ckpt_sha256"] == hashlib.sha256(b"checkpoint-bytes").hexdigest()
    assert len(prov["git_sha"]) >= 7
    assert "T" in prov["timestamp"]
    ledger = tmp_path / "varlen_eval_ledger.jsonl"
    append_eval_ledger(ledger, {"name": "test_run", "provenance": prov, "tier1_full": {"Vox1-O": 0.3}})
    append_eval_ledger(ledger, {"name": "test_run2", "provenance": prov, "tier1_full": {"Vox1-O": 0.29}})
    recs = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(recs) == 2 and recs[0]["name"] == "test_run" and recs[1]["provenance"]["ckpt_sha256"] == prov["ckpt_sha256"]

    # 13d. verify_onnx_parity fail-closed when onnx unavailable
    tiny_model = ReDimNet2Wrap(
        F=72, C=8, causal="none", block_1d_type="conv+att", block_2d_type="basic_resnet",
        stages_setup=[((1, 1), 1, 2, [(3, 3)], None)],
        group_divisor=4, out_channels=None, feat_type="tf",
        spec_params={"do_preemph": True, "do_spec_aug": False, "norm_signal": True},
        embed_dim=32, pooling_func="ASTP", global_context_att=True, emb_bn=False,
    ).eval()
    real_import = builtins.__import__

    def _block_onnx(name, *args, **kwargs):
        if name == "onnx" or name.startswith("onnxruntime"):
            raise ImportError("simulated missing onnx")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_onnx)
    with pytest.raises(RuntimeError, match="ONNX parity check failed closed"):
        verify_onnx_parity(tiny_model, allow_skip=False)
    skipped = verify_onnx_parity(tiny_model, allow_skip=True)
    assert skipped["skipped"] == 1.0


def test_real_onnx_parity_and_strict_load_on_soup_and_ptn115():
    assert LM_CFG.exists(), f"Missing config {LM_CFG}"
    assert PTN115_CKPT.exists(), f"Missing checkpoint {PTN115_CKPT}"
    assert SOUP_CKPT.exists(), f"Missing checkpoint {SOUP_CKPT}"

    # Verify 100% strict checkpoint key compatibility with PTN-115 and soup_50_e1_e4.pt
    _ = load_b6_any_checkpoint(PTN115_CKPT, LM_CFG, torch.device("cpu"))
    soup_model = load_b6_any_checkpoint(SOUP_CKPT, LM_CFG, torch.device("cpu"))

    parity = verify_onnx_parity(soup_model, allow_skip=False)
    assert parity["onnx_export_ok"] == 1.0
    assert parity["ort_available"] == 1.0
    for sec in (0.25, 0.35, 0.5, 1.0, 3.0, 8.0, 16.0):
        cos = parity[f"{sec}s_cos"]
        assert cos >= 0.9999, f"ONNX parity degraded at {sec}s: cos={cos}"
