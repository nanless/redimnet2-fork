#!/usr/bin/env python3
"""Unit & integration tests for Route 3 (V4 B6-vNext/Large, Losses V4, Training Physics, Exact BN Soup, ONNX)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from redimnet2.layers.blocks import AdaptiveLocalContext1d, TimeContextBlock1d
from redimnet2.layers.features_tf import TFMelBanks, get_filterbanks
from redimnet2.layers.layernorm import LayerNorm, set_native_layernorm_
from redimnet2.layers.masking import MaskedBatchNorm1d, MaskedBatchNorm2d, enable_sync_bn_
from redimnet2.redimnet2 import ReDimNet2Wrap, ZeroInitFreqEncoder
from redimnet2.v4_configs import (
    b6_large_config,
    b6_legacy_config,
    b6_vnext_config,
    load_warmstart_b6_vnext,
)
from scripts.export_onnx_v4 import export_waveform_onnx
from tools.varlen_train.losses_v4 import (
    ChunkedSubCenterLossV4,
    DomainAdversarialHead,
    compute_analytical_equilibrium_bias,
    compute_ramped_margin,
    domain_mean_orthogonalization_loss,
    grl_schedule,
    purge_speed_perturb_subcenters,
)
from tools.varlen_train.make_model_soup import merge_state_dicts_exact_bn
from tools.varlen_train.train_varlen_ddp import (
    CombinedModel,
    clip_split_grad_norms,
    effective_ema_decay,
    update_ema_backbone_,
)


def _tiny_vnext_cfg(**overrides):
    cfg = {
        "F": 24,
        "C": 16,
        "agg_gnorm": True,
        "block_1d_type": "conv+att",
        "block_2d_type": "basic_resnet",
        "causal": "none",
        "compress_tconvs": True,
        "dual_agg": False,
        "emb_bn": False,
        "embed_dim": 32,
        "feat_type": "tf",
        "fm_weigthing_type": "NC",
        "global_context_att": True,
        "group_divisor": 1,
        "hop_length": 160,
        "out_channels": 32,
        "pooling_func": "ASTP",
        "return_2d_output": True,
        "spec_in_channels": 1,
        "spec_params": {
            "do_preemph": True,
            "do_spec_aug": False,
            "norm_signal": True,
            "gated_cmn": True,
            "cmn_half_frames": 40.0,
            "fix_mel_grid": True,
        },
        "stages_setup": [
            [(1, 1), 1, 1, [(3, 3)], 16],
            [(2, 2), 1, 1, [(3, 3)], 16],
            [(2, 2), 1, 1, [(3, 3)], 16],
        ],
        "use_freq_pos_enc": "zero_init",
        "adaptive_tcm": True,
    }
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# 1. B-P0-2: Architecture, Gated CMN, Mel Grid Fix, ZeroInit FPE, Adaptive TCM
# ---------------------------------------------------------------------------

def test_mel_grid_fix_removes_nyquist_drift():
    fb_leg = get_filterbanks(low_freq=20, high_freq=7600, nfilt=72, nfft=256, samplerate=16000, fix_mel_grid=False)
    fb_fix = get_filterbanks(low_freq=20, high_freq=7600, nfilt=72, nfft=256, samplerate=16000, fix_mel_grid=True)
    assert fb_leg.shape == fb_fix.shape == (256, 72)
    # Fixed grid differs from drifted grid on high-frequency filters (bin 255 is 7968.75Hz vs 8000Hz)
    assert not np.allclose(fb_leg, fb_fix, atol=1e-4)
    # Both remain non-negative and zero at DC bin 0
    assert float(fb_fix[0].abs().sum() if hasattr(fb_fix[0], "abs") else np.abs(fb_fix[0]).sum()) == 0.0
    assert float(fb_fix.min()) >= 0.0


def test_gated_cmn_short_vs_long_and_mask_parity():
    torch.manual_seed(0)
    spec_leg = TFMelBanks(n_mels=72, norm_signal=True, gated_cmn=False).eval()
    spec_gat = TFMelBanks(n_mels=72, norm_signal=True, gated_cmn=True, cmn_half_frames=40.0).eval()
    # Initialize global mean to zeros; short 0.25s clip retains ~62.5% of static mean (gate=24/64=0.375)
    wav_short = torch.randn(1, 4000)
    wav_long = torch.randn(1, 48000)

    y_leg_s = spec_leg(wav_short)
    y_gat_s = spec_gat(wav_short)
    # Legacy CMN forces temporal mean to exactly 0
    assert y_leg_s.mean(dim=-1).abs().max().item() < 1e-5
    # Gated CMN preserves non-zero static formant envelope on 0.25s
    assert y_gat_s.mean(dim=-1).abs().max().item() > 0.5

    # On 3.0s clip (299 frames), gate = 299 / 339 = 0.882 -> temporal mean is strongly attenuated
    raw_l = spec_gat.raw_log_mel(wav_long)
    y_gat_l = spec_gat(wav_long)
    ratio_s = y_gat_s.mean(dim=-1).abs().mean().item() / spec_gat.raw_log_mel(wav_short).mean(dim=-1).abs().mean().item()
    ratio_l = y_gat_l.mean(dim=-1).abs().mean().item() / raw_l.mean(dim=-1).abs().mean().item()
    assert 0.55 < ratio_s < 0.70, f"Expected 1-gate ~0.625 at 0.25s, got {ratio_s:.4f}"
    assert 0.08 < ratio_l < 0.16, f"Expected 1-gate ~0.118 at 3.0s, got {ratio_l:.4f}"

    # Masked unpadded path matches unmasked path identically
    mask_full = torch.ones(1, 4000)
    y_gat_m, fmask = spec_gat(wav_short, mask=mask_full)
    assert (y_gat_m - y_gat_s).abs().max().item() < 1e-5

    # Learnable cmn_global_mean receives gradient
    spec_gat.train()
    out = spec_gat(wav_short)
    out.pow(2).mean().backward()
    assert spec_gat.cmn_global_mean.grad is not None
    assert spec_gat.cmn_global_mean.grad.abs().sum().item() > 0.0


def test_zero_init_fpe_and_adaptive_tcm_step0_identity_and_grad():
    torch.manual_seed(1)
    fpe = ZeroInitFreqEncoder(c=16, bins=24)
    x2d = torch.randn(2, 16, 24, 10, requires_grad=True)
    y2d = fpe(x2d)
    assert (y2d - x2d).abs().max().item() == 0.0
    y2d.sum().backward()
    assert fpe.gate.grad is not None and fpe.gate.grad.abs().sum().item() > 0.0

    # Stride-adaptive kernels: stt=1 -> 9, stt=2 -> 5, stt=4 -> 3
    assert AdaptiveLocalContext1d(32, time_stride=1).kernel_size == 9
    assert AdaptiveLocalContext1d(32, time_stride=2).kernel_size == 5
    assert AdaptiveLocalContext1d(32, time_stride=4).kernel_size == 3

    tcm_leg = TimeContextBlock1d(C=32, hC=16, block_type="conv+att", time_stride=4, adaptive_tcm=False).eval()
    tcm_adp = TimeContextBlock1d(C=32, hC=16, block_type="conv+att", time_stride=4, adaptive_tcm=True).eval()
    tcm_adp.load_state_dict(tcm_leg.state_dict(), strict=False)
    x1d = torch.randn(2, 32, 8)
    with torch.no_grad():
        assert (tcm_leg(x1d) - tcm_adp(x1d)).abs().max().item() == 0.0
    tcm_adp.train()
    out = tcm_adp(x1d)
    out.pow(2).mean().backward()
    assert tcm_adp.local_tcm.res_scale.grad.abs().sum().item() > 0.0


def test_b6_vnext_warmstart_identity_and_256d_expansion():
    torch.manual_seed(2)
    leg_cfg = _tiny_vnext_cfg(
        use_freq_pos_enc=False,
        adaptive_tcm=False,
        spec_params={"do_preemph": True, "do_spec_aug": False, "norm_signal": True},
    )
    vnext192_cfg = _tiny_vnext_cfg(
        use_freq_pos_enc="zero_init",
        adaptive_tcm=True,
        spec_params={
            "do_preemph": True,
            "do_spec_aug": False,
            "norm_signal": True,
            "gated_cmn": False,
            "fix_mel_grid": False,
        },
    )
    vnext256_cfg = copy.deepcopy(vnext192_cfg)
    vnext256_cfg["embed_dim"] = 48

    m_leg = ReDimNet2Wrap(**leg_cfg).eval()
    m_v192 = ReDimNet2Wrap(**vnext192_cfg).eval()
    m_v256 = ReDimNet2Wrap(**vnext256_cfg).eval()

    info192 = load_warmstart_b6_vnext(m_v192, {"state_dict": m_leg.state_dict()}, strict_check=True)
    info256 = load_warmstart_b6_vnext(
        m_v256,
        {"state_dict": m_leg.state_dict()},
        expand_embed_mode="orthogonal",
        expand_init_scale=1e-3,
        strict_check=True,
    )
    assert info256["expanded_linear"] is True
    assert len(info192["new_v4_tensors"]) > 0

    wav = torch.randn(2, 16000)
    with torch.no_grad():
        e_leg = m_leg(wav)
        e_v192 = m_v192(wav)
        e_v256 = m_v256(wav)
    assert (e_leg - e_v192).abs().max().item() == 0.0
    c_leg = F.cosine_similarity(e_leg[0:1], e_leg[1:2]).item()
    c_256 = F.cosine_similarity(e_v256[0:1], e_v256[1:2]).item()
    assert abs(c_leg - c_256) < 1e-4


def test_b6_large_config_capacity_and_forward():
    cfg = b6_large_config()
    m = ReDimNet2Wrap(**cfg).eval()
    n_params = sum(p.numel() for p in m.parameters())
    assert 25_000_000 <= n_params <= 31_000_000, f"Unexpected B6-Large params: {n_params}"
    x = torch.randn(1, 4000)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (1, 256)
    assert torch.isfinite(y).all()


def test_native_layernorm_parity():
    torch.manual_seed(3)
    ln = LayerNorm(32, data_format="channels_first", native_layernorm=False)
    x3 = torch.randn(2, 32, 17)
    x4 = torch.randn(2, 32, 8, 17)
    y3_manual = ln(x3)
    y4_manual = ln(x4)
    assert set_native_layernorm_(ln, True) == 1
    y3_native = ln(x3)
    y4_native = ln(x4)
    assert (y3_manual - y3_native).abs().max().item() < 1e-5
    assert (y4_manual - y4_native).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 2. B-P0-1: Purge Ghost SubCenters + Clean K=1 AAM & K=2 LSE Soft-SubCenter
# ---------------------------------------------------------------------------

def test_purge_speed_perturb_subcenters_layouts_and_dim_expand():
    torch.manual_seed(4)
    n_cls, d = 10, 16
    # Interleaved [N*3, D]: k=0 is clean 1.0x, k=1,2 are ghost 0.9x/1.1x
    w_inter = torch.randn(n_cls, 3, d)
    w_k1 = purge_speed_perturb_subcenters(
        w_inter.reshape(n_cls * 3, d), num_classes=n_cls, src_layout="interleaved", target_sub_k=1
    )
    assert w_k1.shape == (n_cls, d)
    assert torch.allclose(w_k1, w_inter[:, 0, :], atol=1e-6)

    # Blocked [3*N, D] -> K=2 with dim expansion 16 -> 24
    w_blk = w_inter.transpose(0, 1).contiguous().reshape(3 * n_cls, d)
    w_k2 = purge_speed_perturb_subcenters(
        w_blk, num_classes=n_cls, src_layout="ptn115_blocked", target_sub_k=2, new_perturb_std=0.15, target_dim=24
    )
    assert w_k2.shape == (n_cls * 2, 24)
    w_k2_view = w_k2.view(n_cls, 2, 24)
    # Primary center k=0 preserved identically in 0:16, zero-padded in 16:24
    assert torch.allclose(w_k2_view[:, 0, :d], w_inter[:, 0, :], atol=1e-5)
    assert w_k2_view[:, 0, d:].abs().max().item() == 0.0
    # k=1 cleanly separated from k=0 (not collapsed to 1.0)
    cos_01 = F.cosine_similarity(w_k2_view[:, 0, :], w_k2_view[:, 1, :], dim=-1)
    assert (cos_01 < 0.995).all() and (cos_01 > 0.90).all()


def test_chunked_aam_k1_matches_dense_and_lse_k2_prevents_starvation():
    torch.manual_seed(5)
    b, c, d = 8, 25, 16
    emb = torch.randn(b, d, requires_grad=True)
    labels = torch.tensor([0, 3, 5, 7, 11, 14, 19, 22])

    # 1) Chunked AAM K=1 exact parity against dense ArcFace CE
    head_aam = ChunkedSubCenterLossV4(
        in_features=d, num_classes=c, sub_k=1, loss_type="aam", scale=30.0, margin_base=0.25, chunk_size=7
    )
    pos_cos, loss_chunked = head_aam(emb, labels)
    # Dense reference
    x_n = F.normalize(emb.float(), dim=1)
    w_n = F.normalize(head_aam.weight.float(), dim=1)
    cos_all = x_n @ w_n.T
    target_cos = cos_all[torch.arange(b), labels].clamp(-1 + 1e-6, 1 - 1e-6)
    phi = target_cos * math.cos(0.25) - torch.sqrt((1 - target_cos**2).clamp_min(1e-7)) * math.sin(0.25)
    logits = 30.0 * cos_all
    logits[torch.arange(b), labels] = 30.0 * phi
    loss_dense = F.cross_entropy(logits, labels)
    assert abs(loss_chunked.item() - loss_dense.item()) < 1e-4

    # 2) LSE Soft-SubCenter K=2 updates BOTH subcenters (0% starvation) + diversity loss pushes apart
    head_lse = ChunkedSubCenterLossV4(
        in_features=d,
        num_classes=c,
        sub_k=2,
        loss_type="sphereface2",
        subcenter_pool="lse",
        subcenter_tau=0.10,
        subcenter_div_weight=0.10,
        subcenter_div_margin=0.70,
        chunk_size=10,
    )
    # Force near-collapsed subcenters on class 0 to verify diversity gradient activates
    with torch.no_grad():
        head_lse.weight[1].copy_(head_lse.weight[0] * 0.99 + 0.01 * torch.randn_like(head_lse.weight[0]))
    _, loss_lse, aux = head_lse(emb, labels, return_aux=True)
    assert aux["div_loss"].item() > 0.0
    loss_lse.backward()
    # Both k=0 and k=1 of class 0 receive non-zero gradient!
    assert head_lse.weight.grad[0].abs().sum().item() > 0.0
    assert head_lse.weight.grad[1].abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 3. B-P0-3: Domain/Language GRL & Domain-Mean Orthogonalization
# ---------------------------------------------------------------------------

def test_grl_reverses_embedding_gradient_and_domain_ortho_shrinks_cluster():
    torch.manual_seed(6)
    d, num_dom = 16, 4
    dom_head = DomainAdversarialHead(embed_dim=d, num_domains=num_dom, hidden_dim=32)
    e1 = torch.randn(12, d, requires_grad=True)
    e2 = e1.detach().clone().requires_grad_(True)
    dom_ids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    loss_pos_alpha = dom_head(e1, dom_ids, grl_alpha=1.0)
    loss_pos_alpha.backward()
    g_grl = e1.grad.clone()

    dom_head.zero_grad()
    loss_neg_alpha = dom_head(e2, dom_ids, grl_alpha=-1.0)
    loss_neg_alpha.backward()
    g_no_grl = e2.grad.clone()
    # Exact gradient reversal
    assert F.cosine_similarity(g_grl.flatten(), g_no_grl.flatten(), dim=0).item() < -0.9999
    assert 0.0 == grl_schedule(0.0) and grl_schedule(1.0) > 0.99

    # Domain-mean orthogonalization shrinks biased domain cluster norm
    biased = torch.randn(20, d)
    dom2 = torch.cat([torch.zeros(10, dtype=torch.long), torch.ones(10, dtype=torch.long)])
    biased[:10, 0] += 3.0
    biased[10:, 0] -= 3.0
    biased = biased.requires_grad_(True)
    l_before = domain_mean_orthogonalization_loss(biased, dom2, num_domains=2, sync_ddp=False)
    assert l_before.item() > 0.3
    opt = torch.optim.SGD([biased], lr=5.0)
    for _ in range(80):
        opt.zero_grad()
        loss = domain_mean_orthogonalization_loss(biased, dom2, num_domains=2, sync_ddp=False)
        loss.backward()
        opt.step()
    l_after = domain_mean_orthogonalization_loss(biased, dom2, num_domains=2, sync_ddp=False)
    assert l_after.item() < l_before.item() * 0.2


# ---------------------------------------------------------------------------
# 4. B-P0-4, B-P1-1, B-P1-2: Equilibrium Bias, Margin Ramp, Split Clip, EMA, Soup
# ---------------------------------------------------------------------------

def test_analytical_bias_margin_ramp_v4_bucket_and_split_clip():
    b_small = compute_analytical_equilibrium_bias(32.0, 0.25, num_active_classes=119_274, sub_k=3)
    b_large = compute_analytical_equilibrium_bias(32.0, 0.35, num_active_classes=153_111, sub_k=3)
    b_k1 = compute_analytical_equilibrium_bias(32.0, 0.35, num_active_classes=153_111, sub_k=1)
    assert -6.0 < b_large < b_k1 < b_small < -0.5

    # Smooth margin ramp
    assert compute_ramped_margin(0, 1000, 0.35, margin_start=0.25, ramp_frac=0.20) == pytest.approx(0.25)
    assert compute_ramped_margin(100, 1000, 0.35, margin_start=0.25, ramp_frac=0.20) == pytest.approx(0.30)
    assert compute_ramped_margin(200, 1000, 0.35, margin_start=0.25, ramp_frac=0.20) == pytest.approx(0.35)
    assert compute_ramped_margin(900, 1000, 0.35, margin_start=0.25, ramp_frac=0.20) == pytest.approx(0.35)

    # Duration-aware v4_bucket margin
    head = ChunkedSubCenterLossV4(16, 20, sub_k=1, margin_base=0.40, duration_margin_mode="v4_bucket")
    durs = torch.tensor([0.25, 0.49, 0.50, 0.99, 1.00, 5.00])
    mp = head.compute_positive_margin(durs, None, torch.device("cpu"), len(durs))
    expected = torch.tensor([0.26, 0.26, 0.32, 0.32, 0.40, 0.40])
    assert torch.allclose(mp, expected, atol=1e-5)

    # Split gradient clipping
    bb = ReDimNet2Wrap(**_tiny_vnext_cfg())
    hd = ChunkedSubCenterLossV4(32, 20, sub_k=1)
    cm = CombinedModel(bb, hd)
    for p in cm.backbone.parameters():
        p.grad = torch.ones_like(p) * 0.5
    for p in cm.projection.parameters():
        p.grad = torch.ones_like(p) * 5.0
    gn_tot, gn_bb, gn_hd, c_bb, c_hd = clip_split_grad_norms(cm, grad_clip=5.0, clip_backbone=3.0, clip_head=10.0)
    assert gn_bb > 3.0 and c_bb == 1.0
    assert gn_hd > 10.0 and c_hd == 1.0
    post_bb = math.sqrt(sum(p.grad.pow(2).sum().item() for p in cm.backbone.parameters() if p.requires_grad))
    post_hd = math.sqrt(sum(p.grad.pow(2).sum().item() for p in cm.projection.parameters() if p.requires_grad))
    assert post_bb <= 3.01 and post_hd <= 10.01

    # SyncBN enable modes
    n1d = enable_sync_bn_(bb, mode="1d", enabled=True)
    nall = enable_sync_bn_(bb, mode="all", enabled=True)
    assert nall > n1d >= 1


def test_fixed_ema_warmup_and_direct_bn_buffer_copy():
    assert effective_ema_decay(0.998, step=1, use_warmup=True) == pytest.approx(2.0 / 11.0)
    assert effective_ema_decay(0.998, step=10000, use_warmup=True) == pytest.approx(0.998)

    m = ReDimNet2Wrap(**_tiny_vnext_cfg())
    ema = copy.deepcopy(m)
    with torch.no_grad():
        m.bn.running_mean.fill_(1.25)
        m.bn.running_var.fill_(3.50)
        m.linear.weight.add_(1.0)

    eff_d = update_ema_backbone_(ema, m, decay=0.998, step=1, use_warmup=True, copy_bn_buffers=True)
    assert eff_d == pytest.approx(2.0 / 11.0)
    # BN running stats copied directly (zero double-EMA lag!)
    assert torch.allclose(ema.bn.running_mean, m.bn.running_mean)
    assert torch.allclose(ema.bn.running_var, m.bn.running_var)
    # Weights smoothly EMA-blended (not identical to live or init)
    assert not torch.allclose(ema.linear.weight, m.linear.weight)


def test_exact_mixture_variance_bn_soup_law():
    sd1 = {
        "bn.weight": torch.ones(4),
        "bn.running_mean": torch.tensor([0.0, 2.0, -1.0, 1.0]),
        "bn.running_var": torch.tensor([1.0, 1.0, 2.0, 0.5]),
    }
    sd2 = {
        "bn.weight": torch.ones(4) * 3.0,
        "bn.running_mean": torch.tensor([4.0, 2.0, 3.0, -3.0]),
        "bn.running_var": torch.tensor([1.0, 3.0, 2.0, 0.5]),
    }
    merged_exact, diag = merge_state_dicts_exact_bn([(0.5, sd1), (0.5, sd2)], exact_bn_var=True)
    merged_leg, _ = merge_state_dicts_exact_bn([(0.5, sd1), (0.5, sd2)], exact_bn_var=False)

    # Channel 0: mu1=0, mu2=4 -> mu_bar=2, var_within=1, var_between=4 -> var_mix=5!
    # Channel 1: mu1=mu2=2 -> var_between=0 -> var_mix=2 == var_within
    expected_exact = torch.tensor([5.0, 2.0, 6.0, 4.5])
    expected_leg = torch.tensor([1.0, 2.0, 2.0, 0.5])
    assert torch.allclose(merged_exact["bn.running_var"], expected_exact, atol=1e-6)
    assert torch.allclose(merged_leg["bn.running_var"], expected_leg, atol=1e-6)
    # Channel 3 has 4.0 / 4.5 = 88.89% omitted variance
    assert diag["max_omitted_var_frac"] == pytest.approx(4.0 / 4.5, abs=1e-4)


def test_v4_tiny_b6vnext_onnx_opset17_native_layernorm(tmp_path: Path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    m = ReDimNet2Wrap(**_tiny_vnext_cfg()).eval()
    rep = export_waveform_onnx(
        m,
        out_path=tmp_path / "tiny_vnext.onnx",
        opset=17,
        native_layernorm=True,
        verify_durations=(0.25, 0.5, 1.0, 3.0),
        min_cos_threshold=0.99999,
    )
    assert rep["onnx_layernorm_nodes"] > 0
    assert rep["min_cos"] >= 0.99999
