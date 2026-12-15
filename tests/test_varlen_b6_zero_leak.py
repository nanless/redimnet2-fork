import io
import os
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import yaml
import torch
import pytest

from redimnet2.redimnet2 import ReDimNet2Wrap
from redimnet2.layers.masking import (
    MaskedBatchNorm1d,
    MaskedBatchNorm2d,
    enable_batch_renorm_,
    set_bn_momentum_scale_,
)
from redimnet2.layers.poolings import ASTP


B6_PTN_CFG = "/root/dsh-workspaces-mac/02_实验与标注_ReDimNet2/redimnet2/b6-mix-official-20261019/ptn-resume-model47-capture-20261026-v1/ptn/config.yaml"
B6_PTN_CKPT = "/root/dsh-workspaces-mac/02_实验与标注_ReDimNet2/redimnet2/b6-mix-official-20261019/ptn-resume-model47-capture-20261026-v1/ptn/models/model_115.pt"


def _build_b6_model():
    if os.path.exists(B6_PTN_CFG):
        with open(B6_PTN_CFG, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        model_args = dict(cfg["model_args"])
    else:
        model_args = dict(
            F=72, C=28, block_1d_type="conv+att", block_2d_type="basic_resnet",
            stages_setup=[
                (1, 3, 2, [(3, 3)], None),
                (2, 4, 2, [(3, 3)], 16),
                (1, 5, 2, [(3, 3)], 16),
                (1, 5, 2, [(3, 3)], 16),
                (2, 4, 4, [(3, 3)], 16),
                (1, 3, 4, [(3, 3)], 16),
            ],
            group_divisor=4, out_channels=None, feat_type="tf",
            spec_params={"do_preemph": True, "do_spec_aug": False, "norm_signal": True},
            embed_dim=192, pooling_func="ASTP", global_context_att=True, emb_bn=False,
        )
    model = ReDimNet2Wrap(**model_args)
    if os.path.exists(B6_PTN_CKPT):
        ckpt = torch.load(B6_PTN_CKPT, map_location="cpu", weights_only=False)
        sd = {k.replace("backbone.", "", 1): v for k, v in ckpt["model"].items() if k.startswith("backbone.")}
        res = model.load_state_dict(sd, strict=True)
        assert len(res.missing_keys) == 0 and len(res.unexpected_keys) == 0
    return model


def test_all_78_bns_are_masked_and_checkpoint_compatible():
    model = _build_b6_model()
    plain_bns = [
        n for n, m in model.named_modules()
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))
        and not isinstance(m, (MaskedBatchNorm1d, MaskedBatchNorm2d))
    ]
    masked_1d = [n for n, m in model.named_modules() if isinstance(m, MaskedBatchNorm1d)]
    masked_2d = [n for n, m in model.named_modules() if isinstance(m, MaskedBatchNorm2d)]
    assert plain_bns == [], f"Found unmasked BNs: {plain_bns}"
    assert len(masked_1d) + len(masked_2d) == 78


@pytest.mark.parametrize("real_len,pad_len", [(4000, 16000), (5600, 16000), (16000, 32000)])
def test_train_mode_padded_matches_unpadded_zero_leak(real_len, pad_len):
    torch.manual_seed(42)
    m_ref = _build_b6_model().train()
    m_pad = _build_b6_model().train()
    m_pad.load_state_dict(m_ref.state_dict())

    wav = torch.randn(2, real_len)
    wav_pad = torch.zeros(2, pad_len)
    wav_pad[:, :real_len] = wav
    lengths = torch.tensor([real_len, real_len], dtype=torch.long)

    with torch.no_grad():
        e_ref = m_ref(wav)
        e_pad = m_pad(wav_pad, lengths=lengths)

    cos = torch.nn.functional.cosine_similarity(e_ref, e_pad, dim=-1)
    rel_l2 = (e_ref - e_pad).norm(dim=-1) / e_ref.norm(dim=-1).clamp_min(1e-8)
    assert cos.min().item() >= 0.99999, f"cos too low for {real_len}->{pad_len}: {cos}"
    assert rel_l2.max().item() <= 5e-4, f"rel_l2 too high: {rel_l2}"

    # Verify BN running stats stayed matched after train() forward
    for (n1, b1), (n2, b2) in zip(m_ref.named_buffers(), m_pad.named_buffers()):
        if "running_mean" in n1 or "running_var" in n1:
            diff = (b1 - b2).abs().max().item()
            assert diff < 1e-4, f"BN buffer {n1} diverged under padding: max_diff={diff}"


def test_astp_bf16_large_offset_no_cancellation():
    torch.manual_seed(0)
    pool = ASTP(in_dim=64, bottleneck_dim=16, global_context_att=True)
    # Large DC offset where one-pass bf16 E[x^2] - E[x]^2 catastrophically cancels
    x_fp32 = 10.0 + 0.25 * torch.randn(2, 64, 24)
    x_bf16 = x_fp32.to(torch.bfloat16).requires_grad_(True)
    mask = torch.ones(2, 24)
    mask[1, 16:] = 0.0

    pool_bf16 = ASTP(in_dim=64, bottleneck_dim=16, global_context_att=True)
    pool_bf16.load_state_dict(pool.state_dict())
    pool_bf16 = pool_bf16.to(torch.bfloat16)

    out, _ = pool_bf16(x_bf16, mask)
    std_part = out[:, 64:].float()
    assert torch.isfinite(out).all()
    assert (std_part > 0.01).all(), f"std collapsed under bf16: min={std_part.min().item()}"
    out.float().sum().backward()
    assert torch.isfinite(x_bf16.grad).all()


def test_batch_renorm_and_momentum_scale_hooks():
    model = _build_b6_model().train()
    n_renorm = enable_batch_renorm_(model, name_substrings=("stage4", "stage5", "bn"), rmax=1.5, dmax=0.5)
    n_mom = set_bn_momentum_scale_(model, 0.5)
    assert n_renorm > 0 and n_mom == 78
    wav = torch.randn(2, 8000)
    out = model(wav, lengths=torch.tensor([6000, 8000]))
    assert torch.isfinite(out).all()


def test_onnx_export_dynamic_lengths_including_025s():
    onnx = pytest.importorskip("onnx")
    model = _build_b6_model().eval()
    dummy = torch.randn(1, 16000)
    buf = io.BytesIO()
    torch.onnx.export(
        model, (dummy,), buf,
        input_names=["waveform"], output_names=["embedding"],
        dynamic_axes={"waveform": {0: "B", 1: "T"}, "embedding": {0: "B"}},
        opset_version=17,
    )
    proto = onnx.load_from_string(buf.getvalue())
    onnx.checker.check_model(proto)
    assert len(proto.graph.node) > 1000
