import sys
from pathlib import Path
import torch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools.varlen_data.subcenter_warmstart import (
    ChunkedAsymmetricSubCenterSphereFace2,
    build_subcenter_weights_from_ptn115,
    dual_anchor_and_relational_distill_loss,
)


def test_ptn115_blocked_to_interleaved_exact():
    N, D = 5, 8
    w_ptn = torch.arange(3 * N * D, dtype=torch.float32).view(3 * N, D)
    # Reverse subset order to verify non-trivial index permutation
    mapping = [4, 1, 0]
    w_sub = build_subcenter_weights_from_ptn115(w_ptn, num_ptn_speakers=N, class_to_ptn115_idx=mapping)
    assert w_sub.shape == (3 * 3, D)
    for c_new, ptn_idx in enumerate(mapping):
        assert torch.equal(w_sub[3 * c_new + 0], w_ptn[0 * N + ptn_idx])
        assert torch.equal(w_sub[3 * c_new + 1], w_ptn[1 * N + ptn_idx])
        assert torch.equal(w_sub[3 * c_new + 2], w_ptn[2 * N + ptn_idx])


def test_chunked_asymmetric_sf2_matches_unchunked_and_margin_curve():
    torch.manual_seed(7)
    B, C, K, D = 8, 50, 3, 16
    emb1 = torch.randn(B, D, requires_grad=True)
    emb2 = emb1.detach().clone().requires_grad_(True)
    labels = torch.tensor([0, 7, 15, 16, 24, 31, 48, 49])
    durs = torch.tensor([0.25, 0.50, 1.00, 1.50, 2.00, 3.00, 5.00, 8.00])
    tiers = torch.tensor([1.0, 0.85, 1.0, 1.0, 0.85, 1.0, 1.0, 1.0])

    head_full = ChunkedAsymmetricSubCenterSphereFace2(D, C, sub_k=K, margin_base=0.30, chunk_size=1024)
    head_chunk = ChunkedAsymmetricSubCenterSphereFace2(D, C, sub_k=K, margin_base=0.30, chunk_size=13)
    head_chunk.load_state_dict(head_full.state_dict())

    mp = head_full.compute_positive_margin(durs, None, emb1.device, B)
    assert abs(mp[0].item() - 0.165) < 1e-4
    assert abs(mp[2].item() - 0.2403) < 5e-4
    assert abs(mp[5].item() - 0.300) < 1e-4
    assert abs(mp[7].item() - 0.300) < 1e-4

    cos_f, loss_f = head_full(emb1, labels, durations_sec=durs, tier_scales=tiers)
    cos_c, loss_c = head_chunk(emb2, labels, durations_sec=durs, tier_scales=tiers)
    assert torch.allclose(cos_f, cos_c, atol=1e-6)
    assert torch.allclose(loss_f, loss_c, atol=1e-6)

    loss_f.backward()
    loss_c.backward()
    assert torch.allclose(emb1.grad, emb2.grad, atol=1e-5)
    assert torch.allclose(head_full.weight.grad, head_chunk.weight.grad, atol=1e-5)
    assert torch.allclose(head_full.bias.grad, head_chunk.bias.grad, atol=1e-5)


def test_distill_preserves_qmf_norm_zero_radial_grad():
    torch.manual_seed(1)
    emb = (18.0 * torch.nn.functional.normalize(torch.randn(6, 32), dim=-1)).requires_grad_(True)
    anc = torch.randn(6, 32)
    durs = torch.tensor([0.3, 0.8, 1.2, 1.5, 2.0, 4.0])
    has_a = torch.tensor([True, True, True, True, True, True])

    loss = dual_anchor_and_relational_distill_loss(emb, anc, durs, has_a, rel_weight=0.25)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    # Radial component <grad_e, e> must be ~0 (QMF-safe!)
    radial = (emb.grad * emb.detach()).sum(dim=-1).abs().max().item()
    assert radial < 1e-4, f"Non-zero radial gradient hurts QMF norm: {radial}"
    # d=4.0s clip receives zero distillation gradient
    assert emb.grad[5].abs().max().item() == 0.0
