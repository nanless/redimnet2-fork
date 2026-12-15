import random
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from redimnet2.redimnet2 import ReDimNet2Wrap
from tools.varlen_data.subcenter_warmstart import ChunkedAsymmetricSubCenterSphereFace2
from tools.varlen_train.augs_classroom import (
    ClassroomAugmentor,
    apply_hann_edge_fade,
    pass_short_waveform_gate,
)
from tools.varlen_train.train_varlen_ddp import CombinedModel


def test_classroom_augmentor_and_waveform_gate():
    rng = random.Random(123)
    t = np.linspace(0, 1.0, 16000, dtype=np.float32)
    voiced = (0.15 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    silence = (1e-5 * np.random.RandomState(0).randn(16000)).astype(np.float32)
    assert pass_short_waveform_gate(voiced, clip_rms_db=-20.0) is True
    assert pass_short_waveform_gate(silence, clip_rms_db=-20.0) is False

    faded = apply_hann_edge_fade(voiced, tight_left=True, tight_right=True)
    assert abs(float(faded[0])) < 1e-6 and abs(float(faded[-1])) < 1e-6

    # Augmentation without disk I/O (channel-only test)
    aug = ClassroomAugmentor(musan_root=None, sim_rir_root=None, classroom_rir_list=None, enable_classroom_channel=True)
    out = aug(voiced, dur_s=1.0, sub_tier=10, rng=rng)
    assert out.shape == voiced.shape and np.isfinite(out).all()


def test_combined_model_varlen_forward_backward_cpu():
    torch.manual_seed(0)
    backbone = ReDimNet2Wrap(
        F=72, C=8, causal="none", block_1d_type="conv+att", block_2d_type="basic_resnet",
        stages_setup=[((1, 1), 1, 2, [(3, 3)], None), ((2, 1), 1, 2, [(3, 3)], 8)],
        group_divisor=4, out_channels=None, feat_type="tf",
        spec_params={"do_preemph": True, "do_spec_aug": False, "norm_signal": True},
        embed_dim=32, pooling_func="ASTP", global_context_att=True, emb_bn=False,
    )
    head = ChunkedAsymmetricSubCenterSphereFace2(32, num_classes=16, sub_k=3, margin_base=0.25, chunk_size=8)
    model = CombinedModel(backbone, head).train()

    wav = torch.randn(4, 16000)
    lengths = torch.tensor([4000, 8000, 12000, 16000], dtype=torch.long)
    labels = torch.tensor([0, 3, 7, 15], dtype=torch.long)
    durs = lengths.float() / 16000.0
    tiers = torch.tensor([1.0, 0.85, 1.0, 0.85])
    sw = torch.ones(4)

    emb, pos_cos, loss = model(wav, labels, lengths=lengths, durations_sec=durs, tier_scales=tiers, sample_weights=sw)
    assert emb.shape == (4, 32)
    assert pos_cos.shape == (4,)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)
