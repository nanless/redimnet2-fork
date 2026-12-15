#!/usr/bin/env python3
"""Zero-shock PTN-115 -> Sub-Center (K=3) warm-start + Chunked Asymmetric SphereFace2
+ Dual-Anchor & In-Batch Relational Cosine Distillation helpers.

All modules are 100% inference-free (dropped after training; zero ONNX/TRT change).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_subcenter_weights_from_ptn115(
    ptn_proj_weight: torch.Tensor,
    num_ptn_speakers: int,
    class_to_ptn115_idx: Sequence[int],
) -> torch.Tensor:
    """Convert PTN-115 blocked [3 * N_ptn, D] speed-perturb weights into
    interleaved [C * 3, D] Sub-Center (K=3) weights aligned to class_to_ptn115_idx.

    PTN-115 layout: [0..N) = 1.0x, [N..2N) = 0.9x, [2N..3N) = 1.1x.
    Sub-Center layout: class c owns rows [3c, 3c+1, 3c+2].
    """
    assert ptn_proj_weight.ndim == 2
    assert ptn_proj_weight.size(0) == 3 * num_ptn_speakers, (
        f"Expected {3 * num_ptn_speakers} rows, got {ptn_proj_weight.size(0)}"
    )
    dim = ptn_proj_weight.size(1)
    blocked = ptn_proj_weight.view(3, num_ptn_speakers, dim)  # (3, N, D)
    idx = torch.as_tensor(class_to_ptn115_idx, dtype=torch.long, device=ptn_proj_weight.device)
    selected = blocked[:, idx, :]  # (3, C, D)
    interleaved = selected.transpose(0, 1).contiguous().view(len(class_to_ptn115_idx) * 3, dim)
    return interleaved


class ChunkedAsymmetricSubCenterSphereFace2(nn.Module):
    """Memory-efficient Sub-Center (K=3) SphereFace2-C with:
      - Duration- & tier-adaptive positive margin m_p(d, tier)
      - Globally shared negative margin m_n and bias b (aligns bare-cosine threshold across all durations)
      - Chunked negative-class evaluation (peak logit VRAM < 0.25 GiB at C=119k, K=3)
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        sub_k: int = 3,
        scale: float = 32.0,
        margin_base: float = 0.20,
        t: float = 3.0,
        lanbuda: float = 0.7,
        init_bias: float = -0.3029,
        chunk_size: int = 32768,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.sub_k = sub_k
        self.scale = float(scale)
        self.margin_base = float(margin_base)
        self.t = float(t)
        self.lanbuda = float(lanbuda)
        self.chunk_size = int(chunk_size)

        self.weight = nn.Parameter(torch.empty(num_classes * sub_k, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.bias = nn.Parameter(torch.full((1, 1), float(init_bias)))

    @staticmethod
    def fun_g(z: torch.Tensor, t: float) -> torch.Tensor:
        return 2.0 * torch.pow((z + 1.0) * 0.5, t) - 1.0

    def compute_positive_margin(
        self,
        durations_sec: Optional[torch.Tensor],
        tier_scales: Optional[torch.Tensor],
        device: torch.device,
        batch_size: int,
    ) -> torch.Tensor:
        if durations_sec is None:
            mp = torch.full((batch_size,), self.margin_base, device=device, dtype=torch.float32)
        else:
            d = durations_sec.to(device=device, dtype=torch.float32).clamp(min=0.25)
            f = (torch.log(d / 0.25) / math.log(3.0 / 0.25)).clamp(0.0, 1.0)
            mp = self.margin_base * (0.55 + 0.45 * f)
        if tier_scales is not None:
            mp = mp * tier_scales.to(device=device, dtype=torch.float32)
        return mp

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        durations_sec: Optional[torch.Tensor] = None,
        tier_scales: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (target_cos, scalar_loss) in FP32."""
        x = F.normalize(embeddings.float(), dim=1)  # (B, D)
        w = F.normalize(self.weight.float(), dim=1)  # (C*K, D)
        b_size = x.size(0)
        k = self.sub_k
        s = self.scale
        b_param = self.bias.float().view(1)
        m_n = self.margin_base
        m_p = self.compute_positive_margin(durations_sec, tier_scales, x.device, b_size)

        # Positive logits (exact O(B*K*D))
        base_idx = labels.long() * k  # (B,)
        offsets = torch.arange(k, device=x.device, dtype=torch.long).unsqueeze(0)
        pos_w = w[base_idx.unsqueeze(1) + offsets]  # (B, K, D)
        pos_cos_all = torch.einsum("bd,bkd->bk", x, pos_w)  # (B, K)
        pos_cos, _ = pos_cos_all.max(dim=1)  # (B,)
        g_pos = self.fun_g(pos_cos.clamp(-1.0, 1.0), self.t)
        pos_logit = s * (g_pos - m_p) + b_param
        loss_pos = self.lanbuda * F.softplus(-pos_logit)  # (B,)

        # Chunked negative loss over all C classes (excluding target class)
        loss_neg_acc = torch.zeros(b_size, device=x.device, dtype=torch.float32)
        c_step = max(1, self.chunk_size)
        for c0 in range(0, self.num_classes, c_step):
            c1 = min(self.num_classes, c0 + c_step)
            w_chunk = w[c0 * k : c1 * k]  # ((c1-c0)*K, D)
            cos_chunk = F.linear(x, w_chunk).view(b_size, c1 - c0, k).max(dim=2).values  # (B, chunk)
            g_chunk = self.fun_g(cos_chunk.clamp(-1.0, 1.0), self.t)
            neg_logits = s * (g_chunk + m_n) + b_param
            neg_soft = F.softplus(neg_logits)
            # Zero out target class position if it falls in [c0, c1)
            in_chunk = (labels >= c0) & (labels < c1)
            if in_chunk.any():
                rows = torch.nonzero(in_chunk, as_tuple=False).squeeze(1)
                cols = labels[rows] - c0
                neg_soft = neg_soft.clone()
                neg_soft[rows, cols] = 0.0
            loss_neg_acc = loss_neg_acc + neg_soft.sum(dim=1)

        loss_neg = (1.0 - self.lanbuda) * loss_neg_acc
        per_sample = loss_pos + loss_neg
        if sample_weights is not None:
            sw = sample_weights.to(device=x.device, dtype=torch.float32)
            loss = (per_sample * sw).sum() / sw.sum().clamp_min(1e-6)
        else:
            loss = per_sample.mean()
        return pos_cos.detach(), loss


def dual_anchor_and_relational_distill_loss(
    student_emb: torch.Tensor,
    anchor_emb: torch.Tensor,
    durations_sec: torch.Tensor,
    has_anchor: torch.Tensor,
    kd_scale: float = 4.0,
    rel_weight: float = 0.25,
    rel_temp: float = 0.10,
) -> torch.Tensor:
    """QMF-safe pure cosine distillation + lightweight in-batch [B, B] relational KL.

    Normalized by full batch size B (NOT w.sum()), strictly preserving both the
    lambda(d) duration taper (0.50 at d <= 1.5s -> 0.0 at d >= 3.0s) and kd_scale.
    Radial gradient wrt student_emb is identically 0, preserving ||e||_2 for QMF.
    """
    b_total = float(max(student_emb.size(0), 1))
    valid = has_anchor.bool()
    if not valid.any():
        return student_emb.new_zeros(())
    e_s = F.normalize(student_emb[valid].float(), dim=-1)
    e_a = F.normalize(anchor_emb[valid].detach().float(), dim=-1)
    d = durations_sec[valid].float()
    taper = ((3.0 - d) / 1.5).clamp(0.0, 1.0)  # 1.0 at <=1.5s, 0.0 at >=3.0s
    w = taper * 0.50
    active = w > 0.0
    if not active.any():
        return student_emb.new_zeros(())

    e_s = e_s[active]
    e_a = e_a[active]
    w = w[active]
    taper_act = taper[active]

    cos_loss = ((1.0 - (e_s * e_a).sum(dim=-1)) * w).sum() / b_total

    if rel_weight > 0.0 and e_s.size(0) >= 4:
        sim_s = (e_s @ e_s.T) / rel_temp
        sim_a = (e_a @ e_a.T) / rel_temp
        eye = torch.eye(e_s.size(0), device=e_s.device, dtype=torch.bool)
        sim_s = sim_s.masked_fill(eye, -1e9)
        sim_a = sim_a.masked_fill(eye, -1e9)
        p_a = F.softmax(sim_a, dim=-1)
        log_p_s = F.log_softmax(sim_s, dim=-1)
        rel_kl = F.kl_div(log_p_s, p_a, reduction="batchmean")
        # Scale rel_kl by the average duration taper across the batch
        rel_scale = float(taper_act.sum().item()) / b_total
        return kd_scale * (cos_loss + rel_weight * rel_scale * rel_kl)
    return kd_scale * cos_loss
