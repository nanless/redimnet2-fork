#!/usr/bin/env python3
"""Zero-shock PTN-115 / E1_r2 -> Sub-Center (K=3) warm-start (V2 & V3 expanded heads)
+ Chunked Asymmetric SphereFace2 + Dual-Anchor & In-Batch Relational Cosine Distillation.

All modules are 100% inference-free (dropped after training; zero ONNX/TRT change).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_orthogonal_subcenters(
    base_unit: torch.Tensor,
    sub_k: int,
    perturb_std: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Expand unit-norm centroids [N, D] into [N, sub_k, D] unit-norm subcenters.

    k=0 is the exact unit-norm centroid; k=1..sub_k-1 are perturbed along mutually
    orthogonal directions perpendicular to k=0 with magnitude ``perturb_std`` and
    re-normalized, guaranteeing finite unit norm and strict non-degenerate separation.
    """
    n, d = base_unit.shape
    c0 = F.normalize(base_unit.float(), dim=-1)
    out = [c0]
    basis = [c0]
    p = float(perturb_std)
    for _ in range(1, sub_k):
        if p <= 0.0:
            out.append(c0.clone())
            continue
        eps = torch.randn((n, d), generator=generator, device=c0.device, dtype=torch.float32)
        for b in basis:
            eps = eps - (eps * b).sum(dim=-1, keepdim=True) * b
        eps_norm = eps.norm(dim=-1, keepdim=True)
        # Fallback if a degenerate draw collapsed onto span(basis)
        bad = eps_norm.squeeze(-1) < 1e-6
        if bad.any():
            alt = torch.randn((int(bad.sum().item()), d), generator=generator, device=c0.device, dtype=torch.float32)
            for b in basis:
                b_sub = b[bad]
                alt = alt - (alt * b_sub).sum(dim=-1, keepdim=True) * b_sub
            eps[bad] = alt
        eps = F.normalize(eps, dim=-1)
        basis.append(eps)
        wk = F.normalize(c0 + p * eps, dim=-1)
        out.append(wk)
    return torch.stack(out, dim=1)  # (N, sub_k, D)


def _perturb_existing_subcenters(
    subcenters: torch.Tensor,
    perturb_std: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Unit-normalize [N, K, D] subcenters and apply orthogonal perturbation on k>=1."""
    w = F.normalize(subcenters.float(), dim=-1)
    n, k, d = w.shape
    p = float(perturb_std)
    if p <= 0.0 or k <= 1:
        return w
    out = [w[:, 0, :]]
    basis = [w[:, 0, :]]
    for j in range(1, k):
        wj = w[:, j, :]
        eps = torch.randn((n, d), generator=generator, device=w.device, dtype=torch.float32)
        for b in basis:
            eps = eps - (eps * b).sum(dim=-1, keepdim=True) * b
        eps = F.normalize(eps, dim=-1)
        basis.append(eps)
        out.append(F.normalize(wj + p * eps, dim=-1))
    return torch.stack(out, dim=1)


def load_newclass_centroids(
    src: Union[Path, str, torch.Tensor, Dict[str, Any]],
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Load new-class centroids [N_new, D] from a .pt file, dict payload, or raw Tensor."""
    if isinstance(src, torch.Tensor):
        return src.float(), {}
    if isinstance(src, (str, Path)):
        obj = torch.load(str(src), map_location="cpu", weights_only=False)
    else:
        obj = src
    if isinstance(obj, torch.Tensor):
        return obj.float(), {}
    if isinstance(obj, dict) and "centroids" in obj:
        meta = {k: v for k, v in obj.items() if k != "centroids"}
        return obj["centroids"].float(), meta
    raise ValueError(f"Unsupported newclass_centroids object type: {type(obj)}")


def build_expanded_subcenter_weights(
    base_proj_weight: torch.Tensor,
    num_ptn_speakers: int,
    class_to_ptn115_idx: Sequence[int],
    newclass_centroids: Optional[Union[Path, str, torch.Tensor, Dict[str, Any]]] = None,
    sub_k: int = 3,
    perturb_std: float = 0.02,
    seed: int = 20261215,
    normalize: bool = True,
    base_layout: str = "auto",
    base_override_weight: Optional[torch.Tensor] = None,
    base_override_ptn_indices: Optional[Sequence[int]] = None,
    newclass_speaker_names: Optional[Sequence[str]] = None,
    center_new_by_corpus: bool = True,
    center_gamma: float = 0.50,
    target_norm: Optional[float] = None,
    new_perturb_std: Optional[float] = None,
) -> torch.Tensor:
    """Zero-shock build of expanded [N_total * sub_k, D] Sub-Center weights for V3.

    Existing slots (class_to_ptn115_idx[c] >= 0) are initialized from PTN-115 / E1_r2;
    new slots (class_to_ptn115_idx[c] < 0, e.g. cls_id >= 119274) are initialized from
    real extracted L2-normalized centroids + k=0 +/- new_perturb_std orthogonal perturbation.

    When ``target_norm`` is provided (e.g. 0.355 matching PTN-115 native norm), PTN base
    slots preserve their native norms (instead of normalizing to 1.0) and new-class
    subcenter weights are scaled to ``target_norm``, preserving the native angular head LR.
    """
    assert base_proj_weight.ndim == 2, f"Expected 2D base_proj_weight, got {tuple(base_proj_weight.shape)}"
    dim = int(base_proj_weight.size(1))
    device = base_proj_weight.device
    num_total = len(class_to_ptn115_idx)

    idx_t = torch.as_tensor(class_to_ptn115_idx, dtype=torch.long, device=device)
    base_mask = idx_t >= 0
    new_mask = ~base_mask
    n_base_slots = int(base_mask.sum().item())
    n_new_slots = int(new_mask.sum().item())

    # Infer base weight layout
    layout = base_layout
    if layout == "auto":
        if base_proj_weight.size(0) == 3 * num_ptn_speakers:
            layout = "ptn115_blocked"
        elif base_proj_weight.size(0) == num_ptn_speakers:
            layout = "single_center"
        elif base_proj_weight.size(0) == sub_k * num_ptn_speakers:
            layout = "subcenter_interleaved"
        else:
            raise ValueError(
                f"Cannot infer base_layout for weight shape {tuple(base_proj_weight.shape)} "
                f"with num_ptn_speakers={num_ptn_speakers}, sub_k={sub_k}"
            )

    gen = torch.Generator(device=device).manual_seed(int(seed))
    full_w = torch.empty((num_total, sub_k, dim), dtype=torch.float32, device=device)

    preserve_base_norm = (target_norm is not None)
    if n_base_slots > 0:
        base_ptn_idx = idx_t[base_mask]
        if layout == "ptn115_blocked":
            assert base_proj_weight.size(0) == 3 * num_ptn_speakers
            blocked = base_proj_weight.float().view(3, num_ptn_speakers, dim)
            if sub_k == 3:
                sel = blocked[:, base_ptn_idx, :].transpose(0, 1).contiguous()  # (N_base, 3, D)
                if preserve_base_norm:
                    if perturb_std > 0.0:
                        orig_norms = sel.norm(dim=-1, keepdim=True)
                        sel = _perturb_existing_subcenters(sel, perturb_std=perturb_std, generator=gen) * orig_norms
                elif normalize or perturb_std > 0.0:
                    sel = _perturb_existing_subcenters(sel, perturb_std=perturb_std, generator=gen)
            elif sub_k == 1:
                sel = blocked[0, base_ptn_idx, :].unsqueeze(1)
                if normalize and not preserve_base_norm:
                    sel = F.normalize(sel, dim=-1)
            else:
                orig_norms = blocked[0, base_ptn_idx, :].norm(dim=-1, keepdim=True).unsqueeze(1)
                sel = _make_orthogonal_subcenters(blocked[0, base_ptn_idx, :], sub_k, perturb_std, gen)
                if preserve_base_norm:
                    sel = sel * orig_norms
        elif layout == "single_center":
            assert base_proj_weight.size(0) == num_ptn_speakers
            sel_c0 = base_proj_weight.float()[base_ptn_idx]
            orig_norms = sel_c0.norm(dim=-1, keepdim=True).unsqueeze(1)
            sel = _make_orthogonal_subcenters(sel_c0, sub_k, perturb_std, gen)
            if preserve_base_norm:
                sel = sel * orig_norms
        elif layout == "subcenter_interleaved":
            assert base_proj_weight.size(0) == sub_k * num_ptn_speakers
            inter = base_proj_weight.float().view(num_ptn_speakers, sub_k, dim)
            sel = inter[base_ptn_idx]
            if preserve_base_norm:
                if perturb_std > 0.0:
                    orig_norms = sel.norm(dim=-1, keepdim=True)
                    sel = _perturb_existing_subcenters(sel, perturb_std=perturb_std, generator=gen) * orig_norms
            elif normalize or perturb_std > 0.0:
                sel = _perturb_existing_subcenters(sel, perturb_std=perturb_std, generator=gen)
        else:
            raise ValueError(f"Unknown base_layout: {layout!r}")

        full_w[base_mask] = sel

        # Optional override from a trained v2 head (e.g., E1_r2 [117577, 192] mapped into 0..119273)
        if base_override_weight is not None:
            ov = base_override_weight.float().to(device)
            if base_override_ptn_indices is None:
                assert ov.size(0) == n_base_slots or ov.size(0) == n_base_slots * sub_k
                ov_slots = torch.nonzero(base_mask, as_tuple=False).squeeze(1)
            else:
                ptn_to_out = {int(p): int(pos) for pos, p in enumerate(class_to_ptn115_idx) if int(p) >= 0}
                ov_slots_list = [ptn_to_out[int(p)] for p in base_override_ptn_indices if int(p) in ptn_to_out]
                ov_keep = [i for i, p in enumerate(base_override_ptn_indices) if int(p) in ptn_to_out]
                ov_slots = torch.tensor(ov_slots_list, dtype=torch.long, device=device)
                if ov.size(0) == len(base_override_ptn_indices):
                    ov = ov[torch.tensor(ov_keep, dtype=torch.long, device=device)]
                elif ov.size(0) == len(base_override_ptn_indices) * sub_k:
                    ov = ov.view(len(base_override_ptn_indices), sub_k, dim)[
                        torch.tensor(ov_keep, dtype=torch.long, device=device)
                    ]
            if ov.ndim == 2 and ov.size(0) == len(ov_slots):
                ov_norms = ov.norm(dim=-1, keepdim=True).unsqueeze(1)
                ov_sub = _make_orthogonal_subcenters(ov, sub_k, perturb_std, gen)
                if preserve_base_norm:
                    ov_sub = ov_sub * ov_norms
            elif ov.ndim == 3 and ov.size(0) == len(ov_slots) and ov.size(1) == sub_k:
                if preserve_base_norm and perturb_std <= 0.0:
                    ov_sub = ov
                elif preserve_base_norm:
                    ov_sub = _perturb_existing_subcenters(ov, perturb_std, gen) * ov.norm(dim=-1, keepdim=True)
                else:
                    ov_sub = _perturb_existing_subcenters(ov, perturb_std, gen)
            elif ov.ndim == 2 and ov.size(0) == len(ov_slots) * sub_k:
                ov3 = ov.view(len(ov_slots), sub_k, dim)
                if preserve_base_norm and perturb_std <= 0.0:
                    ov_sub = ov3
                elif preserve_base_norm:
                    ov_sub = _perturb_existing_subcenters(ov3, perturb_std, gen) * ov3.norm(dim=-1, keepdim=True)
                else:
                    ov_sub = _perturb_existing_subcenters(ov3, perturb_std, gen)
            else:
                raise ValueError(f"Incompatible base_override_weight shape {tuple(ov.shape)} for {len(ov_slots)} slots")
            full_w[ov_slots] = ov_sub

    if n_new_slots > 0:
        if newclass_centroids is None:
            raise ValueError(
                f"Found {n_new_slots} new classes (class_to_ptn115_idx < 0), "
                f"but newclass_centroids was not provided!"
            )
        c_new, _ = load_newclass_centroids(newclass_centroids)
        c_new = c_new.to(device=device, dtype=torch.float32)
        assert c_new.ndim == 2 and c_new.shape == (n_new_slots, dim), (
            f"Expected newclass_centroids shape {(n_new_slots, dim)}, got {tuple(c_new.shape)}"
        )
        assert torch.isfinite(c_new).all(), "newclass_centroids contains non-finite values"
        norms = c_new.norm(dim=-1)
        assert bool((norms > 1e-6).all()), f"newclass_centroids has zero-norm rows (min={norms.min().item()})"
        c_new = F.normalize(c_new, dim=-1)
        gamma = float(center_gamma)
        if (
            center_new_by_corpus
            and gamma > 0.0
            and newclass_speaker_names is not None
            and len(newclass_speaker_names) == n_new_slots
        ):
            from collections import defaultdict
            corp_groups = defaultdict(list)
            for local_i, spk in enumerate(newclass_speaker_names):
                corp = spk.split(":")[0] if ":" in spk else spk.split("_")[0]
                corp_groups[corp].append(local_i)
            c_centered = c_new.clone()
            for corp, idxs in corp_groups.items():
                if len(idxs) >= 16:
                    idx_g = torch.tensor(idxs, dtype=torch.long, device=device)
                    sub = c_new[idx_g]
                    mu = sub.mean(dim=0, keepdim=True)
                    diff = sub - gamma * mu
                    diff_norm = diff.norm(dim=-1, keepdim=True)
                    safe = diff_norm > 1e-5
                    c_centered[idx_g] = torch.where(safe, diff / diff_norm.clamp_min(1e-5), sub)
            c_new = c_centered
        eff_new_perturb = float(perturb_std) if new_perturb_std is None else float(new_perturb_std)
        new_sub = _make_orthogonal_subcenters(c_new, sub_k=sub_k, perturb_std=eff_new_perturb, generator=gen)
        if target_norm is not None:
            new_sub = new_sub * float(target_norm)
        full_w[new_mask] = new_sub

    out = full_w.contiguous().view(num_total * sub_k, dim)
    assert torch.isfinite(out).all(), "Expanded subcenter weights contain non-finite values"
    return out


def build_subcenter_weights_from_ptn115(
    ptn_proj_weight: torch.Tensor,
    num_ptn_speakers: int,
    class_to_ptn115_idx: Sequence[int],
    newclass_centroids: Optional[Union[Path, str, torch.Tensor, Dict[str, Any]]] = None,
    perturb_std: float = 0.02,
    seed: int = 20261215,
) -> torch.Tensor:
    """Convert PTN-115 blocked [3 * N_ptn, D] speed-perturb weights into
    interleaved [C * 3, D] Sub-Center (K=3) weights aligned to class_to_ptn115_idx.

    PTN-115 layout: [0..N) = 1.0x, [N..2N) = 0.9x, [2N..3N) = 1.1x.
    Sub-Center layout: class c owns rows [3c, 3c+1, 3c+2].

    When newclass_centroids is provided (or class_to_ptn115_idx contains -1 entries),
    delegates to build_expanded_subcenter_weights for zero-shock V3 expansion.
    """
    has_new = any(int(i) < 0 for i in class_to_ptn115_idx)
    if newclass_centroids is not None or has_new:
        return build_expanded_subcenter_weights(
            base_proj_weight=ptn_proj_weight,
            num_ptn_speakers=num_ptn_speakers,
            class_to_ptn115_idx=class_to_ptn115_idx,
            newclass_centroids=newclass_centroids,
            sub_k=3,
            perturb_std=perturb_std,
            seed=seed,
            normalize=True,
            base_layout="ptn115_blocked",
        )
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
        excluded_classes: Optional[Sequence[int]] = None,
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
        excl_mask = torch.zeros(num_classes, dtype=torch.bool)
        if excluded_classes:
            for cid in excluded_classes:
                ic = int(cid)
                if 0 <= ic < num_classes:
                    excl_mask[ic] = True
        self.register_buffer("excluded_mask", excl_mask, persistent=False)
        self._has_excluded = bool(excl_mask.any().item())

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
            # Zero out excluded duplicate classes and target class in [c0, c1)
            cloned = False
            if self._has_excluded:
                excl_c = self.excluded_mask[c0:c1]
                if excl_c.any():
                    neg_soft = neg_soft.clone()
                    cloned = True
                    neg_soft[:, excl_c] = 0.0
            in_chunk = (labels >= c0) & (labels < c1)
            if in_chunk.any():
                rows = torch.nonzero(in_chunk, as_tuple=False).squeeze(1)
                cols = labels[rows] - c0
                if not cloned:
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


def main() -> None:
    """Standalone CLI to materialize an expanded zero-shock Sub-Center head tensor."""
    ap = argparse.ArgumentParser(description="Build zero-shock Sub-Center (K=3) warm-start projection weights")
    ap.add_argument("--ptn-ckpt", type=Path, required=True, help="PTN-115 checkpoint containing projection.weight")
    ap.add_argument("--spk2idx", type=Path, required=True, help="V2 or V3 spk2idx.json")
    ap.add_argument(
        "--newclass-centroids",
        type=Path,
        default=None,
        help="Optional newclass_centroids.pt from extract_v3_newclass_centroids.py",
    )
    ap.add_argument(
        "--base-head-ckpt",
        type=Path,
        default=None,
        help="Optional trained base head checkpoint (e.g. E1_r2/model_ep2.pt) to override PTN-115 active base slots",
    )
    ap.add_argument(
        "--base-head-spk2idx",
        type=Path,
        default=None,
        help="Optional spk2idx.json corresponding to --base-head-ckpt (e.g. varlen_v2_index/spk2idx.json)",
    )
    ap.add_argument("--sub-k", type=int, default=3)
    ap.add_argument("--perturb-std", type=float, default=0.02)
    ap.add_argument("--new-perturb-std", type=float, default=None)
    ap.add_argument("--center-gamma", type=float, default=0.50)
    ap.add_argument("--target-norm", type=float, default=None)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--out", type=Path, required=True, help="Output .pt file path")
    args = ap.parse_args()

    with open(args.spk2idx, "r", encoding="utf-8") as f:
        spk_meta = json.load(f)
    class_to_ptn = spk_meta["class_to_ptn115_idx"]

    ptn_ckpt = torch.load(str(args.ptn_ckpt), map_location="cpu", weights_only=False)
    ptn_sd = ptn_ckpt.get("model", ptn_ckpt)
    w_ptn = ptn_sd["projection.weight"].float()
    num_ptn_spks = int(w_ptn.size(0) // 3)

    ov_w = None
    ov_idx = None
    if args.base_head_ckpt is not None:
        bh = torch.load(str(args.base_head_ckpt), map_location="cpu", weights_only=False)
        bh_sd = bh.get("model", bh)
        ov_w = bh_sd["projection.weight"].float()
        if args.base_head_spk2idx is not None:
            with open(args.base_head_spk2idx, "r", encoding="utf-8") as f:
                ov_idx = json.load(f)["class_to_ptn115_idx"]

    w_out = build_expanded_subcenter_weights(
        base_proj_weight=w_ptn,
        num_ptn_speakers=num_ptn_spks,
        class_to_ptn115_idx=class_to_ptn,
        newclass_centroids=args.newclass_centroids,
        sub_k=args.sub_k,
        perturb_std=args.perturb_std,
        seed=args.seed,
        normalize=(args.target_norm is None),
        base_layout="ptn115_blocked",
        base_override_weight=ov_w,
        base_override_ptn_indices=ov_idx,
        newclass_speaker_names=spk_meta.get("new_class_speakers"),
        center_gamma=args.center_gamma,
        target_norm=args.target_norm,
        new_perturb_std=args.new_perturb_std,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "weight": w_out,
            "num_classes": len(class_to_ptn),
            "sub_k": int(args.sub_k),
            "embed_dim": int(w_out.size(1)),
            "perturb_std": float(args.perturb_std),
            "ptn_ckpt": str(args.ptn_ckpt),
            "newclass_centroids": str(args.newclass_centroids) if args.newclass_centroids else None,
        },
        str(args.out),
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "shape": list(w_out.shape),
                "num_classes": len(class_to_ptn),
                "sub_k": int(args.sub_k),
                "min_norm": round(float(w_out.norm(dim=-1).min().item()), 6),
                "max_norm": round(float(w_out.norm(dim=-1).max().item()), 6),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
