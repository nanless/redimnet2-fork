#!/usr/bin/env python3
"""V4 Loss, SubCenter Overhaul, Domain Decorrelation & Training Physics Modules.

Implements:
  - B-P0-1: Purge frozen 0.9x/1.1x speed-perturb ghost subcenters; support K=1 clean
            AAM-Softmax / SphereFace2 and K=2 LogSumExp (LSE) Soft-SubCenter with
            orthogonal diversity regularization (0% ghost negatives, 0% starvation).
  - B-P0-3: Language/Domain Adversarial Head with Gradient Reversal Layer (GRL) and
            Batch + Classifier-Prototype Domain-Mean Orthogonalization Loss.
  - B-P0-4: Analytical equilibrium init_bias solver, smooth linear margin ramp,
            and v4_bucket duration-aware margin scaling (b0: 0.65m, b1: 0.80m, b2+: 1.0m).

All modules are 100% inference-free (dropped after training; zero ONNX/TRT impact).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# B-P0-4: Analytical Equilibrium Bias & Smooth Margin Schedule
# ---------------------------------------------------------------------------

def sphereface2_fun_g(z: torch.Tensor, t: float) -> torch.Tensor:
    return 2.0 * torch.pow((z + 1.0) * 0.5, t) - 1.0


def compute_analytical_equilibrium_bias(
    scale: float,
    margin: float,
    num_active_classes: int,
    sub_k: int = 1,
    t: float = 3.0,
    lanbuda: float = 0.70,
    embed_dim: int = 192,
    expected_pos_cos: float = 0.65,
    neg_cos_sigma: Optional[float] = None,
) -> float:
    """Solve for the exact Jensen-integrated analytical equilibrium bias b* of SphereFace2-C.

    At equilibrium, dE[L_pos + L_neg]/db = 0:
        lanbuda * sigmoid(-(s * (g(c_pos) - m) + b))
      = (1 - lanbuda) * (N_active - 1) * E_{c ~ max_K N(0, sigma^2)}[sigmoid(s * (g(c) + m) + b)]

    Integrating over the non-target cosine tail (sigma = 1.38 / sqrt(D) on real speaker
    hyperspheres, matching V3.1/V3.2 empirical equilibria: m=0.25 -> -1.57, m=0.35 -> -5.07)
    eliminates the +1.19 init_bias shock seen in V3.2.
    """
    n_neg = max(1, int(num_active_classes) - 1)
    s = float(scale)
    m = float(margin)
    lam = min(max(float(lanbuda), 1e-4), 1.0 - 1e-4)
    k = max(1, int(sub_k))
    sigma = float(neg_cos_sigma) if neg_cos_sigma is not None else (1.38 / math.sqrt(max(32.0, float(embed_dim))))

    # 400-point quadrature over [-0.6, 0.75] for max-of-K Gaussian non-target cosines
    n_grid = 400
    x_lo, x_hi = -0.60, 0.75
    dx = (x_hi - x_lo) / float(n_grid - 1)
    inv_sig = 1.0 / max(sigma, 1e-4)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)

    a_neg_list = []
    weights = []
    for i in range(n_grid):
        c = x_lo + i * dx
        z = c * inv_sig
        pdf = math.exp(-0.5 * z * z) * inv_sig * inv_sqrt2pi
        cdf = 0.5 * (1.0 + math.erf(z * inv_sqrt2))
        pk = float(k) * (cdf ** (k - 1)) * pdf
        g_c = 2.0 * (((c + 1.0) * 0.5) ** float(t)) - 1.0
        a_neg_list.append(s * (g_c + m))
        weights.append(pk * dx)
    w_sum = sum(weights)
    if w_sum > 0.0:
        weights = [w / w_sum for w in weights]

    c_pos = float(expected_pos_cos)
    g_pos = 2.0 * (((c_pos + 1.0) * 0.5) ** float(t)) - 1.0
    a_pos = s * (g_pos - m)

    def _sigmoid(v: float) -> float:
        if v >= 60.0:
            return 1.0
        if v <= -60.0:
            return 0.0
        if v >= 0.0:
            z = math.exp(-v)
            return 1.0 / (1.0 + z)
        z = math.exp(v)
        return z / (1.0 + z)

    def _grad_b(b: float) -> float:
        gp = -lam * _sigmoid(-(a_pos + b))
        exp_neg = 0.0
        for a_n, w_n in zip(a_neg_list, weights):
            exp_neg += w_n * _sigmoid(a_n + b)
        gn = (1.0 - lam) * float(n_neg) * exp_neg
        return gp + gn

    # Strictly monotonically increasing in b; bisect to 1e-7.
    lo, hi = -40.0, 15.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _grad_b(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def compute_ramped_margin(
    global_step: int,
    total_steps: int,
    margin_target: float,
    margin_start: Optional[float] = None,
    ramp_frac: float = 0.20,
) -> float:
    """Linear margin ramp m_start -> m_target over the first ramp_frac of total_steps."""
    if margin_start is None or ramp_frac <= 0.0 or total_steps <= 0:
        return float(margin_target)
    ramp_steps = max(1, int(round(float(total_steps) * float(ramp_frac))))
    prog = min(1.0, max(0.0, float(global_step) / float(ramp_steps)))
    return float(margin_start) + prog * (float(margin_target) - float(margin_start))


# ---------------------------------------------------------------------------
# B-P0-1: Purge Frozen 0.9x/1.1x Speed-Perturb Ghost SubCenters
# ---------------------------------------------------------------------------

def _expand_orthogonal_subcenters(
    primary_w: torch.Tensor,
    target_sub_k: int,
    perturb_std: float,
    seed: int,
) -> torch.Tensor:
    """Expand [N, D] primary weights into [N * K, D] preserving native per-class norms."""
    n, d = primary_w.shape
    k = int(target_sub_k)
    if k == 1:
        return primary_w.contiguous().clone()

    orig_norms = primary_w.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    c0 = F.normalize(primary_w.float(), dim=-1)
    gen = torch.Generator(device=c0.device).manual_seed(int(seed))
    subs = [c0]
    basis = [c0]
    p = float(perturb_std)
    for _ in range(1, k):
        if p <= 0.0:
            subs.append(c0.clone())
            continue
        eps = torch.randn((n, d), generator=gen, device=c0.device, dtype=torch.float32)
        for b in basis:
            eps = eps - (eps * b).sum(dim=-1, keepdim=True) * b
        eps = F.normalize(eps, dim=-1)
        basis.append(eps)
        subs.append(F.normalize(c0 + p * eps, dim=-1))
    stacked = torch.stack(subs, dim=1) * orig_norms.unsqueeze(1)  # (N, K, D)
    return stacked.contiguous().view(n * k, d)


@torch.no_grad()
def purge_speed_perturb_subcenters(
    weight: torch.Tensor,
    num_classes: int,
    src_layout: str = "auto",
    target_sub_k: int = 1,
    new_perturb_std: float = 0.12,
    seed: int = 20261217,
    target_dim: Optional[int] = None,
) -> torch.Tensor:
    """Drop frozen 0.9x/1.1x speed-perturb ghost subcenters (k=1,2) cleanly.

    Accepts:
      - interleaved [N * 3, D] (V3.1 / V3.2 trained head -> keeps row 3*c only)
      - ptn115_blocked [3 * N, D] (PTN-115 raw head -> keeps rows [0..N) only)
      - single [N, D]
      - general interleaved [N * K_src, D] -> keeps k=0 only

    Returns clean [N * target_sub_k, target_dim] weight tensor with 0% ghost negatives.
    When target_dim > D (e.g. 192 -> 256), zero-pads the extra columns cleanly so
    initial step-0 cosines and logits match identically.
    """
    assert weight.ndim == 2, f"Expected 2D weight, got {tuple(weight.shape)}"
    n_rows, d = int(weight.size(0)), int(weight.size(1))
    n_cls = int(num_classes)
    w_f = weight.float()

    layout = src_layout
    if layout == "auto":
        if n_rows == n_cls:
            layout = "single"
        elif n_rows % n_cls == 0:
            layout = "interleaved"
        else:
            raise ValueError(
                f"Cannot infer layout for weight {tuple(weight.shape)} and num_classes={n_cls}"
            )

    if layout == "single":
        assert n_rows == n_cls
        primary = w_f
    elif layout == "ptn115_blocked":
        assert n_rows == 3 * n_cls, f"Expected {3 * n_cls} rows for ptn115_blocked, got {n_rows}"
        primary = w_f[:n_cls]
    elif layout == "interleaved":
        assert n_rows % n_cls == 0
        src_k = n_rows // n_cls
        primary = w_f.view(n_cls, src_k, d)[:, 0, :]
    else:
        raise ValueError(f"Unknown src_layout: {layout!r}")

    if target_dim is not None and int(target_dim) != d:
        t_dim = int(target_dim)
        if t_dim < d:
            raise ValueError(f"Cannot shrink head dim {d} -> {t_dim}")
        padded = torch.zeros((n_cls, t_dim), dtype=torch.float32, device=primary.device)
        padded[:, :d] = primary
        primary = padded

    out = _expand_orthogonal_subcenters(
        primary,
        target_sub_k=int(target_sub_k),
        perturb_std=float(new_perturb_std),
        seed=int(seed),
    )
    return out.to(weight.dtype)


# ---------------------------------------------------------------------------
# B-P0-1 & B-P0-4: ChunkedSubCenterLossV4 (K=1 Clean / K=2 LSE + Div + V4 Margin)
# ---------------------------------------------------------------------------

class ChunkedSubCenterLossV4(nn.Module):
    """V4 chunked speaker classification head supporting:
      - loss_type='sphereface2' (Asymmetric SphereFace2-C) or 'aam' (AAM-Softmax / ArcFace)
      - sub_k=1 (clean single-center) or sub_k>=2 with subcenter_pool='lse' (LogSumExp soft pooling)
      - orthogonal subcenter diversity regularization on active batch classes (prevents K>=2 collapse)
      - v4_bucket duration-aware positive margin (b0 <0.5s: 0.65m, b1 0.5-1.0s: 0.80m, b2+ >=1.0s: 1.0m)
      - smooth margin ramp via set_margin_base(m)
      - excluded duplicate/dead class masking
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        sub_k: int = 1,
        loss_type: str = "sphereface2",
        subcenter_pool: str = "lse",
        subcenter_tau: float = 0.10,
        subcenter_div_weight: float = 0.0,
        subcenter_div_margin: float = 0.70,
        scale: float = 32.0,
        margin_base: float = 0.35,
        t: float = 3.0,
        lanbuda: float = 0.70,
        init_bias: Optional[float] = None,
        chunk_size: int = 32768,
        excluded_classes: Optional[Sequence[int]] = None,
        duration_margin_mode: str = "v4_bucket",
    ):
        super().__init__()
        if loss_type not in ("sphereface2", "aam"):
            raise ValueError(f"Unsupported loss_type: {loss_type!r}")
        if subcenter_pool not in ("max", "lse"):
            raise ValueError(f"Unsupported subcenter_pool: {subcenter_pool!r}")
        if duration_margin_mode not in ("v4_bucket", "legacy"):
            raise ValueError(f"Unsupported duration_margin_mode: {duration_margin_mode!r}")

        self.in_features = int(in_features)
        self.num_classes = int(num_classes)
        self.sub_k = int(sub_k)
        self.loss_type = str(loss_type)
        self.subcenter_pool = str(subcenter_pool)
        self.subcenter_tau = float(subcenter_tau)
        self.subcenter_div_weight = float(subcenter_div_weight)
        self.subcenter_div_margin = float(subcenter_div_margin)
        self.scale = float(scale)
        self.margin_base = float(margin_base)
        self.t = float(t)
        self.lanbuda = float(lanbuda)
        self.chunk_size = int(chunk_size)
        self.duration_margin_mode = str(duration_margin_mode)

        excl_mask = torch.zeros(self.num_classes, dtype=torch.bool)
        if excluded_classes:
            for cid in excluded_classes:
                ic = int(cid)
                if 0 <= ic < self.num_classes:
                    excl_mask[ic] = True
        self.register_buffer("excluded_mask", excl_mask, persistent=False)
        self._has_excluded = bool(excl_mask.any().item())
        self.num_active_classes = int(self.num_classes - int(excl_mask.sum().item()))

        self.weight = nn.Parameter(torch.empty(self.num_classes * self.sub_k, self.in_features))
        nn.init.xavier_uniform_(self.weight)

        if init_bias is None:
            init_bias = compute_analytical_equilibrium_bias(
                scale=self.scale,
                margin=self.margin_base,
                num_active_classes=self.num_active_classes,
                sub_k=self.sub_k,
                t=self.t,
                lanbuda=self.lanbuda,
                embed_dim=self.in_features,
            )
        self.bias = nn.Parameter(torch.full((1, 1), float(init_bias)))
        if self.loss_type == "aam":
            # Keep bias parameter non-trainable in AAM mode so state_dict schema stays uniform
            self.bias.requires_grad_(False)

    def set_margin_base(self, new_margin: float, track_bias_equilibrium: bool = False) -> None:
        old_m = float(self.margin_base)
        new_m = float(new_margin)
        if track_bias_equilibrium and self.loss_type == "sphereface2" and abs(new_m - old_m) > 1e-8:
            b_old = compute_analytical_equilibrium_bias(
                scale=self.scale,
                margin=old_m,
                num_active_classes=self.num_active_classes,
                sub_k=self.sub_k,
                t=self.t,
                lanbuda=self.lanbuda,
                embed_dim=self.in_features,
            )
            b_new = compute_analytical_equilibrium_bias(
                scale=self.scale,
                margin=new_m,
                num_active_classes=self.num_active_classes,
                sub_k=self.sub_k,
                t=self.t,
                lanbuda=self.lanbuda,
                embed_dim=self.in_features,
            )
            with torch.no_grad():
                self.bias.add_(float(b_new - b_old))
        self.margin_base = new_m

    def _pool_subcenters(self, cos_k: torch.Tensor) -> torch.Tensor:
        """Pool cosine scores over last dim K -> (...)."""
        if self.sub_k == 1:
            return cos_k.squeeze(-1)
        if self.subcenter_pool == "max":
            return cos_k.max(dim=-1).values
        # LogSumExp Soft-SubCenter: tau * (logsumexp(c / tau) - log(K))
        # Bounded in [-1, 1], exact identity when all K subcenters agree, 0% starvation.
        tau = max(1e-4, self.subcenter_tau)
        return tau * (torch.logsumexp(cos_k / tau, dim=-1) - math.log(float(self.sub_k)))

    def compute_positive_margin(
        self,
        durations_sec: Optional[torch.Tensor],
        tier_scales: Optional[torch.Tensor],
        device: torch.device,
        batch_size: int,
    ) -> torch.Tensor:
        if durations_sec is None:
            mp = torch.full((batch_size,), self.margin_base, device=device, dtype=torch.float32)
        elif self.duration_margin_mode == "v4_bucket":
            d = durations_sec.to(device=device, dtype=torch.float32)
            scale_d = torch.where(
                d < 0.50,
                torch.full_like(d, 0.65),
                torch.where(d < 1.00, torch.full_like(d, 0.80), torch.ones_like(d)),
            )
            mp = self.margin_base * scale_d
        else:
            d = durations_sec.to(device=device, dtype=torch.float32).clamp(min=0.25)
            f = (torch.log(d / 0.25) / math.log(3.0 / 0.25)).clamp(0.0, 1.0)
            mp = self.margin_base * (0.55 + 0.45 * f)
        if tier_scales is not None:
            mp = mp * tier_scales.to(device=device, dtype=torch.float32)
        return mp

    def compute_subcenter_diversity_loss(self, w_norm: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Penalize excessive pairwise cosine (> div_margin) among K>=2 subcenters of active batch classes."""
        if self.sub_k <= 1 or self.subcenter_div_weight <= 0.0:
            return w_norm.new_zeros(())
        uniq = torch.unique(labels.long())
        k = self.sub_k
        offsets = torch.arange(k, device=w_norm.device, dtype=torch.long).unsqueeze(0)
        sub_w = w_norm[uniq.unsqueeze(1) * k + offsets]  # (U, K, D)
        gram = torch.bmm(sub_w, sub_w.transpose(1, 2))  # (U, K, K)
        eye = torch.eye(k, device=w_norm.device, dtype=torch.bool).unsqueeze(0)
        off_diag = gram.masked_select(~eye)
        excess = F.relu(off_diag - self.subcenter_div_margin)
        return self.subcenter_div_weight * (excess * excess).mean()

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        durations_sec: Optional[torch.Tensor] = None,
        tier_scales: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        x = F.normalize(embeddings.float(), dim=1)
        w = F.normalize(self.weight.float(), dim=1)
        b_size = x.size(0)
        k = self.sub_k
        s = self.scale
        m_p = self.compute_positive_margin(durations_sec, tier_scales, x.device, b_size)

        # Positive cosine
        base_idx = labels.long() * k
        offsets = torch.arange(k, device=x.device, dtype=torch.long).unsqueeze(0)
        pos_w = w[base_idx.unsqueeze(1) + offsets]  # (B, K, D)
        pos_cos_all = torch.einsum("bd,bkd->bk", x, pos_w)  # (B, K)
        pos_cos = self._pool_subcenters(pos_cos_all)  # (B,)

        div_loss = self.compute_subcenter_diversity_loss(w, labels)

        if self.loss_type == "sphereface2":
            b_param = self.bias.float().view(1)
            m_n = self.margin_base
            g_pos = sphereface2_fun_g(pos_cos.clamp(-1.0, 1.0), self.t)
            pos_logit = s * (g_pos - m_p) + b_param
            loss_pos = self.lanbuda * F.softplus(-pos_logit)

            loss_neg_acc = torch.zeros(b_size, device=x.device, dtype=torch.float32)
            c_step = max(1, self.chunk_size)
            for c0 in range(0, self.num_classes, c_step):
                c1 = min(self.num_classes, c0 + c_step)
                w_chunk = w[c0 * k : c1 * k]
                cos_chunk_k = F.linear(x, w_chunk).view(b_size, c1 - c0, k)
                cos_chunk = self._pool_subcenters(cos_chunk_k)
                g_chunk = sphereface2_fun_g(cos_chunk.clamp(-1.0, 1.0), self.t)
                neg_logits = s * (g_chunk + m_n) + b_param
                neg_soft = F.softplus(neg_logits)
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

            per_sample = loss_pos + (1.0 - self.lanbuda) * loss_neg_acc
        else:
            # Clean Chunked AAM-Softmax (ArcFace): exact logsumexp across chunks!
            cos_clamped = pos_cos.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            sin_t = torch.sqrt((1.0 - cos_clamped * cos_clamped).clamp_min(1e-7))
            cos_m = torch.cos(m_p)
            sin_m = torch.sin(m_p)
            phi = cos_clamped * cos_m - sin_t * sin_m
            # Easy-margin fallback when theta + m > pi
            th = torch.cos(math.pi - m_p)
            mm = torch.sin(math.pi - m_p) * m_p
            phi = torch.where(cos_clamped > th, phi, cos_clamped - mm)
            pos_logit = s * phi  # (B,)

            # Streaming log-sum-exp over chunks for exact cross-entropy without materializing [B, C]
            lse_chunks = [pos_logit.unsqueeze(1)]
            c_step = max(1, self.chunk_size)
            for c0 in range(0, self.num_classes, c_step):
                c1 = min(self.num_classes, c0 + c_step)
                w_chunk = w[c0 * k : c1 * k]
                cos_chunk_k = F.linear(x, w_chunk).view(b_size, c1 - c0, k)
                cos_chunk = self._pool_subcenters(cos_chunk_k)
                logits_c = s * cos_chunk
                cloned = False
                if self._has_excluded:
                    excl_c = self.excluded_mask[c0:c1]
                    if excl_c.any():
                        logits_c = logits_c.clone()
                        cloned = True
                        logits_c[:, excl_c] = -1e9
                in_chunk = (labels >= c0) & (labels < c1)
                if in_chunk.any():
                    rows = torch.nonzero(in_chunk, as_tuple=False).squeeze(1)
                    cols = labels[rows] - c0
                    if not cloned:
                        logits_c = logits_c.clone()
                    logits_c[rows, cols] = -1e9
                lse_chunks.append(torch.logsumexp(logits_c, dim=1, keepdim=True))
            total_lse = torch.logsumexp(torch.cat(lse_chunks, dim=1), dim=1)
            per_sample = total_lse - pos_logit

        if sample_weights is not None:
            sw = sample_weights.to(device=x.device, dtype=torch.float32)
            base_loss = (per_sample * sw).sum() / sw.sum().clamp_min(1e-6)
        else:
            base_loss = per_sample.mean()
        total_loss = base_loss + div_loss
        if return_aux:
            return pos_cos.detach(), total_loss, {"div_loss": div_loss.detach()}
        return pos_cos.detach(), total_loss


# ---------------------------------------------------------------------------
# B-P0-3: Language / Domain Decorrelation (GRL + Domain-Mean Orthogonalization)
# ---------------------------------------------------------------------------

class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, float(alpha))


def grl_schedule(progress: float, gamma: float = 10.0) -> float:
    """Ganin et al. smooth warm-ramp schedule: 0.0 -> 1.0 as progress goes 0 -> 1."""
    p = min(1.0, max(0.0, float(progress)))
    return float(2.0 / (1.0 + math.exp(-float(gamma) * p)) - 1.0)


class DomainAdversarialHead(nn.Module):
    """Domain/Language adversarial classifier with Gradient Reversal Layer (GRL).

    Encourages speaker embeddings to be domain/language-invariant so Vox1-B
    (100% cross-language positive vs same-language negative) never degrades when
    adding monolingual Chinese / child domains.
    """

    def __init__(self, embed_dim: int, num_domains: int = 6, hidden_dim: int = 128):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_domains = int(num_domains)
        self.net = nn.Sequential(
            nn.Linear(self.embed_dim, int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.num_domains),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        domain_ids: torch.Tensor,
        grl_alpha: float = 1.0,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        valid = (domain_ids >= 0) & (domain_ids < self.num_domains)
        if not valid.any():
            return embeddings.new_zeros(())
        e_norm = F.normalize(embeddings[valid].float(), dim=-1)
        e_rev = grad_reverse(e_norm, alpha=grl_alpha)
        logits = self.net(e_rev)
        per_item = F.cross_entropy(logits, domain_ids[valid].long(), reduction="none")
        if sample_weights is not None:
            sw = sample_weights[valid].to(device=per_item.device, dtype=torch.float32)
            return (per_item * sw).sum() / sw.sum().clamp_min(1e-6)
        return per_item.mean()


def _domain_mean_penalty(
    vecs: torch.Tensor,
    domain_ids: torch.Tensor,
    num_domains: int = 6,
    min_per_domain: int = 2,
    sync_ddp: bool = True,
    zero_center_weight: float = 0.25,
) -> torch.Tensor:
    """Differentiable ||mean(v_d) - mean(v_global)||^2 (+ mild ||mean(v_d)||^2) across domains.

    Uses differentiable dist.nn.functional.all_reduce when running DDP so even
    small per-rank long-duration microbatches (bsz=8..14) aggregate domain means
    across all ranks cleanly.
    """
    dev = vecs.device
    d_dim = vecs.size(1)
    dom = domain_ids.long()
    valid = (dom >= 0) & (dom < int(num_domains))
    if not valid.any():
        return vecs.new_zeros(())
    v = vecs[valid]
    dom = dom[valid]

    one_hot = F.one_hot(dom, num_classes=int(num_domains)).to(v.dtype)  # (N, D_dom)
    dom_sums = one_hot.T @ v  # (D_dom, d)
    dom_cnts = one_hot.sum(dim=0)  # (D_dom,)

    use_ddp = (
        sync_ddp
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size() > 1
    )
    if use_ddp:
        import torch.distributed.nn.functional as dist_fn
        dom_sums = dist_fn.all_reduce(dom_sums, op=dist.ReduceOp.SUM)
        cnt_buf = dom_cnts.detach().clone()
        dist.all_reduce(cnt_buf, op=dist.ReduceOp.SUM)
        dom_cnts = cnt_buf

    active_dom = dom_cnts >= float(min_per_domain)
    if int(active_dom.sum().item()) < 2:
        # Even if only 1 domain is present in a tiny synthetic batch, gently pull its mean toward 0
        if int((dom_cnts >= 1.0).sum().item()) >= 1 and zero_center_weight > 0.0:
            present = dom_cnts >= 1.0
            means = dom_sums[present] / dom_cnts[present].unsqueeze(1)
            return float(zero_center_weight) * (means * means).sum(dim=-1).mean()
        return vecs.new_zeros(())

    total_cnt = dom_cnts[active_dom].sum().clamp_min(1.0)
    global_mean = dom_sums[active_dom].sum(dim=0, keepdim=True) / total_cnt  # (1, d)
    dom_means = dom_sums[active_dom] / dom_cnts[active_dom].unsqueeze(1)  # (M, d)

    diff = dom_means - global_mean
    between_loss = (diff * diff).sum(dim=-1).mean()
    if zero_center_weight > 0.0:
        # Directly drives per-domain centroid mean norm (e.g. 2_cnc2 0.3301 -> <0.05) toward 0
        origin_loss = (dom_means * dom_means).sum(dim=-1).mean()
        return between_loss + float(zero_center_weight) * origin_loss
    return between_loss


def domain_mean_orthogonalization_loss(
    embeddings: torch.Tensor,
    domain_ids: torch.Tensor,
    projection_weight: Optional[torch.Tensor] = None,
    labels: Optional[torch.Tensor] = None,
    sub_k: int = 1,
    num_domains: int = 6,
    min_per_domain: int = 2,
    sync_ddp: bool = True,
) -> torch.Tensor:
    """Combined embedding + classifier-prototype domain-mean orthogonalization loss.

    Penalizes ||mean(e_domain) - mean(e_global)||^2 + 0.25*||mean(e_domain)||^2 on both
    batch embeddings and active speaker prototypes so language cannot act as a shortcut axis.
    """
    e_norm = F.normalize(embeddings.float(), dim=-1)
    loss_emb = _domain_mean_penalty(
        e_norm,
        domain_ids,
        num_domains=num_domains,
        min_per_domain=min_per_domain,
        sync_ddp=sync_ddp,
    )
    if projection_weight is None or labels is None:
        return loss_emb

    k = int(sub_k)
    base_idx = labels.long() * k
    offsets = torch.arange(k, device=projection_weight.device, dtype=torch.long).unsqueeze(0)
    w_sel = F.normalize(projection_weight.float()[base_idx.unsqueeze(1) + offsets], dim=-1)  # (B, K, D)
    proto = F.normalize(w_sel.mean(dim=1), dim=-1)  # (B, D)
    loss_proto = _domain_mean_penalty(
        proto,
        domain_ids,
        num_domains=num_domains,
        min_per_domain=min_per_domain,
        sync_ddp=sync_ddp,
    )
    return 0.5 * (loss_emb + loss_proto)
