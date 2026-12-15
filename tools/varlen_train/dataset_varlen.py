"""Zero-copy Arrow mmap dataset & Paired-Duration 9-Bucket Sampler for E1-E4 training.

Key properties:
  - Opens varlen_index.arrow via pa.memory_map() (zero-copy across DataLoader workers).
  - Applies corpus reweighting (55% VB2 / 25% Vox2 / 20% CNC2), per-speaker epoch cap (350),
    and confirmed cross-corpus duplicate exclusion (from LM-1 centroid report if present).
  - Supports:
      * mode="fixed5s"       (E1: debiased cleaned data + 55/25/20 reweight, 5s fixed crop)
      * mode="varlen"        (E2: multi-granularity 1-N word + VAD + long, 9-bucket paired steps)
      * mode="varlen_distill"(E3/E4: + O(1) LOO cross-recording centroid lookup for Anchor 2)
  - Sequential single-open sf.read() of parent audio -> RAM slicing (eliminates FLAC seek failures).
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
from scipy import signal
import soundfile as sf
import torch
from torch.utils.data import Dataset

from tools.varlen_train.augs_classroom import (
    ClassroomAugmentor,
    apply_hann_edge_fade,
    pass_short_waveform_gate,
)

# 9 static buckets calibrated to real A800 PTN run (B * T_pad <= 192 sample-sec -> <= 54.3 GiB reserved)
# Format: (bucket_id, min_s, max_s, pad_s, batch_per_gpu)
# Empirically verified on A800-80GB with worst-case E3 (78 MaskedBN + Sub-Center K=3):
# B * T_pad <= 96..99 -> all 9 buckets peak 37.5-58.5 GiB reserved (>20 GiB safety margin)
PAIRED_BUCKET_SPECS: Tuple[Tuple[int, float, float, float, int], ...] = (
    (0, 0.25, 0.50, 0.50, 128),
    (1, 0.50, 0.75, 0.75, 112),
    (2, 0.75, 1.25, 1.25,  76),
    (3, 1.25, 2.00, 2.00,  48),
    (4, 2.00, 3.00, 3.00,  32),
    (5, 3.00, 4.50, 4.50,  22),
    (6, 4.50, 6.00, 6.00,  16),
    (7, 6.00, 8.00, 8.00,  12),
    (8, 8.00, 10.0, 10.0,   9),
)
SHORT_MED_BUCKETS = (0, 1, 2, 3)
MED_LONG_BUCKETS = (4, 5, 6, 7, 8)
# Relative sampling weights inside each group (emphasize 0.5-2.0s short & 3.0-6.0s long)
SHORT_BUCKET_WEIGHTS = (0.18, 0.28, 0.30, 0.24)
LONG_BUCKET_WEIGHTS = (0.24, 0.28, 0.24, 0.14, 0.10)

# Domain stratification defaults:
# V2 (3 domains): 0=vox2, 1=vb2, 2=cnc2
DEFAULT_V2_DOMAIN_RATIOS: Tuple[float, ...] = (0.25, 0.55, 0.20)
# V3 (6 domains): 0=vox2, 1=vb2, 2=cnc2, 3=public_child, 4=public_cn_multi, 5=elementary_c1
DEFAULT_V3_DOMAIN_RATIOS: Tuple[float, ...] = (0.15, 0.30, 0.12, 0.18, 0.15, 0.10)


def _hash_rec_key(class_id: int, rec_key: str) -> np.uint64:
    import hashlib
    h = hashlib.blake2b(f"{class_id}|{rec_key}".encode("utf-8"), digest_size=8).digest()
    return np.frombuffer(h, dtype=np.uint64)[0]


class LOOCentroidStore:
    """O(1) Leave-One-Out cross-recording LM-1 centroid store (zero-COW numpy arrays across fork)."""

    def __init__(self, centroid_dir: Path):
        self.spk_sum = np.load(centroid_dir / "spk_total_sum.npy", mmap_mode="r")
        self.spk_cnt = np.load(centroid_dir / "spk_total_cnt.npy", mmap_mode="r")
        self.rec_sum = np.load(centroid_dir / "rec_sum_fp16.npy", mmap_mode="r")
        self.rec_cnt = np.load(centroid_dir / "rec_cnt.npy", mmap_mode="r")
        hash_file = centroid_dir / "rec_hash_keys.npy"
        rids_file = centroid_dir / "rec_hash_rids.npy"
        if hash_file.exists() and rids_file.exists():
            self._hashes = np.load(hash_file, mmap_mode="r")
            self._rids = np.load(rids_file, mmap_mode="r")
        else:
            rec_tbl = pq.read_table(centroid_dir / "rec_key_table.parquet")
            rids = rec_tbl["rec_id"].to_numpy(zero_copy_only=False).astype(np.int32)
            cids = rec_tbl["class_id"].to_pylist()
            rks = rec_tbl["rec_key"].to_pylist()
            hashes = np.fromiter((_hash_rec_key(c, rk) for c, rk in zip(cids, rks)), dtype=np.uint64, count=len(rids))
            order = np.argsort(hashes)
            self._hashes = np.ascontiguousarray(hashes[order])
            self._rids = np.ascontiguousarray(rids[order])

    def _lookup_rid(self, class_id: int, rec_key: str) -> Optional[int]:
        h = _hash_rec_key(class_id, rec_key)
        pos = int(np.searchsorted(self._hashes, h))
        if pos < len(self._hashes) and self._hashes[pos] == h:
            return int(self._rids[pos])
        return None

    def get_loo_centroid(self, class_id: int, rec_key: str) -> Optional[np.ndarray]:
        if class_id < 0 or class_id >= len(self.spk_cnt):
            return None
        tot_c = int(self.spk_cnt[class_id])
        if tot_c <= 0:
            return None
        rid = self._lookup_rid(class_id, rec_key)
        if rid is not None:
            rc = int(self.rec_cnt[rid])
            if tot_c <= rc:
                # Single-recording speaker -> no cross-recording LOO centroid
                return None
            vec = self.spk_sum[class_id].astype(np.float32) - self.rec_sum[rid].astype(np.float32)
        else:
            vec = self.spk_sum[class_id].astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return None
        return (vec / norm).astype(np.float32)


def load_excluded_dup_classes(centroid_dir: Optional[Path], index_dir: Optional[Path] = None) -> Set[int]:
    out: Set[int] = set()
    candidates = []
    if index_dir is not None:
        candidates.append(index_dir / "excluded_dup_classes.json")
    if centroid_dir is not None:
        candidates.append(centroid_dir / "confirmed_duplicate_vb2_classes.json")
        candidates.append(centroid_dir / "excluded_dup_classes.json")
    for f in candidates:
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
            for key in ("excluded_class_ids", "excluded_vb2_class_ids"):
                for x in data.get(key, []):
                    out.add(int(x))
    return out


class VarLenArrowIndex:
    """Lightweight read-only wrapper over zero-copy mmap varlen_index.arrow."""

    def __init__(
        self,
        arrow_path: Path,
        excluded_classes: Optional[Set[int]] = None,
        allow_singing_b2: bool = False,
        allow_gray_b3: bool = False,
    ):
        self.arrow_path = arrow_path
        self._mmap = pa.memory_map(str(arrow_path), "r")
        self.table = pa_ipc.open_file(self._mmap).read_all()
        self.n_rows = self.table.num_rows

        col_names = set(self.table.column_names)
        self.class_id = self.table["class_id"].to_numpy(zero_copy_only=False)
        self.dataset_id = self.table["dataset_id"].to_numpy(zero_copy_only=False)
        self.domain_id = (
            self.table["domain_id"].to_numpy(zero_copy_only=False)
            if "domain_id" in col_names
            else self.dataset_id
        )
        self.tier = self.table["tier"].to_numpy(zero_copy_only=False)
        self.sub_tier = self.table["sub_tier"].to_numpy(zero_copy_only=False)
        self.dur_ms = self.table["dur_ms"].to_numpy(zero_copy_only=False)
        self.rms_db = self.table["rms_db"].to_numpy(zero_copy_only=False)
        self.bucket_mask = self.table["bucket_mask"].to_numpy(zero_copy_only=False)
        self.num_channels = (
            self.table["num_channels"].to_numpy(zero_copy_only=False)
            if "num_channels" in col_names
            else None
        )
        self.sample_rate = (
            self.table["sample_rate"].to_numpy(zero_copy_only=False)
            if "sample_rate" in col_names
            else None
        )
        self.active_start_ms = (
            self.table["active_start_ms"].to_numpy(zero_copy_only=False)
            if "active_start_ms" in col_names
            else None
        )
        self.active_end_ms = (
            self.table["active_end_ms"].to_numpy(zero_copy_only=False)
            if "active_end_ms" in col_names
            else None
        )
        self.needs_vad_trim = (
            self.table["needs_vad_trim"].to_numpy(zero_copy_only=False)
            if "needs_vad_trim" in col_names
            else None
        )
        self.has_v3_domains = bool(self.n_rows > 0 and int(self.domain_id.max()) >= 3)

        # Build valid row indices per dataset (0=vox2, 1=vb2, 2=cnc2)
        excl = excluded_classes or set()
        valid = np.ones(self.n_rows, dtype=bool)
        if not allow_singing_b2:
            valid &= (self.sub_tier != 32)
        if not allow_gray_b3:
            valid &= (self.sub_tier != 33)
        if excl:
            excl_arr = np.fromiter(excl, dtype=self.class_id.dtype)
            valid &= ~np.isin(self.class_id, excl_arr)
        self.valid_mask = valid

    def _normalize_domain_ratios(
        self,
        target_ratios: Optional[Union[Sequence[float], Dict[int, float]]],
    ) -> List[Tuple[int, float]]:
        if target_ratios is None:
            raw_items = list(
                enumerate(DEFAULT_V3_DOMAIN_RATIOS if self.has_v3_domains else DEFAULT_V2_DOMAIN_RATIOS)
            )
        elif isinstance(target_ratios, dict):
            raw_items = [(int(k), float(v)) for k, v in sorted(target_ratios.items())]
        else:
            raw_items = [(int(i), float(v)) for i, v in enumerate(target_ratios)]

        active: List[Tuple[int, float]] = []
        for dom_id, weight in raw_items:
            if weight <= 0.0:
                continue
            if bool((self.valid_mask & (self.domain_id == dom_id)).any()):
                active.append((dom_id, weight))
        total_w = sum(w for _, w in active)
        if total_w <= 0.0:
            return []
        return [(dom_id, w / total_w) for dom_id, w in active]

    def build_reweighted_pool(
        self,
        epoch_seed: int,
        target_ratios: Optional[Union[Sequence[float], Dict[int, float]]] = None,
        max_utts_per_spk: int = 350,
        spk_temp_alpha: float = 0.65,
        total_samples_per_epoch: int = 2_000_000,
        bucket_id: Optional[int] = None,
    ) -> np.ndarray:
        """Sample row indices honoring domain ratios (v2 0..2 or v3 0..5), speaker cap, and temperature smoothing.

        When ``bucket_id`` is provided, restricts each domain to rows eligible for that
        bucket (falling back to all valid rows of that domain only if empty) so short and
        long buckets preserve consistent domain ratios.
        """
        rng = np.random.default_rng(epoch_seed)
        selected_parts = []
        b_flag = (1 << int(bucket_id)) if bucket_id is not None else None
        norm_ratios = self._normalize_domain_ratios(target_ratios)
        for dom_id, ratio in norm_ratios:
            n_target = int(round(total_samples_per_epoch * ratio))
            if n_target <= 0:
                continue
            ds_mask = self.valid_mask & (self.domain_id == dom_id)
            if b_flag is not None:
                ds_rows = np.nonzero(ds_mask & ((self.bucket_mask & b_flag) != 0))[0]
                if len(ds_rows) == 0:
                    ds_rows = np.nonzero(ds_mask)[0]
            else:
                ds_rows = np.nonzero(ds_mask)[0]
            if len(ds_rows) == 0:
                continue
            c_ds = self.class_id[ds_rows]
            # Group by speaker for cap & temperature smoothing
            order = np.argsort(c_ds, kind="mergesort")
            sorted_rows = ds_rows[order]
            sorted_c = c_ds[order]
            uniq_c, starts, counts = np.unique(sorted_c, return_index=True, return_counts=True)
            eff_counts = np.minimum(counts, max_utts_per_spk).astype(np.float64)
            spk_weights = np.power(eff_counts, spk_temp_alpha)
            spk_probs = spk_weights / spk_weights.sum()
            # Draw speakers with replacement, then pick random clip within each speaker
            chosen_spk_idx = rng.choice(len(uniq_c), size=n_target, replace=True, p=spk_probs)
            offsets = (rng.random(n_target) * counts[chosen_spk_idx]).astype(np.int64)
            chosen_rows = sorted_rows[starts[chosen_spk_idx] + offsets]
            selected_parts.append(chosen_rows)

        pool = np.concatenate(selected_parts) if selected_parts else np.zeros(0, dtype=np.int64)
        rng.shuffle(pool)
        return pool

    def build_stratified_bucket_pools(
        self,
        epoch_seed: int,
        target_ratios: Optional[Union[Sequence[float], Dict[int, float]]] = None,
        max_utts_per_spk: int = 350,
        spk_temp_alpha: float = 0.65,
        samples_per_bucket: int = 400_000,
    ) -> Dict[int, np.ndarray]:
        """Build per-bucket corpus-stratified row pools so short & long buckets keep consistent ratios."""
        pools: Dict[int, np.ndarray] = {}
        fallback_pool: Optional[np.ndarray] = None
        for b_id, _, _, _, _ in PAIRED_BUCKET_SPECS:
            p = self.build_reweighted_pool(
                epoch_seed=epoch_seed + (b_id + 1) * 1009,
                target_ratios=target_ratios,
                max_utts_per_spk=max_utts_per_spk,
                spk_temp_alpha=spk_temp_alpha,
                total_samples_per_epoch=samples_per_bucket,
                bucket_id=b_id,
            )
            if len(p) == 0:
                if fallback_pool is None:
                    fallback_pool = self.build_reweighted_pool(
                        epoch_seed=epoch_seed,
                        target_ratios=target_ratios,
                        max_utts_per_spk=max_utts_per_spk,
                        spk_temp_alpha=spk_temp_alpha,
                        total_samples_per_epoch=samples_per_bucket,
                        bucket_id=None,
                    )
                p = fallback_pool
            pools[b_id] = p
        return pools


def _trim_active_span(wav: np.ndarray, sr: int) -> Tuple[int, int]:
    """Lightweight frame-RMS active-region trim (20ms frame / 10ms hop, p95 * 0.08, +100ms pad)."""
    n = len(wav)
    win = max(1, int(round(0.020 * sr)))
    hop = max(1, int(round(0.010 * sr)))
    if n < win:
        return (0, n)
    n_frm = (n - win) // hop + 1
    idx = np.arange(0, n_frm * hop, hop)
    frames = np.lib.stride_tricks.sliding_window_view(wav, win)[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p95 = float(np.percentile(rms, 95))
    if p95 < 1e-5:
        return (0, n)
    thr = max(1e-4, 0.08 * p95)
    active = np.flatnonzero(rms >= thr)
    if len(active) == 0:
        return (0, n)
    pad = int(round(0.100 * sr))
    s_i = max(0, int(active[0]) * hop - pad)
    e_i = min(n, int(active[-1]) * hop + win + pad)
    if (e_i - s_i) < int(0.25 * sr):
        return (0, n)
    return (s_i, e_i)


class VarLenAudioDataset(Dataset):
    """Fetches a requested (row_idx, bucket_id, target_sec, pad_sec) tuple cleanly."""

    def __init__(
        self,
        index: VarLenArrowIndex,
        mode: str = "varlen",  # fixed5s | varlen | varlen_distill
        augmentor: Optional[ClassroomAugmentor] = None,
        loo_store: Optional[LOOCentroidStore] = None,
        sr: int = 16000,
        enable_kd: bool = True,
        a1_prob: float = 0.35,
    ):
        self.index = index
        self.mode = mode
        self.augmentor = augmentor
        self.loo_store = loo_store
        self.sr = sr
        self.enable_kd = bool(enable_kd)
        self.a1_prob = float(a1_prob)

        self.audio_path_col = index.table["audio_path"]
        self.rec_key_col = index.table["rec_key"]
        self.vad_s_col = index.table["vad_starts_ms"]
        self.vad_e_col = index.table["vad_ends_ms"]
        self.w_s_col = index.table["word_starts_ms"]
        self.w_e_col = index.table["word_ends_ms"]
        self.w_f_col = index.table["word_flags"]

        self._valid_rows = np.nonzero(index.valid_mask)[0]
        self._bucket_valid_rows: Dict[int, np.ndarray] = {}
        for b_id, _, _, _, _ in PAIRED_BUCKET_SPECS:
            rows_b = np.nonzero(index.valid_mask & ((index.bucket_mask & (1 << b_id)) != 0))[0]
            self._bucket_valid_rows[b_id] = rows_b if len(rows_b) > 0 else self._valid_rows

    def __len__(self) -> int:
        return self.index.n_rows

    def _get_vad_spans(
        self,
        wav_len: int,
        row_idx: int,
        wav: Optional[np.ndarray] = None,
        offset_ms: float = 0.0,
    ) -> List[Tuple[int, int]]:
        sr = self.sr
        vad_s = self.vad_s_col[row_idx].as_py() or []
        vad_e = self.vad_e_col[row_idx].as_py() or []
        spans = [
            (
                int(round((s - offset_ms) * sr / 1000.0)),
                int(round((e - offset_ms) * sr / 1000.0)),
            )
            for s, e in zip(vad_s, vad_e)
        ]
        spans = [(max(0, s), min(wav_len, e)) for s, e in spans if min(wav_len, e) > max(0, s)]
        if not spans:
            spans = [(0, wav_len)]
        # Un-trimmed public corpora carry trivial full-clip VAD [(0, len(wav))];
        # trim leading/trailing silence so short/long crops land on active speech.
        if wav is not None and spans == [(0, wav_len)] and wav_len > int(0.8 * sr):
            spans = [_trim_active_span(wav, sr)]
        return spans

    def _crop_from_wav_with_span(
        self,
        wav: np.ndarray,
        row_idx: int,
        min_s: float,
        max_s: float,
        rng: random.Random,
        offset_ms: float = 0.0,
    ) -> Tuple[np.ndarray, float, int, int]:
        """Crop a clean segment in [min_s, max_s], returning (seg, dur_s, start_idx, end_idx)."""
        sr = self.sr
        clip_rms_db = float(self.index.rms_db[row_idx])
        if (not math.isfinite(clip_rms_db) or abs(clip_rms_db + 24.0) < 1e-3) and len(wav) > 0:
            clip_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(wav * wav))) + 1e-6)

        # View 1: 1-N complete word/char islands when target bucket <= 2.0s (55% prob if available)
        if self.mode != "fixed5s" and max_s <= 2.0 and rng.random() < 0.55:
            ws = self.w_s_col[row_idx].as_py() or []
            we = self.w_e_col[row_idx].as_py() or []
            wf = self.w_f_col[row_idx].as_py() or []
            cand = [
                k for k in range(len(ws))
                if min_s <= ((we[k] - ws[k]) / 1000.0) <= max_s
                and (ws[k] >= offset_ms)
                and (int(round((we[k] - offset_ms) * sr / 1000.0)) <= len(wav))
            ]
            if cand:
                rng.shuffle(cand)
                for k in cand[:3]:
                    s_i = max(0, int(round((ws[k] - offset_ms) * sr / 1000.0)))
                    e_i = min(len(wav), int(round((we[k] - offset_ms) * sr / 1000.0)))
                    seg = wav[s_i:e_i]
                    if pass_short_waveform_gate(seg, clip_rms_db, sr=sr):
                        fl = int(wf[k])
                        seg = apply_hann_edge_fade(seg, bool(fl & 1), bool(fl & 2), sr=sr)
                        return seg, len(seg) / float(sr), s_i, e_i

        # View 2/3: Safe VAD contiguous span crop
        target_s = max_s if self.mode == "fixed5s" else rng.uniform(min_s, max_s)
        req = int(round(target_s * sr))
        spans = self._get_vad_spans(len(wav), row_idx, wav=wav, offset_ms=offset_ms)

        long_enough = [sp for sp in spans if (sp[1] - sp[0]) >= req]
        is_short_varlen = (self.mode != "fixed5s" and max_s <= 2.0)

        if is_short_varlen and len(wav) > 0:
            best_tuple = None
            best_rms = -1.0
            n_tries = 5
            for _ in range(n_tries):
                s_i, e_i = rng.choice(long_enough) if long_enough else max(spans, key=lambda sp: sp[1] - sp[0])
                span_len = e_i - s_i
                if span_len > req:
                    off = rng.randint(0, span_len - req)
                    c_s, c_e = s_i + off, s_i + off + req
                else:
                    c_s, c_e = s_i, e_i
                cand_seg = wav[c_s:c_e]
                tight_l = c_s > s_i
                tight_r = c_e < e_i
                if pass_short_waveform_gate(cand_seg, clip_rms_db, sr=sr):
                    cand_seg = apply_hann_edge_fade(cand_seg, tight_l, tight_r, sr=sr)
                    return cand_seg, len(cand_seg) / float(sr), c_s, c_e
                cand_rms = float(np.sqrt(np.mean(cand_seg * cand_seg) + 1e-12)) if len(cand_seg) > 0 else 0.0
                if cand_rms > best_rms:
                    best_rms = cand_rms
                    best_tuple = (cand_seg, c_s, c_e, tight_l, tight_r)
            seg, c_s, c_e, tight_l, tight_r = best_tuple
            seg = apply_hann_edge_fade(seg, tight_l, tight_r, sr=sr)
            return seg, len(seg) / float(sr), c_s, c_e

        # Long / fixed5s crop
        s_i, e_i = rng.choice(long_enough) if long_enough else max(spans, key=lambda sp: sp[1] - sp[0])
        seg = wav[s_i:e_i]
        c_s, c_e = s_i, e_i
        if len(seg) > req:
            off = rng.randint(0, len(seg) - req)
            c_s, c_e = s_i + off, s_i + off + req
            seg = wav[c_s:c_e]
        elif self.mode == "fixed5s" and len(seg) < req and len(seg) > 0:
            # Fixed-5s E1 baseline mirrors LM wrap-pad only if clip < 5s
            reps = (req // len(seg)) + 1
            seg = np.tile(seg, reps)[:req]
        return seg, len(seg) / float(sr), c_s, c_e

    def _crop_from_wav(
        self,
        wav: np.ndarray,
        row_idx: int,
        min_s: float,
        max_s: float,
        rng: random.Random,
    ) -> Tuple[np.ndarray, float]:
        seg, dur_s, _, _ = self._crop_from_wav_with_span(wav, row_idx, min_s, max_s, rng)
        return seg, dur_s

    def _crop_clean_teacher_anchor(
        self,
        wav: np.ndarray,
        row_idx: int,
        exclude_span: Tuple[int, int],
        rng: random.Random,
        min_s: float = 2.0,
        max_s: float = 3.0,
        min_accept_s: float = 1.5,
        offset_ms: float = 0.0,
    ) -> np.ndarray:
        """Extract a CLEAN (unaugmented) teacher anchor segment preferring non-overlapping speech."""
        sr = self.sr
        ex_s, ex_e = exclude_span
        req = int(round(rng.uniform(min_s, max_s) * sr))
        min_accept = int(round(min_accept_s * sr))

        def _subtract(spans_in: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
            rem: List[Tuple[int, int]] = []
            for s, e in spans_in:
                if e <= ex_s or s >= ex_e:
                    rem.append((s, e))
                else:
                    if ex_s > s:
                        rem.append((s, ex_s))
                    if e > ex_e:
                        rem.append((ex_e, e))
            return [(s, e) for s, e in rem if (e - s) >= min_accept]

        vad_spans = self._get_vad_spans(len(wav), row_idx, wav=wav, offset_ms=offset_ms)
        non_overlap = _subtract(vad_spans)
        if not non_overlap:
            non_overlap = _subtract([(0, len(wav))])

        cand_spans = non_overlap if non_overlap else vad_spans
        long_enough = [sp for sp in cand_spans if (sp[1] - sp[0]) >= req]
        s_i, e_i = rng.choice(long_enough) if long_enough else max(cand_spans, key=lambda sp: sp[1] - sp[0])
        seg = wav[s_i:e_i]
        if len(seg) > req:
            off = rng.randint(0, len(seg) - req)
            seg = seg[off : off + req]
        return np.ascontiguousarray(seg, dtype=np.float32)

    def _decode_audio_row(
        self,
        path: str,
        row_idx: int,
        max_s: float,
        rng: random.Random,
    ) -> Tuple[np.ndarray, float]:
        """Decode audio for row_idx, using O(1) seek partial read for >30s uncompressed .wav files."""
        offset_ms = 0.0
        used_seek = False
        needs_trim = bool(self.index.needs_vad_trim is not None and self.index.needs_vad_trim[row_idx])
        idx_dur_ms = int(self.index.dur_ms[row_idx])

        if path.lower().endswith(".wav") and idx_dur_ms > 30000:
            try:
                with sf.SoundFile(path, "r") as f:
                    sr_nat = int(f.samplerate)
                    total_frames = len(f)
                    if f.format == "WAV" and f.seekable() and sr_nat > 0 and (total_frames / float(sr_nat)) > 30.0:
                        total_s = total_frames / float(sr_nat)
                        if needs_trim:
                            a_s = max(0.0, float(self.index.active_start_ms[row_idx]) / 1000.0)
                            a_e = min(total_s, float(self.index.active_end_ms[row_idx]) / 1000.0)
                            bound_s, bound_e = (a_s, a_e) if (a_e - a_s) >= 0.25 else (0.0, total_s)
                        else:
                            bound_s, bound_e = 0.0, total_s
                        vad_s = self.vad_s_col[row_idx].as_py() or []
                        vad_e = self.vad_e_col[row_idx].as_py() or []
                        base_off = bound_s if needs_trim else 0.0
                        spans_s = [
                            (max(bound_s, base_off + s / 1000.0), min(bound_e, base_off + e / 1000.0))
                            for s, e in zip(vad_s, vad_e)
                        ]
                        spans_s = [(s, e) for s, e in spans_s if e > s]
                        if not spans_s:
                            spans_s = [(bound_s, bound_e)]
                        long_enough = [sp for sp in spans_s if (sp[1] - sp[0]) >= max_s]
                        sp_s, sp_e = rng.choice(long_enough) if long_enough else max(spans_s, key=lambda sp: sp[1] - sp[0])
                        buf_s = 4.0 if (self.mode == "varlen_distill" and self.enable_kd) else 2.0
                        if (sp_e - sp_s) <= (max_s + 2.0 * buf_s):
                            win_s = max(bound_s, sp_s - 2.0)
                            win_e = min(bound_e, sp_e + 2.0)
                        else:
                            crop_s = rng.uniform(sp_s, sp_e - max_s)
                            win_s = max(bound_s, crop_s - buf_s)
                            win_e = min(bound_e, crop_s + max_s + buf_s)
                        f_start = max(0, int(round(win_s * sr_nat)))
                        f_end = min(total_frames, int(round(win_e * sr_nat)))
                        if (f_end - f_start) >= int(0.25 * sr_nat):
                            f.seek(f_start)
                            w = f.read(f_end - f_start, dtype="float32", always_2d=False)
                            sr = sr_nat
                            offset_ms = (f_start * 1000.0 / float(sr_nat)) - (base_off * 1000.0)
                            used_seek = True
            except Exception:
                used_seek = False

        if not used_seek:
            w, sr = sf.read(path, dtype="float32", always_2d=False)

        if w.ndim > 1:
            # Pick a random single microphone channel (e.g. 3dspeaker 8ch ARRAY)
            ch = rng.randrange(w.shape[1])
            w = w[:, ch]
        w = np.asarray(w, dtype=np.float32)
        if sr != self.sr:
            if sr <= 0:
                raise ValueError(f"Invalid sample rate {sr}")
            g = math.gcd(int(sr), int(self.sr))
            w = signal.resample_poly(w, self.sr // g, int(sr) // g).astype(np.float32, copy=False)
        if not used_seek and needs_trim:
            a_s_ms = int(self.index.active_start_ms[row_idx])
            a_e_ms = int(self.index.active_end_ms[row_idx])
            s_i = max(0, min(len(w), int(round(a_s_ms * self.sr / 1000.0))))
            e_i = max(s_i, min(len(w), int(round(a_e_ms * self.sr / 1000.0))))
            if (e_i - s_i) >= int(0.25 * self.sr):
                w = w[s_i:e_i]
        return w, offset_ms

    def _pick_retry_row(self, min_s: float, max_s: float, rng: random.Random, tried: Set[int]) -> Optional[int]:
        pool = self._valid_rows
        for b_id, lo, hi, _, _ in PAIRED_BUCKET_SPECS:
            if abs(lo - min_s) < 1e-6 and abs(hi - max_s) < 1e-6:
                pool = self._bucket_valid_rows.get(b_id, self._valid_rows)
                break
        if len(pool) == 0:
            return None
        for _ in range(8):
            r = int(pool[rng.randrange(len(pool))])
            if r not in tried:
                return r
        return int(pool[rng.randrange(len(pool))])

    def fetch_item(self, row_idx: int, min_s: float, max_s: float, pad_s: float, seed: int) -> Dict[str, object]:
        rng = random.Random(seed)
        pad_len = int(round(pad_s * self.sr))

        # Decode with up to 5 retries on valid rows so broken audio never feeds all-zeros into BN
        decode_ok = False
        wav = np.zeros(int(round(min_s * self.sr)), dtype=np.float32)
        seek_offset_ms = 0.0
        tried: Set[int] = set()
        cur_row = int(row_idx)
        for attempt in range(6):
            tried.add(cur_row)
            path = self.audio_path_col[cur_row].as_py()
            try:
                w, off_ms = self._decode_audio_row(path, cur_row, max_s=max_s, rng=rng)
                if len(w) >= int(0.25 * self.sr) and np.isfinite(w).all():
                    wav = np.ascontiguousarray(w, dtype=np.float32)
                    seek_offset_ms = off_ms
                    decode_ok = True
                    break
            except Exception:
                pass
            if attempt < 5:
                nxt = self._pick_retry_row(min_s, max_s, rng, tried)
                if nxt is None:
                    break
                cur_row = nxt

        cls_id = int(self.index.class_id[cur_row])
        tier = int(self.index.tier[cur_row])
        sub_tier = int(self.index.sub_tier[cur_row])
        rec_key = self.rec_key_col[cur_row].as_py()

        seg, dur_s, stu_s, stu_e = self._crop_from_wav_with_span(
            wav, cur_row, min_s, max_s, rng, offset_ms=seek_offset_ms
        )

        tier_scale = 1.0 if tier == 1 else (0.85 if tier == 2 else 0.70)
        sample_weight = 0.0 if not decode_ok else (0.30 if sub_tier == 33 else 1.0)

        # Dual-Anchor setup: 65% Anchor 2 (offline LOO cross-recording centroid) +
        # 35% Anchor 1 (CLEAN non-overlapping teacher crop; strong_decouple applies ONLY to student with dur_s < 2.0!)
        anchor_emb = np.zeros(192, dtype=np.float32)
        has_anchor = False
        anchor1_wav = np.zeros(int(3.0 * self.sr), dtype=np.float32)
        anchor1_len = 0
        student_strong_decouple = False
        if self.mode == "varlen_distill" and self.enable_kd and decode_ok and dur_s < 3.0:
            use_anchor2 = (self.loo_store is not None) and (rng.random() < (1.0 - self.a1_prob))
            if use_anchor2:
                vec = self.loo_store.get_loo_centroid(cls_id, rec_key)
                if vec is not None:
                    anchor_emb = vec
                    has_anchor = True
            # Anchor 1 fallback:
            # - Without LOO store: fire with probability a1_prob (0.35) ONLY for dur_s < 2.0
            #   (so Bucket 4 2.0-3.0s never enters strong_decouple or bypasses stage3_gentle_long).
            # - With LOO store: fallback on remaining 35% / single-recording speakers,
            #   gating student_strong_decouple strictly to dur_s < 2.0.
            if not has_anchor and len(wav) >= int(2.0 * self.sr):
                allow_a1 = (dur_s < 2.0 and rng.random() < self.a1_prob) if self.loo_store is None else True
                if allow_a1:
                    a1_req = int(3.0 * self.sr)
                    a1_seg = self._crop_clean_teacher_anchor(
                        wav, cur_row, (stu_s, stu_e), rng, min_s=2.0, max_s=3.0, offset_ms=seek_offset_ms
                    )
                    l1 = min(len(a1_seg), a1_req)
                    if l1 >= int(1.5 * self.sr):
                        anchor1_wav[:l1] = a1_seg[:l1]
                        anchor1_len = l1
                        student_strong_decouple = (dur_s < 2.0)

        # Apply acoustic augmentation ONLY to student view (never to teacher anchor1_wav!)
        if self.augmentor is not None and decode_ok and len(seg) > 0:
            seg = self.augmentor(
                seg,
                dur_s=dur_s,
                sub_tier=sub_tier,
                rng=rng,
                strong_decouple=student_strong_decouple,
            )

        real_len = min(len(seg), pad_len)
        padded = np.zeros(pad_len, dtype=np.float32)
        if real_len > 0:
            padded[:real_len] = seg[:real_len]

        return {
            "wav": padded,
            "length": max(real_len, int(0.25 * self.sr)),
            "label": cls_id,
            "dur_s": float(dur_s),
            "tier_scale": float(tier_scale),
            "sample_weight": float(sample_weight),
            "anchor_emb": anchor_emb,
            "has_anchor": bool(has_anchor),
            "anchor1_wav": anchor1_wav,
            "anchor1_len": int(anchor1_len),
        }
