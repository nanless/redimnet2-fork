"""Zero-copy Arrow mmap dataset & Paired-Duration 9-Bucket Sampler for E1-E4/V4 training.

Key properties:
  - Opens varlen_index.arrow via pa.memory_map() (zero-copy across DataLoader workers).
  - Applies corpus reweighting, per-speaker epoch cap (350), temperature smoothing,
    and confirmed cross-corpus duplicate exclusion.
  - V4 red-team fixes:
      * A-P0-4: _get_vad_spans uses <=32-sample tolerance (instead of exact equality) and
        also runs _trim_active_span when needs_vad_trim=True so BAAI/Samromur/CNC1/KeSpeech
        do not silently skip leading/trailing silence trimming.
      * A-P0-4: When all 5 short-waveform gate attempts fail, retries up to 2 alternate
        utterances from the same speaker; if still failing, sets sample_weight=0.0.
      * A-P1-2: Explicit configurable sub-corpus sampling quotas inside Domain 3
        (public_child: Korean <=15%, Samromur <=25%, CN+EN child >=60%) and Domain 4
        (public_cn_multi: balanced across 3DSpeaker/KeSpeech/CN-Celeb1/SeniorTalk/TidyVoiceX),
        plus long-bucket (b7/b8) domain caps to prevent thin-speaker memorization.
      * A-P1-3: Prefers non-double-tight word islands (word_flags != 3) when available.
      * A-P2-1: Downweights unverified single-recording SUB_B1 (sub_tier=31) to 0.50 and
        skips redundant additive noise when clip SNR/BGM metadata already indicates heavy noise.
  - Sequential single-open sf.read() of parent audio -> RAM slicing (eliminates FLAC seek failures).
"""

from __future__ import annotations

import inspect
import json
import math
import random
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
# V3/V4 (6 domains): 0=vox2, 1=vb2, 2=cnc2, 3=public_child, 4=public_cn_multi, 5=elementary_c1
DEFAULT_V3_DOMAIN_RATIOS: Tuple[float, ...] = (0.15, 0.30, 0.12, 0.18, 0.15, 0.10)

# A-P1-2: Explicit sub-corpus sampling quotas inside Domain 3 (public_child) and Domain 4 (public_cn_multi).
# dataset_id mapping (build_v3_unified_index.py):
#   Domain 3 (public_child):
#     10 = baai_child_mandarin (CN child)  -> 30%
#     11 = king_asr_en_kid     (EN child)  -> 26%
#     12 = speechocean762      (EN child)  ->  6%   [CN+EN children = 62% >= 60%]
#     13 = child207m_korean    (KO MTFAA)  -> 14%   [<= 15%]
#     14 = samromur_children   (IS child)  -> 24%   [<= 25%]
#   Domain 4 (public_cn_multi):
#     15 = 3dspeaker                       -> 26%
#     16 = kespeech                        -> 26%
#     17 = cnceleb1_dev                    -> 22%
#     18 = tidyvoicex_train                -> 12%
#     19 = seniortalk                      -> 13%
#     12 = speechocean762 (adult)          ->  1%
DEFAULT_V4_SUBCORPUS_QUOTAS: Dict[int, Dict[int, float]] = {
    3: {10: 0.30, 11: 0.26, 12: 0.06, 13: 0.14, 14: 0.24},
    4: {15: 0.26, 16: 0.26, 17: 0.22, 18: 0.12, 19: 0.13, 12: 0.01},
}

# A-P1-2: Cap thin-speaker short-utterance domains in long buckets b7 (6-8s) & b8 (8-10s)
# to avoid 778-speaker (Dom 3) / 877-speaker (Dom 5) memorization.
DEFAULT_LONG_BUCKET_DOMAIN_CAPS: Dict[int, Dict[int, float]] = {
    7: {3: 0.06, 5: 0.05},
    8: {3: 0.04, 5: 0.04},
}


def _hash_rec_key(class_id: int, rec_key: str) -> np.uint64:
    import hashlib
    h = hashlib.blake2b(f"{class_id}|{rec_key}".encode("utf-8"), digest_size=8).digest()
    return np.frombuffer(h, dtype=np.uint64)[0]


def _allocate_counts(total: int, weights: Sequence[Tuple[int, float]]) -> List[Tuple[int, int]]:
    """Largest-remainder integer allocation summing to `total`."""
    if total <= 0 or not weights:
        return []
    tot_w = sum(max(0.0, float(w)) for _, w in weights)
    if tot_w <= 0.0:
        return []
    raw = [(k, total * max(0.0, float(w)) / tot_w) for k, w in weights]
    floors = [(k, int(math.floor(v)), v - math.floor(v)) for k, v in raw]
    rem = total - sum(c for _, c, _ in floors)
    order = sorted(range(len(floors)), key=lambda i: floors[i][2], reverse=True)
    counts = [c for _, c, _ in floors]
    for i in range(rem):
        counts[order[i % len(order)]] += 1
    return [(floors[i][0], counts[i]) for i in range(len(floors)) if counts[i] > 0]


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


def load_excluded_dup_classes(
    centroid_dir: Optional[Path],
    index_dir: Optional[Path] = None,
    extra_dirs: Optional[Sequence[Optional[Path]]] = None,
) -> Set[int]:
    out: Set[int] = set()
    candidates = []
    if index_dir is not None:
        candidates.append(index_dir / "excluded_dup_classes_v4.json")
        candidates.append(index_dir / "excluded_dup_classes.json")
    if centroid_dir is not None:
        candidates.append(centroid_dir / "confirmed_duplicate_vb2_classes.json")
        candidates.append(centroid_dir / "excluded_dup_classes.json")
    for d in (extra_dirs or []):
        if d is not None:
            dp = Path(d)
            candidates.append(dp / "excluded_dup_classes_v4.json")
            candidates.append(dp / "excluded_dup_classes_v4_v32space.json")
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
        excluded_rows: Optional[Sequence[int]] = None,
        v4_clean_dir: Optional[Path] = None,
        v4_prep_dir: Optional[Path] = None,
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
        self.snr_db = (
            self.table["snr_db"].to_numpy(zero_copy_only=False)
            if "snr_db" in col_names
            else None
        )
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

        # Build valid row mask
        excl = excluded_classes or set()
        valid = np.ones(self.n_rows, dtype=bool)
        if not allow_singing_b2:
            valid &= (self.sub_tier != 32)
        if not allow_gray_b3:
            valid &= (self.sub_tier != 33)
        if excl:
            excl_arr = np.fromiter(excl, dtype=self.class_id.dtype)
            valid &= ~np.isin(self.class_id, excl_arr)
        if excluded_rows is not None and len(excluded_rows) > 0:
            ex_r = np.asarray(list(excluded_rows), dtype=np.int64)
            ex_r = ex_r[(ex_r >= 0) & (ex_r < self.n_rows)]
            if ex_r.size > 0:
                valid[ex_r] = False

        # V4 clean metadata overlays (zero audio/Arrow duplication)
        self.no_word_island_mask: Optional[np.ndarray] = None
        self.vad_override_ms: Dict[int, Tuple[List[int], List[int]]] = {}
        self.dom34_vad_pos: Optional[np.ndarray] = None
        self.dom34_vad_s_col = None
        self.dom34_vad_e_col = None
        self.v4_overlay_stats: Dict[str, int] = {}

        if v4_clean_dir is not None:
            cdir = Path(v4_clean_dir)
            dup_npy = cdir / "dup_pcm_excluded_rows_v4.npy"
            if dup_npy.exists():
                dr = np.load(dup_npy).astype(np.int64)
                dr = dr[(dr >= 0) & (dr < self.n_rows)]
                valid[dr] = False
                self.v4_overlay_stats["dup_pcm_excluded"] = int(dr.size)

            hall_npy = cdir / "asr_hallucination_rows_v4.npy"
            if hall_npy.exists():
                hr = np.load(hall_npy).astype(np.int64)
                hr = hr[(hr >= 0) & (hr < self.n_rows)]
                mask_h = np.zeros(self.n_rows, dtype=bool)
                mask_h[hr] = True
                self.no_word_island_mask = mask_h
                self.v4_overlay_stats["asr_hallucination_masked"] = int(hr.size)

            elem_pq = cdir / "elem_c1_purified_v4.parquet"
            if elem_pq.exists() and int(np.sum(self.domain_id == 5)) > 0:
                import pyarrow.parquet as pq
                etbl = pq.read_table(elem_pq, columns=["audio_path", "v4_vad_intervals_json"])
                p_to_vad: Dict[str, Tuple[List[int], List[int]]] = {}
                epaths = etbl["audio_path"].to_pylist()
                evads = etbl["v4_vad_intervals_json"].to_pylist()
                for ep, vj in zip(epaths, evads):
                    if not ep:
                        continue
                    vs: List[int] = []
                    ve: List[int] = []
                    if vj:
                        try:
                            segs = json.loads(vj)
                            for seg in segs:
                                if len(seg) >= 2 and float(seg[1]) > float(seg[0]):
                                    vs.append(int(round(float(seg[0]) * 1000.0)))
                                    ve.append(int(round(float(seg[1]) * 1000.0)))
                        except Exception:
                            pass
                    p_to_vad[str(ep)] = (vs, ve)
                dom5_rows = np.flatnonzero(self.domain_id == 5)
                ap_col = self.table["audio_path"]
                kept_d5 = 0
                drop_d5 = 0
                for r in dom5_rows.tolist():
                    ap = ap_col[r].as_py()
                    if ap in p_to_vad:
                        vs, ve = p_to_vad[ap]
                        if vs:
                            self.vad_override_ms[r] = (vs, ve)
                        kept_d5 += 1
                    else:
                        valid[r] = False
                        drop_d5 += 1
                self.v4_overlay_stats["elem_c1_kept"] = kept_d5
                self.v4_overlay_stats["elem_c1_dropped"] = drop_d5

        if v4_prep_dir is not None:
            pdir = Path(v4_prep_dir)
            vad_pq = pdir / "dom34_fireredvad_v4.parquet"
            if vad_pq.exists():
                import pyarrow.parquet as pq
                vtbl = pq.read_table(vad_pq)
                r_idx = vtbl["row_idx"].to_numpy(zero_copy_only=False).astype(np.int64)
                sp_ms = vtbl["vad_speech_ms"].to_numpy(zero_copy_only=False)
                rms_v = vtbl["rms_db"].to_numpy(zero_copy_only=False)
                snr_v = vtbl["snr_db"].to_numpy(zero_copy_only=False)
                in_rng = (r_idx >= 0) & (r_idx < self.n_rows)
                pos = np.full(self.n_rows, -1, dtype=np.int32)
                valid_i = np.flatnonzero(in_rng)
                pos[r_idx[valid_i]] = valid_i.astype(np.int32)
                self.dom34_vad_pos = pos
                self.dom34_vad_s_col = vtbl["vad_starts_ms"]
                self.dom34_vad_e_col = vtbl["vad_ends_ms"]
                # Update rms_db and snr_db with measured real values
                rms_copy = np.array(self.rms_db, dtype=np.float32, copy=True)
                rms_copy[r_idx[valid_i]] = rms_v[valid_i]
                self.rms_db = rms_copy
                if self.snr_db is None:
                    snr_copy = np.full(self.n_rows, np.nan, dtype=np.float32)
                else:
                    snr_copy = np.array(self.snr_db, dtype=np.float32, copy=True)
                snr_copy[r_idx[valid_i]] = snr_v[valid_i]
                self.snr_db = snr_copy
                too_short = valid_i[sp_ms[valid_i] < 250]
                if too_short.size > 0:
                    valid[r_idx[too_short]] = False
                self.v4_overlay_stats["dom34_fireredvad_loaded"] = int(valid_i.size)
                self.v4_overlay_stats["dom34_empty_dropped"] = int(too_short.size)

        self.valid_mask = valid

    def pick_same_speaker_row(
        self,
        cls_id: int,
        cur_row: int,
        bucket_id: Optional[int],
        rng: random.Random,
        tried: Set[int],
    ) -> Optional[int]:
        """Find another valid row for the same speaker using O(1) local window scan first (0 extra RAM)."""
        b_flag = (1 << int(bucket_id)) if bucket_id is not None else None
        lo = max(0, int(cur_row) - 512)
        hi = min(self.n_rows, int(cur_row) + 513)
        local_cls = self.class_id[lo:hi]
        local_valid = self.valid_mask[lo:hi] & (local_cls == cls_id)

        cands: np.ndarray
        if b_flag is not None:
            local_b = local_valid & ((self.bucket_mask[lo:hi] & b_flag) != 0)
            cands = np.flatnonzero(local_b) + lo
            if cands.size <= 1:
                cands = np.flatnonzero(local_valid) + lo
        else:
            cands = np.flatnonzero(local_valid) + lo

        avail = [int(r) for r in cands if int(r) not in tried]
        if avail:
            return rng.choice(avail)

        # Fallback full scan for smaller/scattered indices (e.g. unit tests)
        if self.n_rows <= 500_000:
            m = self.valid_mask & (self.class_id == cls_id)
            if b_flag is not None:
                mb = m & ((self.bucket_mask & b_flag) != 0)
                c2 = np.flatnonzero(mb)
                if c2.size == 0:
                    c2 = np.flatnonzero(m)
            else:
                c2 = np.flatnonzero(m)
            avail2 = [int(r) for r in c2 if int(r) not in tried]
            if avail2:
                return rng.choice(avail2)
        return None

    def _normalize_domain_ratios(
        self,
        target_ratios: Optional[Union[Sequence[float], Dict[int, float]]],
        bucket_id: Optional[int] = None,
        long_bucket_domain_caps: Optional[Dict[int, Dict[int, float]]] = None,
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
        normed = [(dom_id, w / total_w) for dom_id, w in active]

        # Apply optional long-bucket domain caps (e.g. b7/b8 cap Dom 3 & Dom 5 to prevent 778-spk memorization)
        if bucket_id is not None and long_bucket_domain_caps and int(bucket_id) in long_bucket_domain_caps:
            caps = long_bucket_domain_caps[int(bucket_id)]
            capped_w: Dict[int, float] = {}
            uncapped: List[Tuple[int, float]] = []
            excess = 0.0
            for dom_id, w in normed:
                if dom_id in caps and w > caps[dom_id]:
                    capped_w[dom_id] = float(caps[dom_id])
                    excess += w - float(caps[dom_id])
                else:
                    uncapped.append((dom_id, w))
            if excess > 0.0 and uncapped:
                uncapped_sum = sum(w for _, w in uncapped)
                if uncapped_sum > 0.0:
                    rebalanced: List[Tuple[int, float]] = []
                    for dom_id, w in normed:
                        if dom_id in capped_w:
                            rebalanced.append((dom_id, capped_w[dom_id]))
                        else:
                            rebalanced.append((dom_id, w + excess * (w / uncapped_sum)))
                    normed = rebalanced

        return normed

    def _sample_rows_speaker_balanced(
        self,
        ds_rows: np.ndarray,
        n_target: int,
        max_utts_per_spk: int,
        spk_temp_alpha: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if len(ds_rows) == 0 or n_target <= 0:
            return np.zeros(0, dtype=np.int64)
        c_ds = self.class_id[ds_rows]
        order = np.argsort(c_ds, kind="mergesort")
        sorted_rows = ds_rows[order]
        sorted_c = c_ds[order]
        uniq_c, starts, counts = np.unique(sorted_c, return_index=True, return_counts=True)
        eff_counts = np.minimum(counts, max_utts_per_spk).astype(np.float64)
        spk_weights = np.power(eff_counts, spk_temp_alpha)
        spk_probs = spk_weights / spk_weights.sum()
        chosen_spk_idx = rng.choice(len(uniq_c), size=n_target, replace=True, p=spk_probs)
        offsets = (rng.random(n_target) * counts[chosen_spk_idx]).astype(np.int64)
        return sorted_rows[starts[chosen_spk_idx] + offsets]

    def build_reweighted_pool(
        self,
        epoch_seed: int,
        target_ratios: Optional[Union[Sequence[float], Dict[int, float]]] = None,
        max_utts_per_spk: int = 350,
        spk_temp_alpha: float = 0.65,
        total_samples_per_epoch: int = 2_000_000,
        bucket_id: Optional[int] = None,
        subcorpus_quotas: Optional[Dict[int, Dict[int, float]]] = DEFAULT_V4_SUBCORPUS_QUOTAS,
        long_bucket_domain_caps: Optional[Dict[int, Dict[int, float]]] = DEFAULT_LONG_BUCKET_DOMAIN_CAPS,
        min_spks_for_full_subcorpus_quota: int = 50,
    ) -> np.ndarray:
        """Sample row indices honoring domain ratios, sub-corpus quotas (Dom 3/4), long-bucket caps,
        speaker cap, and temperature smoothing.

        When ``bucket_id`` is provided, restricts each domain to rows eligible for that
        bucket (falling back to all valid rows of that domain only if empty).
        """
        rng = np.random.default_rng(epoch_seed)
        selected_parts = []
        b_flag = (1 << int(bucket_id)) if bucket_id is not None else None
        norm_ratios = self._normalize_domain_ratios(
            target_ratios,
            bucket_id=bucket_id,
            long_bucket_domain_caps=long_bucket_domain_caps,
        )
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

            # A-P1-2: Apply explicit sub-corpus sampling quotas inside Domain 3 / Domain 4
            dom_quotas = (subcorpus_quotas or {}).get(dom_id)
            if dom_quotas:
                sub_ids = self.dataset_id[ds_rows]
                uniq_subs = np.unique(sub_ids)
                if len(uniq_subs) >= 2:
                    sub_rows_map: Dict[int, np.ndarray] = {}
                    sub_spk_counts: Dict[int, int] = {}
                    for sid in uniq_subs.tolist():
                        sr_rows = ds_rows[sub_ids == sid]
                        sub_rows_map[int(sid)] = sr_rows
                        sub_spk_counts[int(sid)] = int(len(np.unique(self.class_id[sr_rows])))

                    has_rich_sub = any(c >= min_spks_for_full_subcorpus_quota for c in sub_spk_counts.values())
                    is_long_bucket = (bucket_id is not None and int(bucket_id) >= 7)
                    weighted_subs: List[Tuple[int, float]] = []
                    for sid in sorted(sub_rows_map.keys()):
                        base_q = float(dom_quotas.get(sid, 0.05))
                        if base_q <= 0.0:
                            continue
                        # In long buckets b7/b8, taper sub-corpora with very few eligible speakers
                        if is_long_bucket and has_rich_sub and sub_spk_counts[sid] < min_spks_for_full_subcorpus_quota:
                            base_q *= sub_spk_counts[sid] / float(max(1, min_spks_for_full_subcorpus_quota))
                        weighted_subs.append((sid, base_q))

                    allocs = _allocate_counts(n_target, weighted_subs)
                    if allocs:
                        for sid, n_sub in allocs:
                            part = self._sample_rows_speaker_balanced(
                                sub_rows_map[sid], n_sub, max_utts_per_spk, spk_temp_alpha, rng
                            )
                            if len(part) > 0:
                                selected_parts.append(part)
                        continue

            chosen_rows = self._sample_rows_speaker_balanced(
                ds_rows, n_target, max_utts_per_spk, spk_temp_alpha, rng
            )
            if len(chosen_rows) > 0:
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
        subcorpus_quotas: Optional[Dict[int, Dict[int, float]]] = DEFAULT_V4_SUBCORPUS_QUOTAS,
        long_bucket_domain_caps: Optional[Dict[int, Dict[int, float]]] = DEFAULT_LONG_BUCKET_DOMAIN_CAPS,
    ) -> Dict[int, np.ndarray]:
        """Build per-bucket corpus-stratified row pools so short & long buckets keep balanced ratios."""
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
                subcorpus_quotas=subcorpus_quotas,
                long_bucket_domain_caps=long_bucket_domain_caps,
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
                        subcorpus_quotas=subcorpus_quotas,
                        long_bucket_domain_caps=None,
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
        short_gate_same_spk_retries: int = 2,
        heavy_noise_snr_threshold_db: float = 10.0,
    ):
        self.index = index
        self.mode = mode
        self.augmentor = augmentor
        self.loo_store = loo_store
        self.sr = sr
        self.enable_kd = bool(enable_kd)
        self.a1_prob = float(a1_prob)
        self.short_gate_same_spk_retries = int(max(0, short_gate_same_spk_retries))
        self.heavy_noise_snr_threshold_db = float(heavy_noise_snr_threshold_db)

        self._aug_supports_skip_noise = False
        if self.augmentor is not None:
            try:
                sig = inspect.signature(self.augmentor.__call__)
                self._aug_supports_skip_noise = "skip_noise" in sig.parameters
            except Exception:
                self._aug_supports_skip_noise = False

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
        if row_idx in self.index.vad_override_ms:
            vad_s, vad_e = self.index.vad_override_ms[row_idx]
        elif self.index.dom34_vad_pos is not None and int(self.index.dom34_vad_pos[row_idx]) >= 0:
            vp = int(self.index.dom34_vad_pos[row_idx])
            vad_s = self.index.dom34_vad_s_col[vp].as_py() or []
            vad_e = self.index.dom34_vad_e_col[vp].as_py() or []
        else:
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

        # A-P0-4 fix: use <=32-sample tolerance (not exact equality) so millisecond rounding
        # differences of 1-8 samples in BAAI/Samromur/CN-Celeb1/KeSpeech never skip trimming;
        # also trigger trimming whenever needs_vad_trim=True.
        is_single_full_span = (
            len(spans) == 1
            and abs(spans[0][0]) <= 32
            and abs(spans[0][1] - wav_len) <= 32
        )
        needs_trim = bool(
            self.index.needs_vad_trim is not None and self.index.needs_vad_trim[row_idx]
        )
        if wav is not None and (is_single_full_span or needs_trim) and wav_len > int(0.8 * sr):
            t_s, t_e = _trim_active_span(wav, sr)
            if is_single_full_span:
                spans = [(t_s, t_e)]
            else:
                refined = [(max(s, t_s), min(e, t_e)) for s, e in spans if min(e, t_e) > max(s, t_s)]
                spans = refined if refined else [(t_s, t_e)]
        return spans

    def _crop_from_wav_with_span_and_gate(
        self,
        wav: np.ndarray,
        row_idx: int,
        min_s: float,
        max_s: float,
        rng: random.Random,
        offset_ms: float = 0.0,
    ) -> Tuple[np.ndarray, float, int, int, bool]:
        """Crop a clean segment in [min_s, max_s], returning (seg, dur_s, start_idx, end_idx, gate_passed)."""
        sr = self.sr
        clip_rms_db = float(self.index.rms_db[row_idx])
        if (not math.isfinite(clip_rms_db) or abs(clip_rms_db + 24.0) < 1e-3) and len(wav) > 0:
            clip_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(wav * wav))) + 1e-6)

        # View 1: 1-N complete word/char islands when target bucket <= 2.0s (55% prob if available)
        allow_wi = self.index.no_word_island_mask is None or not bool(self.index.no_word_island_mask[row_idx])
        if allow_wi and self.mode != "fixed5s" and max_s <= 2.0 and rng.random() < 0.55:
            ws = self.w_s_col[row_idx].as_py() or []
            we = self.w_e_col[row_idx].as_py() or []
            wf = self.w_f_col[row_idx].as_py() or []
            cand_clean = []
            cand_tight = []
            for k in range(len(ws)):
                if (
                    min_s <= ((we[k] - ws[k]) / 1000.0) <= max_s
                    and (ws[k] >= offset_ms)
                    and (int(round((we[k] - offset_ms) * sr / 1000.0)) <= len(wav))
                ):
                    fl = int(wf[k]) if k < len(wf) else 0
                    # A-P1-3: prefer non-double-tight islands (flags != 3) before falling back to tight
                    if fl != 3:
                        cand_clean.append(k)
                    else:
                        cand_tight.append(k)
            rng.shuffle(cand_clean)
            rng.shuffle(cand_tight)
            cand = cand_clean + cand_tight
            if cand:
                for k in cand[:3]:
                    s_i = max(0, int(round((ws[k] - offset_ms) * sr / 1000.0)))
                    e_i = min(len(wav), int(round((we[k] - offset_ms) * sr / 1000.0)))
                    seg = wav[s_i:e_i]
                    if pass_short_waveform_gate(seg, clip_rms_db, sr=sr):
                        fl = int(wf[k]) if k < len(wf) else 0
                        seg = apply_hann_edge_fade(seg, bool(fl & 1), bool(fl & 2), sr=sr)
                        return seg, len(seg) / float(sr), s_i, e_i, True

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
                    return cand_seg, len(cand_seg) / float(sr), c_s, c_e, True
                cand_rms = float(np.sqrt(np.mean(cand_seg * cand_seg) + 1e-12)) if len(cand_seg) > 0 else 0.0
                if cand_rms > best_rms:
                    best_rms = cand_rms
                    best_tuple = (cand_seg, c_s, c_e, tight_l, tight_r)
            seg, c_s, c_e, tight_l, tight_r = best_tuple
            seg = apply_hann_edge_fade(seg, tight_l, tight_r, sr=sr)
            return seg, len(seg) / float(sr), c_s, c_e, False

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
        return seg, len(seg) / float(sr), c_s, c_e, True

    def _crop_from_wav_with_span(
        self,
        wav: np.ndarray,
        row_idx: int,
        min_s: float,
        max_s: float,
        rng: random.Random,
        offset_ms: float = 0.0,
    ) -> Tuple[np.ndarray, float, int, int]:
        seg, dur_s, s_i, e_i, _ = self._crop_from_wav_with_span_and_gate(
            wav, row_idx, min_s, max_s, rng, offset_ms=offset_ms
        )
        return seg, dur_s, s_i, e_i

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

    def _infer_bucket_id(self, min_s: float, max_s: float) -> Optional[int]:
        for b_id, lo, hi, _, _ in PAIRED_BUCKET_SPECS:
            if abs(lo - min_s) < 1e-6 and abs(hi - max_s) < 1e-6:
                return b_id
        return None

    def _pick_retry_row(self, min_s: float, max_s: float, rng: random.Random, tried: Set[int]) -> Optional[int]:
        b_id = self._infer_bucket_id(min_s, max_s)
        pool = self._bucket_valid_rows.get(b_id, self._valid_rows) if b_id is not None else self._valid_rows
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
        b_id = self._infer_bucket_id(min_s, max_s)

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
        seg, dur_s, stu_s, stu_e, gate_passed = self._crop_from_wav_with_span_and_gate(
            wav, cur_row, min_s, max_s, rng, offset_ms=seek_offset_ms
        )

        # A-P0-4 fix: if all 5 short-waveform gate attempts fail, retry up to 2 alternate
        # utterances from the SAME speaker; if still failing, mask sample_weight to 0.0!
        if decode_ok and not gate_passed and self.short_gate_same_spk_retries > 0:
            tried_gate: Set[int] = {cur_row}
            for _ in range(self.short_gate_same_spk_retries):
                alt_row = self.index.pick_same_speaker_row(
                    cls_id=cls_id,
                    cur_row=cur_row,
                    bucket_id=b_id,
                    rng=rng,
                    tried=tried_gate,
                )
                if alt_row is None:
                    break
                tried_gate.add(alt_row)
                alt_path = self.audio_path_col[alt_row].as_py()
                try:
                    alt_w, alt_off = self._decode_audio_row(alt_path, alt_row, max_s=max_s, rng=rng)
                    if len(alt_w) >= int(0.25 * self.sr) and np.isfinite(alt_w).all():
                        alt_w = np.ascontiguousarray(alt_w, dtype=np.float32)
                        a_seg, a_dur, a_s, a_e, a_ok = self._crop_from_wav_with_span_and_gate(
                            alt_w, alt_row, min_s, max_s, rng, offset_ms=alt_off
                        )
                        if a_ok:
                            cur_row = alt_row
                            wav = alt_w
                            seek_offset_ms = alt_off
                            seg, dur_s, stu_s, stu_e, gate_passed = a_seg, a_dur, a_s, a_e, True
                            break
                except Exception:
                    continue

        tier = int(self.index.tier[cur_row])
        sub_tier = int(self.index.sub_tier[cur_row])
        rec_key = self.rec_key_col[cur_row].as_py()

        tier_scale = 1.0 if tier == 1 else (0.85 if tier == 2 else 0.70)
        # A-P0-4 + A-P2-1: mask out decode/gate failures (0.0); downweight SUB_B1 (0.50) & SUB_B3 (0.30)
        if not decode_ok or not gate_passed:
            sample_weight = 0.0
        elif sub_tier == 33:
            sample_weight = 0.30
        elif sub_tier == 31:
            sample_weight = 0.50
        else:
            sample_weight = 1.0

        # Dual-Anchor setup: 65% Anchor 2 (offline LOO cross-recording centroid) +
        # 35% Anchor 1 (CLEAN non-overlapping teacher crop; strong_decouple applies ONLY to student with dur_s < 2.0!)
        anchor_emb = np.zeros(192, dtype=np.float32)
        has_anchor = False
        anchor1_wav = np.zeros(int(3.0 * self.sr), dtype=np.float32)
        anchor1_len = 0
        student_strong_decouple = False
        if self.mode == "varlen_distill" and self.enable_kd and decode_ok and gate_passed and dur_s < 3.0:
            use_anchor2 = (self.loo_store is not None) and (rng.random() < (1.0 - self.a1_prob))
            if use_anchor2:
                vec = self.loo_store.get_loo_centroid(cls_id, rec_key)
                if vec is not None:
                    anchor_emb = vec
                    has_anchor = True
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

        # A-P2-1: skip redundant noise augmentation if metadata already indicates heavy noise / low SNR
        skip_noise = (sub_tier == 24)
        if not skip_noise and self.index.snr_db is not None:
            clip_snr = float(self.index.snr_db[cur_row])
            if math.isfinite(clip_snr) and clip_snr < self.heavy_noise_snr_threshold_db:
                skip_noise = True

        # Apply acoustic augmentation ONLY to student view (never to teacher anchor1_wav!)
        if self.augmentor is not None and decode_ok and len(seg) > 0:
            if self._aug_supports_skip_noise:
                seg = self.augmentor(
                    seg,
                    dur_s=dur_s,
                    sub_tier=sub_tier,
                    rng=rng,
                    strong_decouple=student_strong_decouple,
                    skip_noise=skip_noise,
                )
            else:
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
