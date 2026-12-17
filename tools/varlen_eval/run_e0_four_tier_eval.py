#!/usr/bin/env python3
"""Unified 8-GPU DDP True Variable-Length 5-Tier Voiceprint Evaluator for ReDimNet2 B6.

Evaluates one or more checkpoints across:
  - Tier 1: Official Full-Length (Vox1-O, Vox1-E, Vox1-H, Vox1-B, VOICES, CN-Celeb.E,
            3D-Speaker cross-device/dialect/distance, plus KeSpeech_SV eval_combined &
            eval_subdialect-mandarin)
  - Tier 2: Full 9-Point Variable-Length Matrix ({0.25, 0.35, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, Full}s)
            with strict >= 0.90*target eligibility for >= 5.0s, across onset, sustained, and
            natural pause-bounded vad_phrase crops on Vox1-E, CN-Celeb.E, and 3D-Speaker
  - Tier 3: Child & Mandarin Variable-Length ({0.25..8.0, Full}s) on BAAI-ChildMandarin (dev+test),
            King-ASR-EN-Kid, speechocean762/test, and zero-leak Samromur_Child (dev+test ONLY)
  - Tier 4: Production 50-kids online enrollment (Full & Short 1.0s/2.0s enroll -> VarLen test)
            + ONNX dynamic-length parity at {0.25, 0.35, 0.5, 1, 3, 8, 16}s
  - Tier 5: Real Classroom & Robustness Suite:
            * 9.13 real classroom (student pass rate, parent/echo reject rate, AUC/EER)
            * 9.28 real classroom (natural active-duration binned incl. <0.5s, raw vs trim65,
              plus 22 insufficient_speech & 13 reject_correct rescue)
            * 50kids Classroom Stress Slice (50% digital-zero RTC pad at -65 dBFS, -15 dB whisper,
              and 16.0s concatenated long-clip consistency vs Full)
            * Optional --calibrator <.npz> (auto-evaluating both raw cosine AND ShrinkZCA)
  - Cross-Tier Production VarLen Analytics:
            * Pooled Mixed-Length Single-Threshold Scoring (score_pooled_varlen) on all 8 datasets
            * All 4 Pairing Topologies: Full x VarLen, Short_Enroll (1s/2s) x VarLen,
              Symmetric d x d, and Continuous Random VarLen x Random VarLen
            * Natural Active-Duration Binned Scoring (zero artificial chopping) on 50kids,
              BAAI_Child, and Samromur_Child

All frozen trial manifests & result JSON files are saved under --out-dir.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import Dataset
import yaml

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve

from redimnet2.redimnet2 import ReDimNet2Wrap
from scripts.eval_vox1_checkpoints import eer_percent, resolve_protocol
from scripts.eval_ood_checkpoints import load_cnceleb, load_voices, load_vox1b
from tools.varlen_eval.varlen_benchmark_suite import (
    KESPEECH_ROOT,
    LONG_ELIGIBILITY_MIN_RATIO,
    LONG_ELIGIBILITY_THRESHOLD_SEC,
    NF_0913_ROOT,
    NF_0928_ROOT,
    SAMROMUR_ROOT,
    SHORT_ENROLL_DURATIONS,
    SYMMETRIC_DURATIONS,
    THREED_VARLEN_DURATIONS,
    VARLEN_9PT_DURATIONS,
    ShrinkZCACalibrator,
    apply_rtc_zero_pad_50pct,
    apply_whisper_attenuation,
    assert_stress_transform_not_noop,
    partition_50kids_trials,
    build_concatenated_long_clips,
    compute_scores_for_trials,
    crop_vad_phrase,
    evaluate_nf_0913_classroom,
    evaluate_nf_0928_classroom,
    filter_eligible_trials,
    load_kespeech_sv_protocol,
    load_nf_0913_classroom,
    load_nf_0928_classroom,
    load_samromur_child_devtest,
    probe_active_durations,
    probe_audio_durations,
    sample_continuous_varlen_durations,
    score_cartesian_enroll_test,
    score_natural_duration_bins,
    score_pooled_varlen,
    trim_silence_65db,
)

DATA_ROOT = Path("/root/group-shared/voiceprint/data/speech/speaker_verification")
VOX1_ROOT = DATA_ROOT / "voxceleb1"
VOICES_ROOT = DATA_ROOT / "voices"
CNCELEB_ROOT = DATA_ROOT / "cnceleb"
THREED_ROOT = DATA_ROOT / "3dspeaker"
BAAI_CHILD_ROOT = DATA_ROOT / "BAAI-ChildMandarin41.25H"
KING_KID_ROOT = DATA_ROOT / "King-ASR-EN-Kid"
SPEECHOCEAN_ROOT = DATA_ROOT / "speechocean762"
ONLINE_50KIDS_ROOT = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_verification/online_data_20250530_50kids/downloaded_audio"
)

DEFAULT_CKPTS = {
    "official_b6_lm": "/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/official_b6_lm.pt",
    "ptn_115": "/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/ptn_115.pt",
    "lm_1": "/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/lm_1.pt",
}
DEFAULT_CFG = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/checkpoints/lm_config.yaml")


def load_b6_any_checkpoint(ckpt_path: Path, cfg_path: Path, device: torch.device) -> ReDimNet2Wrap:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model_config"), dict):
        model = ReDimNet2Wrap(**ckpt["model_config"])
    else:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        model = ReDimNet2Wrap(**cfg["model_args"])
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        raw = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        raw = ckpt["model"]
    else:
        raw = ckpt
    if any(k.startswith("backbone.backbone.") for k in raw):
        sd = {k[len("backbone."):]: v for k, v in raw.items() if k.startswith("backbone.")}
    else:
        sd = {k: v for k, v in raw.items() if not k.startswith("projection.")}
    res = model.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys, f"Key mismatch: {res}"
    return model.eval().to(device)


def energy_onset_crop(wav: np.ndarray, crop_sec: Optional[float], sr: int = 16000) -> np.ndarray:
    """Speech-onset-aligned contiguous crop avoiding leading silence."""
    if crop_sec is None:
        return wav
    n_req = int(round(crop_sec * sr))
    if len(wav) <= n_req:
        return wav
    hop = 160
    win = 400
    n_frm = max(1, (len(wav) - win) // hop + 1)
    idx = np.arange(0, n_frm * hop, hop)
    pad_w = np.pad(wav, (0, max(0, idx[-1] + win - len(wav))))
    frames = np.lib.stride_tricks.sliding_window_view(pad_w, win)[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    thresh = max(1e-4, 0.15 * float(np.percentile(rms, 95)))
    active = np.where(rms >= thresh)[0]
    start = int(active[0]) * hop if len(active) > 0 else 0
    if start + n_req > len(wav):
        start = max(0, len(wav) - n_req)
    return wav[start : start + n_req]


def sustained_energy_crop(
    wav: np.ndarray,
    crop_sec: Optional[float],
    sr: int = 16000,
    sustain_frames: int = 10,
) -> np.ndarray:
    """Sustained-energy speech crop resistant to single-frame clicks/impulses."""
    if crop_sec is None:
        return wav
    n_req = int(round(crop_sec * sr))
    if len(wav) <= n_req:
        return wav
    hop = 160
    win = 400
    n_frm = max(1, (len(wav) - win) // hop + 1)
    idx = np.arange(0, n_frm * hop, hop)
    pad_w = np.pad(wav, (0, max(0, idx[-1] + win - len(wav))))
    frames = np.lib.stride_tricks.sliding_window_view(pad_w, win)[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    thresh = max(1e-4, 0.15 * float(np.percentile(rms, 95)))
    active = (rms >= thresh).astype(np.float32)

    k = min(max(1, int(sustain_frames)), n_frm)
    cs = np.cumsum(np.insert(active, 0, 0.0))
    win_frac = (cs[k:] - cs[:-k]) / float(k)
    sustained = np.where(win_frac >= 0.80)[0]
    if len(sustained) > 0:
        start = int(sustained[0]) * hop
    else:
        n_req_frm = max(1, min(n_frm, n_req // hop))
        e_cs = np.cumsum(np.insert(rms * rms, 0, 0.0))
        win_e = e_cs[n_req_frm:] - e_cs[:-n_req_frm]
        start = int(np.argmax(win_e)) * hop if len(win_e) > 0 else 0

    if start + n_req > len(wav):
        start = max(0, len(wav) - n_req)
    return wav[start : start + n_req]


def _apply_crop_mode(
    key: str,
    wav: np.ndarray,
    sr: int,
    crop_mode: str,
    crop_sec: Optional[float],
) -> np.ndarray:
    if crop_mode == "sustained":
        out = sustained_energy_crop(wav, crop_sec, sr=sr)
    elif crop_mode == "vad_phrase":
        out = crop_vad_phrase(wav, crop_sec, sr=sr)
    elif crop_mode == "trim65":
        out = trim_silence_65db(wav, sr=sr)
    elif crop_mode == "rtc_zero_pad_50pct":
        seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "big")
        out = apply_rtc_zero_pad_50pct(wav, sr=sr, seed=seed)
    elif crop_mode == "whisper_minus15db":
        seed = int.from_bytes(hashlib.sha256(f"whisper:{key}".encode("utf-8")).digest()[:4], "big")
        out = apply_whisper_attenuation(wav, gain_db=-15.0, sr=sr, seed=seed)
    else:
        out = energy_onset_crop(wav, crop_sec, sr=sr)
    arr = np.ascontiguousarray(out, dtype=np.float32)
    if len(arr) < 400:
        arr = np.pad(arr, (0, 400 - len(arr)))
    return arr


class EvalWavDataset(Dataset):
    def __init__(
        self,
        items: List[Tuple[str, Path]],
        crop_sec: Optional[float] = None,
        sr: int = 16000,
        crop_mode: str = "onset",
        per_key_crop_sec: Optional[Dict[str, float]] = None,
    ):
        self.items = items
        self.crop_sec = crop_sec
        self.sr = sr
        self.crop_mode = crop_mode
        self.per_key_crop_sec = per_key_crop_sec

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        key, path = self.items[i]
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        c_sec = self.per_key_crop_sec.get(key, self.crop_sec) if self.per_key_crop_sec is not None else self.crop_sec
        return key, _apply_crop_mode(key, wav, int(sr), self.crop_mode, c_sec)


def _infer_wavs_batched(
    model: ReDimNet2Wrap,
    wav_items: Sequence[Tuple[str, np.ndarray]],
    device: torch.device,
    max_batch_exact: int = 64,
    max_batch_masked: int = 32,
    max_samples_per_batch: int = 16000 * 96,
    long_cutoff: int = 16000 * 16,
) -> Dict[str, np.ndarray]:
    """High-throughput FP32 extraction using exact-length batching + zero-leak masked batching."""
    out_embs: Dict[str, np.ndarray] = {}
    if not wav_items:
        return out_embs

    # Separate >16s outliers (single-utt exact) from <=16s clips (batched)
    by_len: Dict[int, List[Tuple[str, np.ndarray]]] = defaultdict(list)
    long_items: List[Tuple[str, np.ndarray]] = []
    min_samples = 4000  # 0.25s @ 16 kHz (minimum receptive width for B6 conv 1x4)
    for k, w in wav_items:
        if len(w) < min_samples:
            w = np.pad(w, (0, min_samples - len(w)), mode="constant").astype(np.float32, copy=False)
        if len(w) > long_cutoff:
            long_items.append((k, w))
        else:
            by_len[len(w)].append((k, w))

    # 1. Exact-length groups with >= 4 items -> zero-padding unmasked batch forward (12x speedup)
    var_pool: List[Tuple[str, np.ndarray]] = []
    with torch.no_grad():
        for L, grp in sorted(by_len.items()):
            if len(grp) >= 4:
                bs = max(1, min(max_batch_exact, max_samples_per_batch // max(L, 1)))
                for s in range(0, len(grp), bs):
                    chunk = grp[s : s + bs]
                    mat = np.stack([w for _, w in chunk], axis=0)
                    t = torch.from_numpy(mat).to(device, non_blocking=True)
                    emb = F.normalize(model(t).float(), dim=-1).cpu().numpy()
                    for j, (k, _) in enumerate(chunk):
                        out_embs[k] = emb[j]
            else:
                var_pool.extend(grp)

        # 2. Variable-length clips sorted by length -> zero-leak lengths-masked batches
        if var_pool:
            var_pool.sort(key=lambda kw: len(kw[1]))
            i = 0
            n_v = len(var_pool)
            while i < n_v:
                batch: List[Tuple[str, np.ndarray]] = [var_pool[i]]
                max_l = len(var_pool[i][1])
                i += 1
                while i < n_v and len(batch) < max_batch_masked:
                    nxt_l = len(var_pool[i][1])
                    # Keep padding waste modest (<= 1.35x) and respect VRAM sample budget
                    if nxt_l > int(len(batch[0][1]) * 1.35 + 1600):
                        break
                    if (len(batch) + 1) * nxt_l > max_samples_per_batch:
                        break
                    batch.append(var_pool[i])
                    max_l = nxt_l
                    i += 1

                if len(batch) == 1:
                    k0, w0 = batch[0]
                    t = torch.from_numpy(w0).unsqueeze(0).to(device, non_blocking=True)
                    out_embs[k0] = F.normalize(model(t).float(), dim=-1).squeeze(0).cpu().numpy()
                else:
                    all_same = all(len(w) == max_l for _, w in batch)
                    buf = np.zeros((len(batch), max_l), dtype=np.float32)
                    lens_arr = np.empty(len(batch), dtype=np.int64)
                    for j, (_, w) in enumerate(batch):
                        buf[j, : len(w)] = w
                        lens_arr[j] = len(w)
                    t = torch.from_numpy(buf).to(device, non_blocking=True)
                    if all_same:
                        emb = F.normalize(model(t).float(), dim=-1).cpu().numpy()
                    else:
                        lt = torch.from_numpy(lens_arr).to(device, non_blocking=True)
                        emb = F.normalize(model(t, lengths=lt).float(), dim=-1).cpu().numpy()
                    for j, (k, _) in enumerate(batch):
                        out_embs[k] = emb[j]

        # 3. Very long >16s clips -> single utterance unpadded
        for k, w in long_items:
            t = torch.from_numpy(w).unsqueeze(0).to(device, non_blocking=True)
            out_embs[k] = F.normalize(model(t).float(), dim=-1).squeeze(0).cpu().numpy()

    return out_embs


def _gather_emb_dict(
    local_embs: Dict[str, np.ndarray], rank: int, world_size: int
) -> Dict[str, np.ndarray]:
    if world_size == 1:
        return local_embs
    gathered: Optional[List[Dict[str, np.ndarray]]] = [None] * world_size if rank == 0 else None
    dist.gather_object(local_embs, gathered, dst=0)
    if rank != 0:
        return {}
    merged: Dict[str, np.ndarray] = {}
    for g in gathered:
        if g:
            merged.update(g)
    return merged


def _read_wav_one(item: Tuple[str, Path]) -> Tuple[str, np.ndarray, int]:
    k, p = item
    wav, sr = sf.read(str(p), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return k, np.ascontiguousarray(wav, dtype=np.float32), int(sr)


def extract_embeddings_ddp(
    model: ReDimNet2Wrap,
    items: List[Tuple[str, Path]],
    device: torch.device,
    rank: int,
    world_size: int,
    crop_sec: Optional[float] = None,
    num_workers: int = 8,
    crop_mode: str = "onset",
    per_key_crop_sec: Optional[Dict[str, float]] = None,
    io_chunk: int = 2048,
) -> Dict[str, np.ndarray]:
    """High-throughput FP32 extraction sharded across GPUs; returns full dict on rank 0."""
    if not items:
        return {}
    my_items = items[rank::world_size]
    local_embs: Dict[str, np.ndarray] = {}

    def _load_and_crop(it: Tuple[str, Path]) -> Tuple[str, np.ndarray]:
        k, wav, sr = _read_wav_one(it)
        c_sec = per_key_crop_sec.get(k, crop_sec) if per_key_crop_sec is not None else crop_sec
        return k, _apply_crop_mode(k, wav, sr, crop_mode, c_sec)

    workers = max(1, min(12, int(num_workers)))
    for s in range(0, len(my_items), io_chunk):
        sub = my_items[s : s + io_chunk]
        if len(sub) >= 32 and workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                loaded = list(ex.map(_load_and_crop, sub))
        else:
            loaded = [_load_and_crop(it) for it in sub]
        local_embs.update(_infer_wavs_batched(model, loaded, device))

    return _gather_emb_dict(local_embs, rank, world_size)


def extract_multi_crops_ddp(
    model: ReDimNet2Wrap,
    items: List[Tuple[str, Path]],
    crop_specs: Sequence[Tuple[str, str, Optional[float], Optional[Dict[str, float]], bool]],
    durations: Dict[str, float],
    device: torch.device,
    rank: int,
    world_size: int,
    io_workers: int = 12,
    io_chunk: int = 1024,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Read each audio file ONCE and extract all requested (crop_mode, duration) specs in batched FP32.

    Each crop_spec is (spec_name, crop_mode, crop_sec, per_key_crop_sec, apply_long_elig).
    Eliminates 25x+ redundant network-FS reads and DataLoader forks!
    """
    local_out: Dict[str, Dict[str, np.ndarray]] = {sp[0]: {} for sp in crop_specs}
    if not items or not crop_specs:
        return local_out

    my_items = items[rank::world_size]
    for s in range(0, len(my_items), io_chunk):
        sub = my_items[s : s + io_chunk]
        if len(sub) >= 32 and io_workers > 1:
            with ThreadPoolExecutor(max_workers=io_workers) as ex:
                raw_chunk = list(ex.map(_read_wav_one, sub))
        else:
            raw_chunk = [_read_wav_one(it) for it in sub]

        for spec_name, crop_mode, crop_sec, pk_map, apply_elig in crop_specs:
            min_req = (
                float(crop_sec) * LONG_ELIGIBILITY_MIN_RATIO
                if (apply_elig and crop_sec is not None and float(crop_sec) >= LONG_ELIGIBILITY_THRESHOLD_SEC)
                else 0.0
            )
            wav_batch: List[Tuple[str, np.ndarray]] = []
            for k, wav, sr in raw_chunk:
                if min_req > 0.0 and durations.get(k, len(wav) / float(sr)) < min_req:
                    continue
                c_sec = pk_map.get(k, crop_sec) if pk_map is not None else crop_sec
                wav_batch.append((k, _apply_crop_mode(k, wav, sr, crop_mode, c_sec)))
            if wav_batch:
                local_out[spec_name].update(_infer_wavs_batched(model, wav_batch, device))

    if world_size == 1:
        return local_out
    out_r0: Dict[str, Dict[str, np.ndarray]] = {}
    for spec_name, _, _, _, _ in crop_specs:
        out_r0[spec_name] = _gather_emb_dict(local_out[spec_name], rank, world_size)
    return out_r0


def extract_memory_wavs_ddp(
    model: ReDimNet2Wrap,
    wav_items: List[Tuple[str, np.ndarray]],
    device: torch.device,
    rank: int,
    world_size: int,
) -> Dict[str, np.ndarray]:
    """Extract embeddings from pre-built in-memory waveforms (e.g., 16.0s concatenated clips)."""
    if not wav_items:
        return {}
    my_items = [(k, np.ascontiguousarray(w, dtype=np.float32)) for k, w in wav_items[rank::world_size]]
    local_embs = _infer_wavs_batched(model, my_items, device)
    return _gather_emb_dict(local_embs, rank, world_size)


def compute_verification_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    ref_thresh: Optional[float] = None,
) -> Dict[str, float]:
    """Compute EER(%), EER threshold tau, minDCF05, minDCF01, FAR@TAR95(%), FRR@FAR1%(%), and |delta_tau|."""
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or np.all(y == 0) or np.all(y == 1):
        out = {
            "eer": float("nan"),
            "eer_thresh": float("nan"),
            "minDCF05": float("nan"),
            "minDCF01": float("nan"),
            "far_at_tar95": float("nan"),
            "frr_at_far1": float("nan"),
        }
        if ref_thresh is not None:
            out["abs_delta_tau"] = float("nan")
        return out

    fpr, tpr, thresholds = roc_curve(y, s, pos_label=1)
    fnr = 1.0 - tpr

    eer = float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))
    eer_thresh = float(interp1d(fpr, thresholds)(eer))

    def _min_dcf(p_target: float) -> float:
        c_det = p_target * fnr + (1.0 - p_target) * fpr
        c_def = min(p_target, 1.0 - p_target)
        return float(np.min(c_det) / c_def)

    mindcf05 = _min_dcf(0.05)
    mindcf01 = _min_dcf(0.01)

    ge95 = np.where(tpr >= 0.95)[0]
    far_at_tar95 = float(np.min(fpr[ge95]) * 100.0) if len(ge95) > 0 else 100.0

    le01 = np.where(fpr <= 0.01)[0]
    frr_at_far1 = float(np.min(fnr[le01]) * 100.0) if len(le01) > 0 else 100.0

    out = {
        "eer": round(eer * 100.0, 4),
        "eer_thresh": round(eer_thresh, 6),
        "minDCF05": round(mindcf05, 6),
        "minDCF01": round(mindcf01, 6),
        "far_at_tar95": round(far_at_tar95, 4),
        "frr_at_far1": round(frr_at_far1, 4),
    }
    if ref_thresh is not None and np.isfinite(ref_thresh):
        out["abs_delta_tau"] = round(abs(eer_thresh - float(ref_thresh)), 6)
    return out


def score_trials_detailed(
    trials: Sequence[Tuple[int, str, str]],
    embs_enroll: Dict[str, np.ndarray],
    embs_test: Dict[str, np.ndarray],
    enroll_groups: Optional[Dict[str, List[str]]] = None,
    chunk_size: int = 250_000,
    ref_thresh: Optional[float] = None,
) -> Dict[str, float]:
    """Memory-bounded chunked vectorized cosine scoring returning full verification metrics."""
    scores, labels = compute_scores_for_trials(
        trials, embs_enroll, embs_test, enroll_groups=enroll_groups, chunk_size=chunk_size
    )
    return compute_verification_metrics(labels, scores, ref_thresh=ref_thresh)


def score_trials(
    trials: Sequence[Tuple[int, str, str]],
    embs_enroll: Dict[str, np.ndarray],
    embs_test: Dict[str, np.ndarray],
    enroll_groups: Optional[Dict[str, List[str]]] = None,
    chunk_size: int = 250_000,
) -> float:
    """Backward-compatible wrapper returning EER (%)."""
    m = score_trials_detailed(trials, embs_enroll, embs_test, enroll_groups=enroll_groups, chunk_size=chunk_size)
    return float(m["eer"])


def make_deterministic_trials(
    spk_to_paths: Dict[str, List[Path]],
    max_spks: int = 300,
    pos_per_spk: int = 10,
    neg_ratio: int = 3,
    seed: int = 20261214,
    cross_parent_positive: bool = False,
) -> Tuple[List[Tuple[int, str, str]], Dict[str, Path]]:
    rng = random.Random(seed)
    eligible = sorted([s for s, ps in spk_to_paths.items() if len(ps) >= 2])
    if cross_parent_positive:
        eligible = [s for s in eligible if len({p.parent for p in spk_to_paths[s]}) >= 2]
    if len(eligible) > max_spks:
        eligible = rng.sample(eligible, max_spks)

    key_to_path: Dict[str, Path] = {}
    spk_keys: Dict[str, List[str]] = {}
    for s in eligible:
        ps = sorted(spk_to_paths[s])
        ks = []
        for p in ps:
            k = f"{s}::{p.parent.name}/{p.name}"
            if k in key_to_path:
                k = f"{s}::{p.parent.parent.name}/{p.parent.name}/{p.name}"
            key_to_path[k] = p
            ks.append(k)
        spk_keys[s] = ks

    trials: List[Tuple[int, str, str]] = []
    for s in eligible:
        ks = spk_keys[s]
        n_pos = min(pos_per_spk, len(ks) * (len(ks) - 1) // 2)
        seen_p = set()
        tries = 0
        while len(seen_p) < n_pos and tries < n_pos * 25:
            tries += 1
            a, b = rng.sample(ks, 2)
            if a == b:
                continue
            if cross_parent_positive and key_to_path[a].parent == key_to_path[b].parent:
                continue
            pair = (a, b) if a < b else (b, a)
            if pair not in seen_p:
                seen_p.add(pair)
                trials.append((1, pair[0], pair[1]))
        others = [o for o in eligible if o != s]
        for _ in range(len(seen_p) * neg_ratio):
            a = rng.choice(ks)
            o = rng.choice(others)
            b = rng.choice(spk_keys[o])
            trials.append((0, a, b))
    used_keys = {k1 for _, k1, _ in trials} | {k2 for _, _, k2 in trials}
    key_to_path = {k: v for k, v in key_to_path.items() if k in used_keys}
    return trials, key_to_path


def load_kaldi_spk_map(prep_dir: Path, base_dir: Optional[Path] = None) -> Dict[str, List[Path]]:
    out: Dict[str, List[Path]] = defaultdict(list)
    wav_scp = prep_dir / "wav.scp"
    utt2spk = prep_dir / "utt2spk"
    if not wav_scp.exists() or not utt2spk.exists():
        return out
    u2p: Dict[str, Path] = {}
    for line in wav_scp.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            p = Path(parts[1])
            if not p.is_absolute() and base_dir is not None:
                p = base_dir / p
            if p.exists():
                u2p[parts[0]] = p
    for line in utt2spk.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0] in u2p:
            out[parts[1]].append(u2p[parts[0]])
    return out


def scan_spk_dir(root: Path, exts=(".wav", ".flac")) -> Dict[str, List[Path]]:
    out: Dict[str, List[Path]] = defaultdict(list)
    if not root.exists():
        return out
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            out[p.parent.name].append(p)
    return out


def load_vox1_protocol_trials(proto_path: Path, wav_root: Path) -> Tuple[List[Tuple[int, str, str]], Dict[str, Path]]:
    trials: List[Tuple[int, str, str]] = []
    k2p: Dict[str, Path] = {}
    with open(proto_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            lab, u1, u2 = int(parts[0]), parts[1], parts[2]
            trials.append((lab, u1, u2))
            if u1 not in k2p:
                k2p[u1] = wav_root / u1
            if u2 not in k2p:
                k2p[u2] = wav_root / u2
    return trials, k2p


def load_3dspeaker_trials(
    trial_path: Path, test_root: Path
) -> Tuple[List[Tuple[int, str, str]], Dict[str, Path]]:
    trials: List[Tuple[int, str, str]] = []
    k2p: Dict[str, Path] = {}
    if not trial_path.exists():
        return trials, k2p
    with open(trial_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            u1, u2, tag = parts[0], parts[1], parts[2]
            lab = 1 if tag in ("1", "target") else 0
            trials.append((lab, u1, u2))
            for u in (u1, u2):
                if u not in k2p:
                    spk = "_".join(u.split("_")[:3])
                    k2p[u] = test_root / spk / f"{u}.wav"
    return trials, k2p


def load_50kids_production_protocol(
    root: Path,
) -> Tuple[List[Tuple[int, str, str]], Dict[str, List[str]], Dict[str, Path], Dict[str, Path]]:
    """Production protocol: enroll each kid on mean(for_register), test on all not_recommended clips."""
    enroll_groups: Dict[str, List[str]] = defaultdict(list)
    enroll_map: Dict[str, Path] = {}
    test_map: Dict[str, Path] = {}
    test_items: List[Tuple[str, str]] = []
    if not root.exists():
        return [], {}, {}, {}
    for p in sorted(root.rglob("*.wav")):
        spk = p.parent.name
        key = f"{spk}::{p.name}"
        if "for_register" in p.name:
            enroll_groups[spk].append(key)
            enroll_map[key] = p
        else:
            test_map[key] = p
            test_items.append((spk, key))

    valid_spks = sorted(enroll_groups.keys())
    trials: List[Tuple[int, str, str]] = []
    for true_spk, t_key in test_items:
        if true_spk not in enroll_groups:
            continue
        for cand_spk in valid_spks:
            trials.append((1 if cand_spk == true_spk else 0, cand_spk, t_key))
    return trials, dict(enroll_groups), enroll_map, test_map


def save_frozen_trials(out_dir: Path, name: str, trials: Sequence[Tuple[int, str, str]]) -> None:
    ft_dir = out_dir / "frozen_trials"
    ft_dir.mkdir(parents=True, exist_ok=True)
    with open(ft_dir / f"{name}.txt", "w", encoding="utf-8") as f:
        for lab, k1, k2 in trials:
            f.write(f"{lab} {k1} {k2}\n")


def collect_provenance(ckpt_path: Path) -> Dict[str, object]:
    """Collect git SHA, checkpoint SHA-256, and UTC ISO-8601 timestamp for eval ledger provenance."""
    git_sha = "unknown"
    git_dirty = False
    try:
        git_sha = subprocess.check_output(
            ["git", "-C", str(_REPO), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(_REPO), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        git_dirty = bool(status)
    except Exception:
        pass

    ckpt_sha256 = "missing"
    p = Path(ckpt_path)
    if p.exists() and p.is_file():
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        ckpt_sha256 = h.hexdigest()

    return {
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "ckpt_sha256": ckpt_sha256,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def append_eval_ledger(ledger_path: Path, record: Dict[str, object]) -> None:
    """Append one structured evaluation JSON record to varlen_eval_ledger.jsonl."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def verify_onnx_parity(model: ReDimNet2Wrap, allow_skip: bool = False) -> Dict[str, float]:
    """Fail-closed ONNX dynamic-length export & ORT parity verification across {0.25..16.0}s."""
    try:
        import onnx
        import onnxruntime as ort
    except Exception as exc:
        if allow_skip:
            return {"skipped": 1.0, "onnx_or_ort_available": 0.0}
        raise RuntimeError(
            f"ONNX parity check failed closed (onnx/onnxruntime unavailable: {exc}). "
            "Install onnx & onnxruntime or pass --allow-skip-onnx explicitly."
        ) from exc
    cpu_m = copy.deepcopy(model).cpu().eval()
    buf = io.BytesIO()
    torch.onnx.export(
        cpu_m,
        (torch.randn(1, 16000),),
        buf,
        input_names=["waveform"],
        output_names=["embedding"],
        dynamic_axes={"waveform": {0: "B", 1: "T"}, "embedding": {0: "B"}},
        opset_version=17,
    )
    proto = onnx.load_from_string(buf.getvalue())
    onnx.checker.check_model(proto)
    sess = ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
    out = {"onnx_export_ok": 1.0, "ort_available": 1.0}
    torch.manual_seed(0)
    for sec in (0.25, 0.35, 0.5, 1.0, 3.0, 8.0, 16.0):
        x = torch.randn(1, int(round(sec * 16000)))
        with torch.no_grad():
            e_pt = F.normalize(cpu_m(x).float(), dim=-1).numpy()[0]
        e_ox = sess.run(None, {"waveform": x.numpy()})[0][0]
        e_ox = e_ox / max(np.linalg.norm(e_ox), 1e-8)
        out[f"{sec}s_cos"] = round(float(np.dot(e_pt, e_ox)), 6)
    return out


def _score_eligible_bucket(
    trials: Sequence[Tuple[int, str, str]],
    durations: Dict[str, float],
    target_sec: Optional[float],
    embs_enroll: Dict[str, np.ndarray],
    embs_test: Dict[str, np.ndarray],
    enroll_groups: Optional[Dict[str, List[str]]] = None,
    ref_thresh: Optional[float] = None,
    check_enroll: bool = False,
    check_test: bool = True,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    """Filter trials strictly for >= 5.0s long buckets, score, and attach eligible_trials."""
    elig_tr, elig_info = filter_eligible_trials(
        trials,
        durations,
        target_sec=target_sec,
        check_enroll=check_enroll,
        check_test=check_test,
    )
    status = str(elig_info.get("status", "ok"))
    if status.startswith("not_applicable_max_dur_"):
        m: Dict[str, object] = {
            "status": status,
            "not_applicable": True,
            "eer": None,
            "eer_thresh": None,
            "minDCF05": None,
            "minDCF01": None,
            "far_at_tar95": None,
            "frr_at_far1": None,
            "eligible_trials": 0,
            "total_trials": int(elig_info["total_trials"]),
            "max_dataset_dur_sec": elig_info.get("max_dataset_dur_sec"),
            "n_pos": 0,
            "n_neg": 0,
            "low_n_warning": True,
        }
        return m, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32)
    sc, lb = compute_scores_for_trials(elig_tr, embs_enroll, embs_test, enroll_groups=enroll_groups)
    m = compute_verification_metrics(lb, sc, ref_thresh=ref_thresh)
    m["status"] = status
    m["not_applicable"] = False
    m["eligible_trials"] = int(elig_info["eligible_trials"])
    m["total_trials"] = int(elig_info["total_trials"])
    m["n_pos"] = int(np.sum(lb == 1))
    m["n_neg"] = int(np.sum(lb == 0))
    m["low_n_warning"] = bool(int(np.sum(lb == 1)) < 50)
    return m, sc, lb


def _summarize_dur_dict(durs: Dict[str, float]) -> Dict[str, float]:
    if not durs:
        return {}
    arr = np.asarray(list(durs.values()), dtype=np.float64)
    return {
        "n_clips": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(float(np.median(arr)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _build_9pt_crop_specs(
    include_full: bool = True,
    cont_durs: Optional[Dict[str, float]] = None,
    durations: Sequence[Tuple[str, float]] = VARLEN_9PT_DURATIONS,
) -> List[Tuple[str, str, Optional[float], Optional[Dict[str, float]], bool]]:
    specs: List[Tuple[str, str, Optional[float], Optional[Dict[str, float]], bool]] = []
    if include_full:
        specs.append(("Full", "onset", None, None, False))
    for d_lbl, d_sec in durations:
        specs.append((f"onset::{d_lbl}", "onset", d_sec, None, True))
        specs.append((f"sustained::{d_lbl}", "sustained", d_sec, None, True))
        specs.append((f"vad_phrase::{d_lbl}", "vad_phrase", d_sec, None, True))
    if cont_durs is not None:
        specs.append(("continuous", "vad_phrase", None, cont_durs, False))
    return specs


def _subsample_cnceleb(
    cnc_tr: Sequence[Tuple[int, str, str]],
    cnc_groups: Dict[str, List[str]],
    cnc_map: Dict[str, Path],
    max_items: int,
) -> Tuple[List[Tuple[int, str, str]], Dict[str, List[str]], Dict[str, Path]]:
    if max_items <= 0:
        return list(cnc_tr), cnc_groups, cnc_map
    en_spks = sorted(cnc_groups.keys())[: max(10, min(len(cnc_groups), max_items // 4))]
    en_set = set(en_spks)
    sub_groups = {s: cnc_groups[s] for s in en_spks}
    pos_tests = sorted({k2 for lab, k1, k2 in cnc_tr if lab == 1 and k1 in en_set})
    test_keep = set(pos_tests[:max_items])
    sub_tr = [(lab, k1, k2) for lab, k1, k2 in cnc_tr if k1 in en_set and k2 in test_keep]
    used_keys = set(test_keep)
    for ms in sub_groups.values():
        used_keys.update(ms)
    sub_map = {k: v for k, v in cnc_map.items() if k in used_keys}
    return sub_tr, sub_groups, sub_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=None, help="name=path pairs; defaults to official_b6_lm, ptn_115, lm_1")
    ap.add_argument("--cfg", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--out-dir", type=Path, default=Path("/root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v2_e0"))
    ap.add_argument("--ledger-path", type=Path, default=None, help="JSONL eval ledger path (default: <out-dir>/varlen_eval_ledger.jsonl)")
    ap.add_argument("--skip-tier1-core", action="store_true", help="Skip Vox1/VOICES/CNC/KeSpeech Tier 1 full eval (fast Tier 2/3/4/5 + 3DSpk pass)")
    ap.add_argument("--allow-skip-onnx", action="store_true", help="Explicit opt-in to skip ONNX parity when onnx/ort is missing")
    ap.add_argument("--calibrator", type=Path, default=None, help="Optional ShrinkZCA .npz calibrator path (auto-evaluates both raw cosine & calibrated)")
    ap.add_argument("--smoke-max-items", type=int, default=0, help="Bounded smoke mode (>0 caps large datasets for fast single-GPU smoke verification)")
    ap.add_argument("--include-kespeech-on-skip-core", action="store_true", help="Also run KeSpeech_SV even when --skip-tier1-core is set")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=2))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    ckpt_map = dict(DEFAULT_CKPTS)
    if args.ckpts:
        ckpt_map = {}
        for item in args.ckpts:
            k, v = item.split("=", 1)
            ckpt_map[k] = v

    calibrator: Optional[ShrinkZCACalibrator] = None
    if args.calibrator is not None:
        calibrator = ShrinkZCACalibrator.load(args.calibrator)

    smoke_cap = max(0, int(args.smoke_max_items))
    t_prep = time.time()

    # ------------------------------------------------------------------
    # Load Tier 1 Protocols (Official Full-Length + KeSpeech_SV)
    # ------------------------------------------------------------------
    wav_root_vox1 = VOX1_ROOT / "wav"
    vox1_o_tr, vox1_o_map = load_vox1_protocol_trials(resolve_protocol(VOX1_ROOT, "O"), wav_root_vox1)
    vox1_e_tr, vox1_e_map = load_vox1_protocol_trials(resolve_protocol(VOX1_ROOT, "E"), wav_root_vox1)
    vox1_h_tr, vox1_h_map = load_vox1_protocol_trials(resolve_protocol(VOX1_ROOT, "H"), wav_root_vox1)
    vox1_b_ds, vox1_b_tr = load_vox1b(VOX1_ROOT)
    vox1_b_map = dict(zip(vox1_b_ds.keys, vox1_b_ds.paths))
    voices_ds, voices_tr = load_voices(VOICES_ROOT)
    voices_map = dict(zip(voices_ds.keys, voices_ds.paths))
    cnc_ds, cnc_tr, cnc_groups = load_cnceleb(CNCELEB_ROOT, mode="avg")
    cnc_map = dict(zip(cnc_ds.keys, cnc_ds.paths))

    if smoke_cap > 0:
        cnc_tr, cnc_groups, cnc_map = _subsample_cnceleb(cnc_tr, cnc_groups, cnc_map, max_items=smoke_cap)

    td_dev_tr, td_dev_map = load_3dspeaker_trials(THREED_ROOT / "trials_cross_device", THREED_ROOT / "test")
    td_dia_tr, td_dia_map = load_3dspeaker_trials(THREED_ROOT / "trials_cross_dialect", THREED_ROOT / "test")
    td_dis_tr, td_dis_map = load_3dspeaker_trials(THREED_ROOT / "trials_cross_distance", THREED_ROOT / "test")

    def _balanced_slice(tr_list, n_each):
        pos = [t for t in tr_list if t[0] == 1][:n_each]
        neg = [t for t in tr_list if t[0] == 0][:n_each]
        return pos + neg

    if smoke_cap > 0:
        td_dev_tr = _balanced_slice(td_dev_tr, smoke_cap * 2)
        td_dia_tr = _balanced_slice(td_dia_tr, smoke_cap * 2)
        td_dis_tr = _balanced_slice(td_dis_tr, smoke_cap * 2)
        td_used = {k for tr in (td_dev_tr, td_dia_tr, td_dis_tr) for _, k1, k2 in tr for k in (k1, k2)}
        td_dev_map = {k: v for k, v in td_dev_map.items() if k in td_used}
        td_dia_map = {k: v for k, v in td_dia_map.items() if k in td_used}
        td_dis_map = {k: v for k, v in td_dis_map.items() if k in td_used}
    td_union: Dict[str, Path] = {}
    td_union.update(td_dev_map)
    td_union.update(td_dia_map)
    td_union.update(td_dis_map)

    run_kespeech = (not args.skip_tier1_core) or args.include_kespeech_on_skip_core
    ks_max_spks = max(20, smoke_cap // 8) if smoke_cap > 0 else 0
    ks_comb = load_kespeech_sv_protocol(KESPEECH_ROOT, "eval_combined", max_spks=ks_max_spks) if run_kespeech else None
    ks_subd = load_kespeech_sv_protocol(KESPEECH_ROOT, "eval_subdialect-mandarin", max_spks=ks_max_spks) if run_kespeech else None
    ks_union: Dict[str, Path] = {}
    if ks_comb:
        ks_union.update(ks_comb["wav_map"])
    if ks_subd:
        ks_union.update(ks_subd["wav_map"])

    # ------------------------------------------------------------------
    # Load Tier 2 Short/VarLen Subsets
    # ------------------------------------------------------------------
    vox1_e_spk: Dict[str, List[Path]] = defaultdict(list)
    for k, p in vox1_e_map.items():
        vox1_e_spk[k.split("/")[0]].append(p)
    t2_vox1e_max_spks = min(300, max(20, smoke_cap // 5)) if smoke_cap > 0 else 300
    t2_vox1e_tr, t2_vox1e_map = make_deterministic_trials(
        vox1_e_spk, max_spks=t2_vox1e_max_spks, pos_per_spk=10, neg_ratio=3, seed=101, cross_parent_positive=True
    )
    td_test_spk = scan_spk_dir(THREED_ROOT / "test")
    t2_td_max_spks = min(240, max(20, smoke_cap // 5)) if smoke_cap > 0 else 240
    t2_td_tr, t2_td_map = make_deterministic_trials(
        td_test_spk, max_spks=t2_td_max_spks, pos_per_spk=10, neg_ratio=3, seed=102
    )

    # ------------------------------------------------------------------
    # Load Tier 3 Child & Mandarin Subsets (incl. Zero-Leak Samromur dev+test)
    # ------------------------------------------------------------------
    t3_baai_spk = scan_spk_dir(BAAI_CHILD_ROOT / "dev")
    for s, ps in scan_spk_dir(BAAI_CHILD_ROOT / "test").items():
        t3_baai_spk[s].extend(ps)
    t3_baai_max_spks = min(250, max(25, smoke_cap // 4)) if smoke_cap > 0 else 250
    t3_baai_tr, t3_baai_map = make_deterministic_trials(
        t3_baai_spk, max_spks=t3_baai_max_spks, pos_per_spk=10, neg_ratio=3, seed=201
    )

    t3_king_spk = load_kaldi_spk_map(KING_KID_ROOT / "kaldi_files" / "prepared_data")
    t3_king_max_spks = min(300, max(25, smoke_cap // 5)) if smoke_cap > 0 else 300
    t3_king_tr, t3_king_map = make_deterministic_trials(
        t3_king_spk, max_spks=t3_king_max_spks, pos_per_spk=8, neg_ratio=3, seed=202
    )

    t3_so_spk = load_kaldi_spk_map(SPEECHOCEAN_ROOT / "test", base_dir=SPEECHOCEAN_ROOT)
    t3_so_max_spks = min(150, max(25, smoke_cap // 5)) if smoke_cap > 0 else 150
    t3_so_tr, t3_so_map = make_deterministic_trials(
        t3_so_spk, max_spks=t3_so_max_spks, pos_per_spk=10, neg_ratio=3, seed=203
    )

    t3_sam_spk = load_samromur_child_devtest(SAMROMUR_ROOT)
    t3_sam_max_spks = min(300, max(30, smoke_cap // 4)) if smoke_cap > 0 else 300
    t3_sam_tr, t3_sam_map = make_deterministic_trials(
        t3_sam_spk, max_spks=t3_sam_max_spks, pos_per_spk=10, neg_ratio=3, seed=204
    )

    # ------------------------------------------------------------------
    # Load Tier 4 Production 50kids & Tier 5 Real Classroom (9.13, 9.28)
    # ------------------------------------------------------------------
    t4_50kids_tr, t4_50kids_groups, t4_50kids_enroll_map, t4_50kids_test_map = load_50kids_production_protocol(
        ONLINE_50KIDS_ROOT
    )
    if smoke_cap > 0 and len(t4_50kids_test_map) > smoke_cap * 2:
        keep_t_keys = sorted(t4_50kids_test_map.keys())[:: max(1, len(t4_50kids_test_map) // (smoke_cap * 2))]
        keep_t_set = set(keep_t_keys)
        t4_50kids_test_map = {k: v for k, v in t4_50kids_test_map.items() if k in keep_t_set}
        t4_50kids_tr = [(lab, k1, k2) for lab, k1, k2 in t4_50kids_tr if k2 in keep_t_set]

    spec_0913 = load_nf_0913_classroom(NF_0913_ROOT)
    spec_0928 = load_nf_0928_classroom(NF_0928_ROOT)

    # ------------------------------------------------------------------
    # Multi-Threaded Duration Probing & Frozen Continuous Durations
    # ------------------------------------------------------------------
    durs_vox1e = probe_audio_durations(t2_vox1e_map)
    durs_cnc = probe_audio_durations(cnc_map)
    durs_td = probe_audio_durations(t2_td_map)
    durs_baai = probe_audio_durations(t3_baai_map)
    durs_king = probe_audio_durations(t3_king_map)
    durs_so = probe_audio_durations(t3_so_map)
    durs_sam = probe_audio_durations(t3_sam_map)
    durs_50_en = probe_audio_durations(t4_50kids_enroll_map)
    durs_50_te = probe_audio_durations(t4_50kids_test_map)

    active_durs_50_te = probe_active_durations(t4_50kids_test_map) if t4_50kids_test_map else {}
    active_durs_baai = probe_active_durations(t3_baai_map) if t3_baai_map else {}
    active_durs_sam = probe_active_durations(t3_sam_map) if t3_sam_map else {}
    active_durs_928 = probe_active_durations(spec_0928["wav_map"]) if spec_0928.get("available") else {}

    cont_durs_vox1e = sample_continuous_varlen_durations(durs_vox1e, min_sec=0.25, max_sec=12.0, seed=20261215)
    cont_durs_baai = sample_continuous_varlen_durations(durs_baai, min_sec=0.25, max_sec=12.0, seed=20261216)
    cont_durs_50_en = sample_continuous_varlen_durations(durs_50_en, min_sec=0.25, max_sec=12.0, seed=20261217)
    cont_durs_50_te = sample_continuous_varlen_durations(durs_50_te, min_sec=0.25, max_sec=12.0, seed=20261218)

    spk_to_50_test: Dict[str, List[Tuple[str, Path]]] = defaultdict(list)
    for k, p in t4_50kids_test_map.items():
        spk_to_50_test[k.split("::", 1)[0]].append((k, p))
    concat_16s_50kids = build_concatenated_long_clips(spk_to_50_test, target_sec=16.0, pause_sec=0.10, sr=16000)

    if rank == 0:
        print(f"[Prep] Loaded all 5-tier protocols & probed durations in {time.time() - t_prep:.1f}s", flush=True)
        save_frozen_trials(args.out_dir, "t2_vox1e_cross_video", t2_vox1e_tr)
        save_frozen_trials(args.out_dir, "t2_3dspeaker", t2_td_tr)
        save_frozen_trials(args.out_dir, "t3_baai_child", t3_baai_tr)
        save_frozen_trials(args.out_dir, "t3_king_en_kid", t3_king_tr)
        save_frozen_trials(args.out_dir, "t3_speechocean762", t3_so_tr)
        if t3_sam_tr:
            save_frozen_trials(args.out_dir, "t3_samromur_child_devtest", t3_sam_tr)
        save_frozen_trials(args.out_dir, "t4_50kids_prod", t4_50kids_tr)

    all_results: Dict[str, Dict[str, object]] = {}
    sym_labels = {lbl for lbl, _ in SYMMETRIC_DURATIONS}

    for name, cpath in ckpt_map.items():
        t0 = time.time()
        if rank == 0:
            print(f"\n=== Evaluating {name}: {cpath} ===", flush=True)
        model = load_b6_any_checkpoint(Path(cpath), args.cfg, device)
        res: Dict[str, object] = {
            "name": name,
            "ckpt": cpath,
            "provenance": collect_provenance(Path(cpath)) if rank == 0 else {},
            "tier1_full": {},
            "tier2_short": {},
            "tier2_short_sustained": {},
            "tier2_short_vad_phrase": {},
            "tier3_child": {},
            "tier3_child_sustained": {},
            "tier3_child_vad_phrase": {},
            "tier4_prod": {},
            "tier4_prod_sustained": {},
            "tier4_prod_vad_phrase": {},
            "pooled_varlen": {"sustained": {}, "vad_phrase": {}},
            "topologies": {
                "short_enroll_x_varlen": {},
                "continuous_random_varlen": {},
            },
            "natural_duration": {},
            "tier5_classroom": {},
            "metrics_detailed": {},
        }

        def _record_metric(bucket: str, key: str, m: Dict[str, object]) -> None:
            raw_eer = m.get("eer")
            if m.get("not_applicable", False) or raw_eer is None:
                res[bucket][key] = None
            else:
                eer_v = float(raw_eer)
                res[bucket][key] = round(eer_v, 3) if np.isfinite(eer_v) else float("nan")
            res["metrics_detailed"][f"{bucket}.{key}"] = m

        cal_store: Dict[str, object] = {}

        # ==================================================================
        # TIER 1: Official Full-Length + KeSpeech_SV
        # ==================================================================
        cnc_full_tau: Optional[float] = None
        if not args.skip_tier1_core:
            vox1_union: Dict[str, Path] = {}
            vox1_union.update(vox1_o_map)
            vox1_union.update(vox1_e_map)
            vox1_union.update(vox1_h_map)
            vox1_union.update(vox1_b_map)
            e_vox1 = extract_embeddings_ddp(model, sorted(vox1_union.items()), device, rank, world_size)
            e_voices = extract_embeddings_ddp(model, sorted(voices_map.items()), device, rank, world_size)
            e_cnc = extract_embeddings_ddp(model, sorted(cnc_map.items()), device, rank, world_size)
            if rank == 0:
                for k_t1, tr_t1, em_t1, grp_t1 in (
                    ("Vox1-O", vox1_o_tr, e_vox1, None),
                    ("Vox1-E", vox1_e_tr, e_vox1, None),
                    ("Vox1-H", vox1_h_tr, e_vox1, None),
                    ("Vox1-B", vox1_b_tr, e_vox1, None),
                    ("VOICES", voices_tr, e_voices, None),
                    ("CN-Celeb.E", cnc_tr, e_cnc, cnc_groups),
                ):
                    m = score_trials_detailed(tr_t1, em_t1, em_t1, enroll_groups=grp_t1)
                    _record_metric("tier1_full", k_t1, m)
                    if k_t1 == "CN-Celeb.E":
                        cnc_full_tau = float(m["eer_thresh"])
        else:
            e_cnc = extract_embeddings_ddp(model, sorted(cnc_map.items()), device, rank, world_size)
            if rank == 0 and cnc_tr:
                m_cnc_f = score_trials_detailed(cnc_tr, e_cnc, e_cnc, enroll_groups=cnc_groups)
                cnc_full_tau = float(m_cnc_f["eer_thresh"])

        if td_union:
            e_td_t1 = extract_embeddings_ddp(model, sorted(td_union.items()), device, rank, world_size)
            if rank == 0:
                for k_td, tr_td in (
                    ("3DSpk_Device", td_dev_tr),
                    ("3DSpk_Dialect", td_dia_tr),
                    ("3DSpk_Distance", td_dis_tr),
                ):
                    _record_metric("tier1_full", k_td, score_trials_detailed(tr_td, e_td_t1, e_td_t1))

        if run_kespeech and ks_union:
            e_ks = extract_embeddings_ddp(model, sorted(ks_union.items()), device, rank, world_size)
            if rank == 0:
                if ks_comb and ks_comb["enroll_spks"] and ks_comb["test_utts"]:
                    m_ksc = score_cartesian_enroll_test(
                        ks_comb["enroll_spks"],
                        ks_comb["enroll_groups"],
                        ks_comb["test_utts"],
                        ks_comb["test_utt2spk"],
                        e_ks,
                        e_ks,
                    )
                    _record_metric("tier1_full", "KeSpeech_SV_combined", m_ksc)
                if ks_subd and ks_subd["enroll_spks"] and ks_subd["test_utts"]:
                    m_kss = score_cartesian_enroll_test(
                        ks_subd["enroll_spks"],
                        ks_subd["enroll_groups"],
                        ks_subd["test_utts"],
                        ks_subd["test_utt2spk"],
                        e_ks,
                        e_ks,
                    )
                    _record_metric("tier1_full", "KeSpeech_SV_subdialect_mandarin", m_kss)

        if rank == 0:
            print(f"[Tier 1] Done ({time.time() - t0:.1f}s): {res['tier1_full']}", flush=True)

        # ==================================================================
        # TIER 2: 9-Point Variable-Length Matrix + Pooled VarLen (Single-Read!)
        # ==================================================================
        # --- 2a. Vox1-E ---
        vox_crops = extract_multi_crops_ddp(
            model,
            sorted(t2_vox1e_map.items()),
            _build_9pt_crop_specs(include_full=True, cont_durs=cont_durs_vox1e),
            durs_vox1e,
            device,
            rank,
            world_size,
        )
        if rank == 0:
            e_vox_full = vox_crops["Full"]
            m_vf, sc_vf, lb_vf = _score_eligible_bucket(t2_vox1e_tr, durs_vox1e, None, e_vox_full, e_vox_full)
            _record_metric("tier2_short", "Vox1E_FullxFull", m_vf)
            vox_full_tau = float(m_vf["eer_thresh"])
            vox_sus_pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Full": (sc_vf, lb_vf)}
            vox_vad_pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Full": (sc_vf, lb_vf)}
            if calibrator is not None:
                cal_store["Vox1-E"] = {"trials": t2_vox1e_tr, "durs": durs_vox1e, "full": e_vox_full, "sus": {}, "vad": {}}

            for d_lbl, d_sec in VARLEN_9PT_DURATIONS:
                e_on = vox_crops[f"onset::{d_lbl}"]
                e_su = vox_crops[f"sustained::{d_lbl}"]
                e_vp = vox_crops[f"vad_phrase::{d_lbl}"]
                m_on, _, _ = _score_eligible_bucket(t2_vox1e_tr, durs_vox1e, d_sec, e_vox_full, e_on, ref_thresh=vox_full_tau)
                m_su, sc_su, lb_su = _score_eligible_bucket(t2_vox1e_tr, durs_vox1e, d_sec, e_vox_full, e_su, ref_thresh=vox_full_tau)
                m_vp, sc_vp, lb_vp = _score_eligible_bucket(t2_vox1e_tr, durs_vox1e, d_sec, e_vox_full, e_vp, ref_thresh=vox_full_tau)
                _record_metric("tier2_short", f"Vox1E_Fullx{d_lbl}", m_on)
                _record_metric("tier2_short_sustained", f"Vox1E_Fullx{d_lbl}", m_su)
                _record_metric("tier2_short_vad_phrase", f"Vox1E_Fullx{d_lbl}", m_vp)
                vox_sus_pool[d_lbl] = (sc_su, lb_su)
                vox_vad_pool[d_lbl] = (sc_vp, lb_vp)
                if d_lbl in sym_labels:
                    m_on_s, _, _ = _score_eligible_bucket(t2_vox1e_tr, durs_vox1e, d_sec, e_on, e_on, ref_thresh=vox_full_tau, check_enroll=True)
                    m_su_s, _, _ = _score_eligible_bucket(t2_vox1e_tr, durs_vox1e, d_sec, e_su, e_su, ref_thresh=vox_full_tau, check_enroll=True)
                    m_vp_s, _, _ = _score_eligible_bucket(t2_vox1e_tr, durs_vox1e, d_sec, e_vp, e_vp, ref_thresh=vox_full_tau, check_enroll=True)
                    _record_metric("tier2_short", f"Vox1E_{d_lbl}x{d_lbl}", m_on_s)
                    _record_metric("tier2_short_sustained", f"Vox1E_{d_lbl}x{d_lbl}", m_su_s)
                    _record_metric("tier2_short_vad_phrase", f"Vox1E_{d_lbl}x{d_lbl}", m_vp_s)
                if calibrator is not None:
                    cal_store["Vox1-E"]["sus"][d_lbl] = e_su
                    cal_store["Vox1-E"]["vad"][d_lbl] = e_vp

            res["pooled_varlen"]["sustained"]["Vox1-E"] = score_pooled_varlen(vox_sus_pool)
            res["pooled_varlen"]["vad_phrase"]["Vox1-E"] = score_pooled_varlen(vox_vad_pool)
            m_vc = score_trials_detailed(t2_vox1e_tr, vox_crops["continuous"], vox_crops["continuous"], ref_thresh=vox_full_tau)
            m_vc["n_trials"] = len(t2_vox1e_tr)
            m_vc["dur_stats"] = _summarize_dur_dict(cont_durs_vox1e)
            res["topologies"]["continuous_random_varlen"]["Vox1-E"] = m_vc

        # --- 2b. CN-Celeb.E ---
        cnc_test_keys = sorted({k2 for _, _, k2 in cnc_tr})
        cnc_test_items = [(k, cnc_map[k]) for k in cnc_test_keys if k in cnc_map]
        cnc_crops = extract_multi_crops_ddp(
            model, cnc_test_items, _build_9pt_crop_specs(include_full=False), durs_cnc, device, rank, world_size
        )
        if rank == 0 and cnc_tr:
            sc_cf, lb_cf = compute_scores_for_trials(cnc_tr, e_cnc, e_cnc, enroll_groups=cnc_groups)
            cnc_sus_pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Full": (sc_cf, lb_cf)}
            cnc_vad_pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Full": (sc_cf, lb_cf)}
            if calibrator is not None:
                cal_store["CN-Celeb.E"] = {"trials": cnc_tr, "durs": durs_cnc, "full": e_cnc, "groups": cnc_groups, "sus": {}, "vad": {}}
            for d_lbl, d_sec in VARLEN_9PT_DURATIONS:
                e_on = cnc_crops[f"onset::{d_lbl}"]
                e_su = cnc_crops[f"sustained::{d_lbl}"]
                e_vp = cnc_crops[f"vad_phrase::{d_lbl}"]
                m_on, _, _ = _score_eligible_bucket(cnc_tr, durs_cnc, d_sec, e_cnc, e_on, enroll_groups=cnc_groups, ref_thresh=cnc_full_tau)
                m_su, sc_su, lb_su = _score_eligible_bucket(cnc_tr, durs_cnc, d_sec, e_cnc, e_su, enroll_groups=cnc_groups, ref_thresh=cnc_full_tau)
                m_vp, sc_vp, lb_vp = _score_eligible_bucket(cnc_tr, durs_cnc, d_sec, e_cnc, e_vp, enroll_groups=cnc_groups, ref_thresh=cnc_full_tau)
                _record_metric("tier2_short", f"CNC_Fullx{d_lbl}", m_on)
                _record_metric("tier2_short_sustained", f"CNC_Fullx{d_lbl}", m_su)
                _record_metric("tier2_short_vad_phrase", f"CNC_Fullx{d_lbl}", m_vp)
                cnc_sus_pool[d_lbl] = (sc_su, lb_su)
                cnc_vad_pool[d_lbl] = (sc_vp, lb_vp)
                if calibrator is not None:
                    cal_store["CN-Celeb.E"]["sus"][d_lbl] = e_su
                    cal_store["CN-Celeb.E"]["vad"][d_lbl] = e_vp
            res["pooled_varlen"]["sustained"]["CN-Celeb.E"] = score_pooled_varlen(cnc_sus_pool)
            res["pooled_varlen"]["vad_phrase"]["CN-Celeb.E"] = score_pooled_varlen(cnc_vad_pool)

        # --- 2c. 3D-Speaker (max_dur=4.00s: include 3.5s, mark 5.0s/8.0s as not_applicable_max_dur_4s) ---
        if t2_td_tr:
            td_crops = extract_multi_crops_ddp(
                model,
                sorted(t2_td_map.items()),
                _build_9pt_crop_specs(include_full=True, durations=THREED_VARLEN_DURATIONS),
                durs_td,
                device,
                rank,
                world_size,
            )
            if rank == 0:
                e_td_full = td_crops["Full"]
                m_tf, sc_tf, lb_tf = _score_eligible_bucket(t2_td_tr, durs_td, None, e_td_full, e_td_full)
                td_full_tau = float(m_tf["eer_thresh"])
                td_sus_pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Full": (sc_tf, lb_tf)}
                td_vad_pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Full": (sc_tf, lb_tf)}
                if calibrator is not None:
                    cal_store["3DSpeaker"] = {"trials": t2_td_tr, "durs": durs_td, "full": e_td_full, "sus": {}, "vad": {}}
                for d_lbl, d_sec in THREED_VARLEN_DURATIONS:
                    e_on = td_crops[f"onset::{d_lbl}"]
                    e_su = td_crops[f"sustained::{d_lbl}"]
                    e_vp = td_crops[f"vad_phrase::{d_lbl}"]
                    m_on, _, _ = _score_eligible_bucket(t2_td_tr, durs_td, d_sec, e_td_full, e_on, ref_thresh=td_full_tau)
                    m_su, sc_su, lb_su = _score_eligible_bucket(t2_td_tr, durs_td, d_sec, e_td_full, e_su, ref_thresh=td_full_tau)
                    m_vp, sc_vp, lb_vp = _score_eligible_bucket(t2_td_tr, durs_td, d_sec, e_td_full, e_vp, ref_thresh=td_full_tau)
                    _record_metric("tier2_short", f"3DSpk_Fullx{d_lbl}", m_on)
                    _record_metric("tier2_short_sustained", f"3DSpk_Fullx{d_lbl}", m_su)
                    _record_metric("tier2_short_vad_phrase", f"3DSpk_Fullx{d_lbl}", m_vp)
                    if not m_su.get("not_applicable", False):
                        td_sus_pool[d_lbl] = (sc_su, lb_su)
                    if not m_vp.get("not_applicable", False):
                        td_vad_pool[d_lbl] = (sc_vp, lb_vp)
                    if calibrator is not None:
                        cal_store["3DSpeaker"]["sus"][d_lbl] = e_su
                        cal_store["3DSpeaker"]["vad"][d_lbl] = e_vp
                res["pooled_varlen"]["sustained"]["3DSpeaker"] = score_pooled_varlen(td_sus_pool)
                res["pooled_varlen"]["vad_phrase"]["3DSpeaker"] = score_pooled_varlen(td_vad_pool)

        if rank == 0:
            print(f"[Tier 2] Done ({time.time() - t0:.1f}s)", flush=True)

        # ==================================================================
        # TIER 3: Child & Mandarin 9-Point VarLen + Pooled + Natural Duration
        # ==================================================================
        t3_specs = (
            ("BAAI_Child", "BAAI_Child", t3_baai_tr, t3_baai_map, durs_baai, cont_durs_baai),
            ("King_EN_Kid", "King_EN_Kid", t3_king_tr, t3_king_map, durs_king, None),
            ("SpeechOcean", "SpeechOcean762", t3_so_tr, t3_so_map, durs_so, None),
            ("Samromur_Child", "Samromur_Child", t3_sam_tr, t3_sam_map, durs_sam, None),
        )
        for tag, pool_name, tr_list, path_map, dur_map, cont_map in t3_specs:
            if not tr_list:
                continue
            crops = extract_multi_crops_ddp(
                model,
                sorted(path_map.items()),
                _build_9pt_crop_specs(include_full=True, cont_durs=cont_map),
                dur_map,
                device,
                rank,
                world_size,
            )
            if rank == 0:
                em_full = crops["Full"]
                m_f, sc_f, lb_f = _score_eligible_bucket(tr_list, dur_map, None, em_full, em_full)
                _record_metric("tier3_child", f"{tag}_Full", m_f)
                t3_full_tau = float(m_f["eer_thresh"])
                t3_sus_pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Full": (sc_f, lb_f)}
                t3_vad_pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Full": (sc_f, lb_f)}
                if calibrator is not None:
                    cal_store[pool_name] = {"trials": tr_list, "durs": dur_map, "full": em_full, "sus": {}, "vad": {}}

                for d_lbl, d_sec in VARLEN_9PT_DURATIONS:
                    em_on = crops[f"onset::{d_lbl}"]
                    em_su = crops[f"sustained::{d_lbl}"]
                    em_vp = crops[f"vad_phrase::{d_lbl}"]
                    m_on_fx, _, _ = _score_eligible_bucket(tr_list, dur_map, d_sec, em_full, em_on, ref_thresh=t3_full_tau)
                    m_su_fx, sc_su, lb_su = _score_eligible_bucket(tr_list, dur_map, d_sec, em_full, em_su, ref_thresh=t3_full_tau)
                    m_vp_fx, sc_vp, lb_vp = _score_eligible_bucket(tr_list, dur_map, d_sec, em_full, em_vp, ref_thresh=t3_full_tau)
                    _record_metric("tier3_child", f"{tag}_Fullx{d_lbl}", m_on_fx)
                    _record_metric("tier3_child_sustained", f"{tag}_Fullx{d_lbl}", m_su_fx)
                    _record_metric("tier3_child_vad_phrase", f"{tag}_Fullx{d_lbl}", m_vp_fx)
                    t3_sus_pool[d_lbl] = (sc_su, lb_su)
                    t3_vad_pool[d_lbl] = (sc_vp, lb_vp)

                    if d_lbl in sym_labels:
                        m_on_sym, _, _ = _score_eligible_bucket(tr_list, dur_map, d_sec, em_on, em_on, ref_thresh=t3_full_tau, check_enroll=True)
                        m_su_sym, _, _ = _score_eligible_bucket(tr_list, dur_map, d_sec, em_su, em_su, ref_thresh=t3_full_tau, check_enroll=True)
                        m_vp_sym, _, _ = _score_eligible_bucket(tr_list, dur_map, d_sec, em_vp, em_vp, ref_thresh=t3_full_tau, check_enroll=True)
                        _record_metric("tier3_child", f"{tag}_{d_lbl}", m_on_sym)
                        _record_metric("tier3_child_sustained", f"{tag}_{d_lbl}", m_su_sym)
                        _record_metric("tier3_child_vad_phrase", f"{tag}_{d_lbl}", m_vp_sym)

                    if calibrator is not None:
                        cal_store[pool_name]["sus"][d_lbl] = em_su
                        cal_store[pool_name]["vad"][d_lbl] = em_vp

                res["pooled_varlen"]["sustained"][pool_name] = score_pooled_varlen(t3_sus_pool)
                res["pooled_varlen"]["vad_phrase"][pool_name] = score_pooled_varlen(t3_vad_pool)

                if tag == "BAAI_Child":
                    # Topology (b): Short_Enroll (1.0s / 2.0s) x VarLen_Test
                    for en_lbl, _ in SHORT_ENROLL_DURATIONS:
                        en_embs = crops[f"sustained::{en_lbl}"]
                        se_per_bucket: Dict[str, object] = {}
                        se_pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
                        m_sf, sc_sf, lb_sf = _score_eligible_bucket(tr_list, dur_map, None, en_embs, em_full)
                        se_per_bucket["Full"] = m_sf
                        se_pool["Full"] = (sc_sf, lb_sf)
                        for d_lbl, d_sec in VARLEN_9PT_DURATIONS:
                            m_b, sc_b, lb_b = _score_eligible_bucket(
                                tr_list, dur_map, d_sec, en_embs, crops[f"sustained::{d_lbl}"], ref_thresh=float(m_sf["eer_thresh"])
                            )
                            se_per_bucket[d_lbl] = m_b
                            se_pool[d_lbl] = (sc_b, lb_b)
                        res["topologies"]["short_enroll_x_varlen"][f"BAAI_Child_enroll_{en_lbl}"] = {
                            "per_bucket": se_per_bucket,
                            "pooled": score_pooled_varlen(se_pool),
                        }
                    # Topology (d): Continuous Random VarLen x Random VarLen
                    m_bc = score_trials_detailed(tr_list, crops["continuous"], crops["continuous"])
                    m_bc["n_trials"] = len(tr_list)
                    m_bc["dur_stats"] = _summarize_dur_dict(cont_durs_baai)
                    res["topologies"]["continuous_random_varlen"]["BAAI_Child"] = m_bc
                    # Natural Active-Duration Binned Scoring
                    res["natural_duration"]["BAAI_Child"] = score_natural_duration_bins(
                        tr_list, em_full, em_full, active_durs_baai, bin_side="test"
                    )
                elif tag == "Samromur_Child":
                    res["natural_duration"]["Samromur_Child"] = score_natural_duration_bins(
                        tr_list, em_full, em_full, active_durs_sam, bin_side="test"
                    )

        if rank == 0:
            print(f"[Tier 3] Done ({time.time() - t0:.1f}s)", flush=True)

        # ==================================================================
        # TIER 4 & TIER 5 (50kids + 9.13 + 9.28 + Stress)
        # ==================================================================
        e_50_en: Dict[str, np.ndarray] = {}
        e_50_te_full: Dict[str, np.ndarray] = {}
        e_50_rtc: Dict[str, np.ndarray] = {}
        e_50_whisp: Dict[str, np.ndarray] = {}
        t4_full_tau: Optional[float] = None
        clean_50kids_eer: Optional[float] = None

        if t4_50kids_tr:
            en_50_specs: List[Tuple[str, str, Optional[float], Optional[Dict[str, float]], bool]] = [
                ("Full", "onset", None, None, False),
                ("enroll_1.0s", "sustained", 1.0, None, False),
                ("enroll_2.0s", "sustained", 2.0, None, False),
                ("continuous", "vad_phrase", None, cont_durs_50_en, False),
            ]
            en_50_crops = extract_multi_crops_ddp(
                model, sorted(t4_50kids_enroll_map.items()), en_50_specs, durs_50_en, device, rank, world_size
            )
            te_50_specs = _build_9pt_crop_specs(include_full=True, cont_durs=cont_durs_50_te) + [
                ("stress_rtc_zero_pad_50pct", "rtc_zero_pad_50pct", None, None, False),
                ("stress_whisper_minus15db", "whisper_minus15db", None, None, False),
            ]
            te_50_crops = extract_multi_crops_ddp(
                model, sorted(t4_50kids_test_map.items()), te_50_specs, durs_50_te, device, rank, world_size
            )
            e_50_16s = extract_memory_wavs_ddp(
                model, [(spk, wav) for spk, wav, _ in concat_16s_50kids], device, rank, world_size
            )

            if rank == 0:
                e_50_en = en_50_crops["Full"]
                e_50_te_full = te_50_crops["Full"]
                e_50_rtc = te_50_crops["stress_rtc_zero_pad_50pct"]
                e_50_whisp = te_50_crops["stress_whisper_minus15db"]

                m_f4, sc_f4, lb_f4 = _score_eligible_bucket(
                    t4_50kids_tr, durs_50_te, None, e_50_en, e_50_te_full, enroll_groups=t4_50kids_groups
                )
                _record_metric("tier4_prod", "50kids_FullxFull", m_f4)
                t4_full_tau = float(m_f4["eer_thresh"])
                clean_50kids_eer = float(m_f4["eer"])
                k50_sus_pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Full": (sc_f4, lb_f4)}
                k50_vad_pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Full": (sc_f4, lb_f4)}
                if calibrator is not None:
                    cal_store["50kids"] = {
                        "trials": t4_50kids_tr,
                        "durs": durs_50_te,
                        "enroll": e_50_en,
                        "full_test": e_50_te_full,
                        "groups": t4_50kids_groups,
                        "sus": {},
                        "vad": {},
                    }

                for d_lbl, d_sec in VARLEN_9PT_DURATIONS:
                    e_on = te_50_crops[f"onset::{d_lbl}"]
                    e_su = te_50_crops[f"sustained::{d_lbl}"]
                    e_vp = te_50_crops[f"vad_phrase::{d_lbl}"]
                    m_on, _, _ = _score_eligible_bucket(
                        t4_50kids_tr, durs_50_te, d_sec, e_50_en, e_on, enroll_groups=t4_50kids_groups, ref_thresh=t4_full_tau
                    )
                    m_su, sc_su, lb_su = _score_eligible_bucket(
                        t4_50kids_tr, durs_50_te, d_sec, e_50_en, e_su, enroll_groups=t4_50kids_groups, ref_thresh=t4_full_tau
                    )
                    m_vp, sc_vp, lb_vp = _score_eligible_bucket(
                        t4_50kids_tr, durs_50_te, d_sec, e_50_en, e_vp, enroll_groups=t4_50kids_groups, ref_thresh=t4_full_tau
                    )
                    _record_metric("tier4_prod", f"50kids_Fullx{d_lbl}", m_on)
                    _record_metric("tier4_prod_sustained", f"50kids_Fullx{d_lbl}", m_su)
                    _record_metric("tier4_prod_vad_phrase", f"50kids_Fullx{d_lbl}", m_vp)
                    k50_sus_pool[d_lbl] = (sc_su, lb_su)
                    k50_vad_pool[d_lbl] = (sc_vp, lb_vp)
                    if calibrator is not None:
                        cal_store["50kids"]["sus"][d_lbl] = e_su
                        cal_store["50kids"]["vad"][d_lbl] = e_vp

                res["pooled_varlen"]["sustained"]["50kids"] = score_pooled_varlen(k50_sus_pool)
                res["pooled_varlen"]["vad_phrase"]["50kids"] = score_pooled_varlen(k50_vad_pool)
                res["natural_duration"]["50kids"] = score_natural_duration_bins(
                    t4_50kids_tr, e_50_en, e_50_te_full, active_durs_50_te, enroll_groups=t4_50kids_groups, bin_side="test"
                )
                k50_subsets, k50_clip_counts = partition_50kids_trials(
                    t4_50kids_tr, t4_50kids_test_map, active_durs=active_durs_50_te, min_clean_active_sec=0.25
                )
                sub_metrics: Dict[str, object] = {"clip_counts": k50_clip_counts}
                for sub_name, sub_tr in k50_subsets.items():
                    if sub_tr:
                        ms = score_trials_detailed(
                            sub_tr, e_50_en, e_50_te_full, enroll_groups=t4_50kids_groups, ref_thresh=t4_full_tau
                        )
                        ms["n_trials"] = len(sub_tr)
                        ms["n_pos"] = sum(1 for lab, _, _ in sub_tr if lab == 1)
                        ms["n_neg"] = len(sub_tr) - ms["n_pos"]
                        ms["low_n_warning"] = bool(ms["n_pos"] < 50)
                        sub_metrics[sub_name] = ms
                res["tier4_50kids_subsets"] = sub_metrics
                if k50_subsets.get("50kids_clean"):
                    res["natural_duration"]["50kids_clean"] = score_natural_duration_bins(
                        k50_subsets["50kids_clean"], e_50_en, e_50_te_full, active_durs_50_te,
                        enroll_groups=t4_50kids_groups, bin_side="test",
                    )

                # Topology (b): Short_Enroll (1.0s / 2.0s) x VarLen_Test on 50kids
                for en_lbl, _ in SHORT_ENROLL_DURATIONS:
                    e_en_s = en_50_crops[f"enroll_{en_lbl}"]
                    se_per_bucket = {}
                    se_pool = {}
                    m_sf, sc_sf, lb_sf = _score_eligible_bucket(
                        t4_50kids_tr, durs_50_te, None, e_en_s, e_50_te_full, enroll_groups=t4_50kids_groups
                    )
                    se_per_bucket["Full"] = m_sf
                    se_pool["Full"] = (sc_sf, lb_sf)
                    for d_lbl, d_sec in VARLEN_9PT_DURATIONS:
                        m_b, sc_b, lb_b = _score_eligible_bucket(
                            t4_50kids_tr,
                            durs_50_te,
                            d_sec,
                            e_en_s,
                            te_50_crops[f"sustained::{d_lbl}"],
                            enroll_groups=t4_50kids_groups,
                            ref_thresh=float(m_sf["eer_thresh"]),
                        )
                        se_per_bucket[d_lbl] = m_b
                        se_pool[d_lbl] = (sc_b, lb_b)
                    res["topologies"]["short_enroll_x_varlen"][f"50kids_enroll_{en_lbl}"] = {
                        "per_bucket": se_per_bucket,
                        "pooled": score_pooled_varlen(se_pool),
                    }

                # Topology (d): Continuous Random VarLen x Random VarLen on 50kids
                m_rr = score_trials_detailed(
                    t4_50kids_tr, en_50_crops["continuous"], te_50_crops["continuous"], enroll_groups=t4_50kids_groups, ref_thresh=t4_full_tau
                )
                m_rr["n_trials"] = len(t4_50kids_tr)
                m_rr["enroll_dur_stats"] = _summarize_dur_dict(cont_durs_50_en)
                m_rr["test_dur_stats"] = _summarize_dur_dict(cont_durs_50_te)
                res["topologies"]["continuous_random_varlen"]["50kids_RandxRand"] = m_rr

                m_fr = score_trials_detailed(
                    t4_50kids_tr, e_50_en, te_50_crops["continuous"], enroll_groups=t4_50kids_groups, ref_thresh=t4_full_tau
                )
                m_fr["n_trials"] = len(t4_50kids_tr)
                m_fr["test_dur_stats"] = _summarize_dur_dict(cont_durs_50_te)
                res["topologies"]["continuous_random_varlen"]["50kids_FullxRand"] = m_fr

                # Tier 5c: 50kids Classroom Stress Slice
                stress_out: Dict[str, object] = {}
                for s_name, e_s in (("rtc_zero_pad_50pct", e_50_rtc), ("whisper_minus15db", e_50_whisp)):
                    m_s = score_trials_detailed(
                        t4_50kids_tr, e_50_en, e_s, enroll_groups=t4_50kids_groups, ref_thresh=t4_full_tau
                    )
                    cos_vs_clean = [float(np.dot(e_50_te_full[k], e_s[k])) for k in e_50_te_full if k in e_s]
                    m_s["delta_eer_vs_clean"] = (
                        round(float(m_s["eer"]) - float(clean_50kids_eer), 4)
                        if clean_50kids_eer is not None and np.isfinite(m_s["eer"])
                        else float("nan")
                    )
                    mean_cos_val = float(np.mean(cos_vs_clean)) if cos_vs_clean else float("nan")
                    m_s["mean_cos_vs_clean"] = round(mean_cos_val, 6) if cos_vs_clean else float("nan")
                    m_s["p05_cos_vs_clean"] = round(float(np.percentile(cos_vs_clean, 5)), 6) if cos_vs_clean else float("nan")
                    if len(cos_vs_clean) >= 5:
                        assert_stress_transform_not_noop(mean_cos_val, max_cos_threshold=0.995, transform_name=s_name)
                        m_s["noop_check_passed"] = True
                    stress_out[s_name] = m_s

                cos_16s_list: List[float] = []
                trials_16s: List[Tuple[int, str, str]] = []
                valid_spks_16 = sorted(s for s in t4_50kids_groups if s in e_50_16s)
                for spk, _, used_keys in concat_16s_50kids:
                    if spk not in e_50_16s:
                        continue
                    vecs_f = [e_50_te_full[k] for k in used_keys if k in e_50_te_full]
                    if vecs_f:
                        mean_f = np.mean(vecs_f, axis=0)
                        mean_f = mean_f / max(float(np.linalg.norm(mean_f)), 1e-8)
                        cos_16s_list.append(float(np.dot(e_50_16s[spk], mean_f)))
                    for cand_spk in valid_spks_16:
                        trials_16s.append((1 if cand_spk == spk else 0, cand_spk, spk))

                m_16 = score_trials_detailed(
                    trials_16s, e_50_en, e_50_16s, enroll_groups=t4_50kids_groups, ref_thresh=t4_full_tau
                )
                stress_out["long_16s_concat_stability"] = {
                    "n_speakers": len(cos_16s_list),
                    "mean_cos_16s_vs_full": round(float(np.mean(cos_16s_list)), 6) if cos_16s_list else float("nan"),
                    "p05_cos_16s_vs_full": round(float(np.percentile(cos_16s_list, 5)), 6) if cos_16s_list else float("nan"),
                    "min_cos_16s_vs_full": round(float(min(cos_16s_list)), 6) if cos_16s_list else float("nan"),
                    "verification_full_enroll_x_16s": m_16,
                }
                res["tier5_classroom"]["50kids_stress"] = stress_out

        # --- 5a. 9.13 Real Classroom ---
        e_913_raw: Dict[str, np.ndarray] = {}
        e_913_trim: Dict[str, np.ndarray] = {}
        if spec_0913.get("available"):
            c913 = extract_multi_crops_ddp(
                model,
                sorted(spec_0913["wav_map"].items()),
                [("raw", "onset", None, None, False), ("trim65", "trim65", None, None, False)],
                {},
                device,
                rank,
                world_size,
            )
            if rank == 0:
                e_913_raw, e_913_trim = c913["raw"], c913["trim65"]
                res["tier5_classroom"]["nf_0913"] = {
                    "raw": evaluate_nf_0913_classroom(spec_0913, e_913_raw),
                    "trim65": evaluate_nf_0913_classroom(spec_0913, e_913_trim),
                }

        # --- 5b. 9.28 Real Classroom ---
        e_928_raw: Dict[str, np.ndarray] = {}
        e_928_trim: Dict[str, np.ndarray] = {}
        if spec_0928.get("available"):
            c928 = extract_multi_crops_ddp(
                model,
                sorted(spec_0928["wav_map"].items()),
                [("raw", "onset", None, None, False), ("trim65", "trim65", None, None, False)],
                {},
                device,
                rank,
                world_size,
            )
            if rank == 0:
                e_928_raw, e_928_trim = c928["raw"], c928["trim65"]
                res["tier5_classroom"]["nf_0928"] = {
                    "raw": evaluate_nf_0928_classroom(spec_0928, e_928_raw, e_928_raw, active_durs_928),
                    "trim65": evaluate_nf_0928_classroom(spec_0928, e_928_trim, e_928_trim, active_durs_928),
                }

        if rank == 0:
            print(f"[Tier 4+5] Done ({time.time() - t0:.1f}s)", flush=True)

        # ==================================================================
        # Optional ShrinkZCA Calibration Pass (pure numpy over extracted embs)
        # ==================================================================
        if rank == 0 and calibrator is not None:
            cal_res: Dict[str, object] = {
                "calibrator_path": str(args.calibrator),
                "shrinkage": calibrator.shrinkage,
                "power_alpha": calibrator.power_alpha,
                "metadata": calibrator.metadata,
                "pooled_varlen": {"sustained": {}, "vad_phrase": {}},
                "natural_duration": {},
                "tier5_classroom": {},
            }
            for ds_name, entry in cal_store.items():
                tr_c = entry["trials"]
                durs_c = entry["durs"]
                grps_c = entry.get("groups")
                if ds_name == "50kids":
                    en_c = calibrator.transform_dict(entry["enroll"])
                    te_f_c = calibrator.transform_dict(entry["full_test"])
                    m_50c, sc_f, lb_f = _score_eligible_bucket(tr_c, durs_c, None, en_c, te_f_c, enroll_groups=grps_c)
                    cal_res["50kids_FullxFull"] = m_50c
                    cal_res["natural_duration"]["50kids"] = score_natural_duration_bins(
                        tr_c, en_c, te_f_c, active_durs_50_te, enroll_groups=grps_c, bin_side="test"
                    )
                else:
                    en_c = calibrator.transform_dict(entry["full"])
                    te_f_c = en_c
                    _, sc_f, lb_f = _score_eligible_bucket(tr_c, durs_c, None, en_c, te_f_c, enroll_groups=grps_c)
                    if ds_name == "BAAI_Child":
                        cal_res["natural_duration"]["BAAI_Child"] = score_natural_duration_bins(
                            tr_c, en_c, te_f_c, active_durs_baai, bin_side="test"
                        )
                    elif ds_name == "Samromur_Child":
                        cal_res["natural_duration"]["Samromur_Child"] = score_natural_duration_bins(
                            tr_c, en_c, te_f_c, active_durs_sam, bin_side="test"
                        )

                for mode_k in ("sus", "vad"):
                    pool_k = "sustained" if mode_k == "sus" else "vad_phrase"
                    p_dict: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Full": (sc_f, lb_f)}
                    for d_lbl, d_sec in VARLEN_9PT_DURATIONS:
                        if d_lbl in entry[mode_k]:
                            te_c = calibrator.transform_dict(entry[mode_k][d_lbl])
                            m_b, sc_b, lb_b = _score_eligible_bucket(tr_c, durs_c, d_sec, en_c, te_c, enroll_groups=grps_c)
                            if not m_b.get("not_applicable", False):
                                p_dict[d_lbl] = (sc_b, lb_b)
                    cal_res["pooled_varlen"][pool_k][ds_name] = score_pooled_varlen(p_dict)

            if spec_0913.get("available") and e_913_raw:
                cal_res["tier5_classroom"]["nf_0913"] = {
                    "raw": evaluate_nf_0913_classroom(spec_0913, calibrator.transform_dict(e_913_raw), thresholds=(0.10, 0.15, 0.20)),
                    "trim65": evaluate_nf_0913_classroom(spec_0913, calibrator.transform_dict(e_913_trim), thresholds=(0.10, 0.15, 0.20)),
                }
            if spec_0928.get("available") and e_928_raw:
                c928_r = calibrator.transform_dict(e_928_raw)
                c928_t = calibrator.transform_dict(e_928_trim)
                cal_res["tier5_classroom"]["nf_0928"] = {
                    "raw": evaluate_nf_0928_classroom(spec_0928, c928_r, c928_r, active_durs_928, thresholds=(0.10, 0.15, 0.20)),
                    "trim65": evaluate_nf_0928_classroom(spec_0928, c928_t, c928_t, active_durs_928, thresholds=(0.10, 0.15, 0.20)),
                }
            if t4_50kids_tr and e_50_en:
                c_en = calibrator.transform_dict(e_50_en)
                cal_res["tier5_classroom"]["50kids_stress"] = {
                    "rtc_zero_pad_50pct": score_trials_detailed(
                        t4_50kids_tr, c_en, calibrator.transform_dict(e_50_rtc), enroll_groups=t4_50kids_groups
                    ),
                    "whisper_minus15db": score_trials_detailed(
                        t4_50kids_tr, c_en, calibrator.transform_dict(e_50_whisp), enroll_groups=t4_50kids_groups
                    ),
                }
            res["calibrated"] = cal_res
            print(f"[Calibrated] Done ({time.time() - t0:.1f}s)", flush=True)

        if rank == 0:
            res["tier4_prod"]["onnx_parity"] = verify_onnx_parity(model, allow_skip=args.allow_skip_onnx)
            res["elapsed_sec"] = round(time.time() - t0, 1)
            all_results[name] = res
            args.out_dir.mkdir(parents=True, exist_ok=True)
            with open(args.out_dir / "e0_four_tier_results.json", "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            ledger_path = args.ledger_path if args.ledger_path is not None else (args.out_dir / "varlen_eval_ledger.jsonl")
            append_eval_ledger(ledger_path, res)
            print(f"[Done] {name} finished in {res['elapsed_sec']}s -> {args.out_dir / 'e0_four_tier_results.json'}", flush=True)

        if world_size > 1:
            dist.barrier()

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_json = args.out_dir / "e0_four_tier_results.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\nSaved 5-tier variable-length evaluation summary -> {out_json}", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
