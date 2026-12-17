#!/usr/bin/env python3
"""Production-grade True Variable-Length 5-Tier Voiceprint Evaluation Suite helpers.

Provides modular, deterministic, zero-leakage building blocks for:
  1. Full 9-point duration spectrum ({0.25..8.0}s + Full) with strict long-clip eligibility
     (>= target_sec * 0.90 for >= 5.0s buckets, explicitly recording eligible_trials).
  2. Pooled Mixed-Length Single-Threshold Scoring (score_pooled_varlen) with global EER/FAR1%
     thresholds and per-bucket FRR/FAR breakdown at the single global operating point.
  3. Natural pause-bounded cropping (crop_vad_phrase: <-65 dBFS silence trim, +-150ms valley snap,
     5ms Hann edge fade) and Natural Active-Duration Binned Scoring (zero artificial chopping).
  4. Deterministic Continuous Random VarLen sampling (log-uniform [0.25s, min(dur, 12.0s)]).
  5. Classroom Stress transformations (50% digital-zero RTC padding at -65 dBFS, -15 dB whisper,
     and 16.0s same-speaker concatenated stability clips).
  6. Zero-leakage loaders & evaluators for KeSpeech_SV (eval_combined, eval_subdialect-mandarin),
     Samromur_Child (dev+test ONLY), Real Classroom 9.13 & 9.28, and ShrinkZCA calibration.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score, roc_curve

# ---------------------------------------------------------------------------
# Constants & Canonical Zero-Leak Dataset Roots
# ---------------------------------------------------------------------------
VARLEN_9PT_DURATIONS: Tuple[Tuple[str, float], ...] = (
    ("0.25s", 0.25),
    ("0.35s", 0.35),
    ("0.5s", 0.5),
    ("1.0s", 1.0),
    ("1.5s", 1.5),
    ("2.0s", 2.0),
    ("3.0s", 3.0),
    ("5.0s", 5.0),
    ("8.0s", 8.0),
)

SYMMETRIC_DURATIONS: Tuple[Tuple[str, float], ...] = (
    ("0.25s", 0.25),
    ("0.35s", 0.35),
    ("0.5s", 0.5),
    ("1.0s", 1.0),
    ("1.5s", 1.5),
    ("2.0s", 2.0),
    ("3.0s", 3.0),
)

SHORT_ENROLL_DURATIONS: Tuple[Tuple[str, float], ...] = (
    ("1.0s", 1.0),
    ("2.0s", 2.0),
)

LONG_ELIGIBILITY_THRESHOLD_SEC: float = 5.0
LONG_ELIGIBILITY_MIN_RATIO: float = 0.90
LOW_N_POS_THRESHOLD: int = 50

THREED_VARLEN_DURATIONS: Tuple[Tuple[str, float], ...] = (
    ("0.25s", 0.25),
    ("0.35s", 0.35),
    ("0.5s", 0.5),
    ("1.0s", 1.0),
    ("1.5s", 1.5),
    ("2.0s", 2.0),
    ("3.0s", 3.0),
    ("3.5s", 3.5),
    ("5.0s", 5.0),
    ("8.0s", 8.0),
)

NATURAL_ACTIVE_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("<0.5s", 0.0, 0.5),
    ("0.5-1.0s", 0.5, 1.0),
    ("1.0-2.0s", 1.0, 2.0),
    ("2.0-4.0s", 2.0, 4.0),
    ("4.0-8.0s", 4.0, 8.0),
    (">=8.0s", 8.0, float("inf")),
)

SILENCE_DB_DEFAULT: float = -65.0
SILENCE_AMP_65DB: float = float(10.0 ** (SILENCE_DB_DEFAULT / 20.0))  # ~5.6234e-4

KESPEECH_ROOT = Path(
    "/root/group-shared/voiceprint/data/speech/speaker_verification/"
    "KeSpeech/KeSpeech.splits/KeSpeech"
)
SAMROMUR_ROOT = Path(
    "/root/group-shared/voiceprint/data/speech/speech_enhancement/"
    "samromur_children/corpus"
)
NF_0913_ROOT = Path(
    "/root/dsh-workspaces-mac/01_正式产物档案/04_其他语音实验/"
    "02_家庭课堂多模型与声纹实验/按日期或任务分隔的实验_nf_0913_sv"
)
NF_0928_ROOT = Path(
    "/root/dsh-workspaces-mac/01_正式产物档案/04_其他语音实验/"
    "02_家庭课堂多模型与声纹实验/按日期或任务分隔的实验_nf_0928_sv_20260930"
)


# ---------------------------------------------------------------------------
# Signal Processing: Silence Trim, Edge Fade, Pause-Bounded Crop, Active Dur
# ---------------------------------------------------------------------------
def apply_edge_fade(
    wav: np.ndarray,
    sr: int = 16000,
    fade_ms: float = 5.0,
) -> np.ndarray:
    """Apply a short raised-cosine fade-in and fade-out to avoid edge clicks."""
    out = np.asarray(wav, dtype=np.float32).copy()
    n = len(out)
    if n < 4 or fade_ms <= 0.0:
        return np.ascontiguousarray(out, dtype=np.float32)
    n_fade = min(int(round(fade_ms * sr / 1000.0)), n // 4)
    if n_fade <= 1:
        return np.ascontiguousarray(out, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_fade, dtype=np.float32)))
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return np.ascontiguousarray(out, dtype=np.float32)


def trim_silence_65db(
    wav: np.ndarray,
    sr: int = 16000,
    thresh_db: float = SILENCE_DB_DEFAULT,
    pad_ms: float = 10.0,
) -> np.ndarray:
    """Trim leading and trailing silence below thresh_db (including digital zeros).

    Never returns an empty array: if all samples are below threshold, returns wav as-is.
    """
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    n = len(arr)
    if n == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    amp_thresh = float(10.0 ** (thresh_db / 20.0))
    active = np.where(np.abs(arr) > amp_thresh)[0]
    if active.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    pad = int(round(pad_ms * sr / 1000.0))
    lo = max(0, int(active[0]) - pad)
    hi = min(n, int(active[-1]) + 1 + pad)
    return np.ascontiguousarray(arr[lo:hi], dtype=np.float32)


def _frame_rms(wav: np.ndarray, win: int, hop: int) -> np.ndarray:
    n = len(wav)
    if n == 0:
        return np.zeros(1, dtype=np.float32)
    n_frm = max(1, (n - win) // hop + 1)
    idx = np.arange(0, n_frm * hop, hop)
    need = int(idx[-1] + win)
    pad_w = np.pad(wav, (0, max(0, need - n))) if need > n else wav
    frames = np.lib.stride_tricks.sliding_window_view(pad_w, win)[idx]
    return np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64) + 1e-12).astype(np.float32)


def crop_vad_phrase(
    wav: np.ndarray,
    target_sec: Optional[float],
    sr: int = 16000,
    silence_db: float = SILENCE_DB_DEFAULT,
    snap_ms: float = 150.0,
    fade_ms: float = 5.0,
) -> np.ndarray:
    """Natural pause-bounded speech crop avoiding mid-phoneme chops.

    1. Trims leading/trailing silence (< -65 dBFS / digital zeros).
    2. Finds sustained speech onset if clip exceeds target_sec.
    3. Snaps the end boundary to the lowest-energy pause/valley within +-150 ms
       of target_sec (never collapsing below 60% of target_sec or 150 ms).
    4. Applies a short 5 ms raised-cosine edge fade.
    """
    trimmed = trim_silence_65db(wav, sr=sr, thresh_db=silence_db, pad_ms=10.0)
    if target_sec is None:
        return apply_edge_fade(trimmed, sr=sr, fade_ms=fade_ms)

    n_target = int(round(float(target_sec) * sr))
    if n_target <= 0 or len(trimmed) <= n_target:
        return apply_edge_fade(trimmed, sr=sr, fade_ms=fade_ms)

    # Locate sustained onset inside trimmed audio (10ms hop, 25ms window)
    hop = max(1, int(round(0.010 * sr)))
    win = max(2, int(round(0.025 * sr)))
    rms = _frame_rms(trimmed, win=win, hop=hop)
    n_frm = len(rms)
    amp_floor = float(10.0 ** (silence_db / 20.0))
    thresh = max(amp_floor, 0.12 * float(np.percentile(rms, 95)))
    active = (rms >= thresh).astype(np.float32)
    k = min(max(1, 8), n_frm)
    cs = np.cumsum(np.insert(active, 0, 0.0))
    win_frac = (cs[k:] - cs[:-k]) / float(k)
    sustained = np.where(win_frac >= 0.75)[0]
    start = int(sustained[0]) * hop if sustained.size > 0 else 0
    if start + n_target > len(trimmed):
        start = max(0, len(trimmed) - n_target)

    # Snap end boundary to lowest-energy valley within +-snap_ms of start + n_target
    snap_samples = int(round(snap_ms * sr / 1000.0))
    min_len = max(int(round(0.150 * sr)), int(round(0.60 * n_target)))
    min_len = min(min_len, len(trimmed) - start)
    end_ideal = start + n_target
    lo = max(start + min_len, end_ideal - snap_samples)
    hi = min(len(trimmed), end_ideal + snap_samples)

    if hi - lo >= max(2, int(round(0.020 * sr))):
        v_win = max(2, int(round(0.020 * sr)))
        v_hop = max(1, int(round(0.005 * sr)))
        sub = trimmed[lo:hi]
        sub_rms = _frame_rms(sub, win=v_win, hop=v_hop)
        min_idx = int(np.argmin(sub_rms))
        end_snap = lo + min_idx * v_hop + v_win // 2
        end_snap = max(start + min_len, min(len(trimmed), end_snap))
    else:
        end_snap = min(len(trimmed), end_ideal)

    return apply_edge_fade(trimmed[start:end_snap], sr=sr, fade_ms=fade_ms)


def compute_active_duration_sec(
    wav: np.ndarray,
    sr: int = 16000,
    silence_db: float = SILENCE_DB_DEFAULT,
) -> float:
    """Estimate active speech duration (seconds) using frame-level energy above -65 dBFS floor."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if len(arr) == 0:
        return 0.0
    hop = max(1, int(round(0.010 * sr)))
    win = max(2, int(round(0.020 * sr)))
    rms = _frame_rms(arr, win=win, hop=hop)
    amp_floor = float(10.0 ** (silence_db / 20.0))
    p95 = float(np.percentile(rms, 95))
    thresh = max(amp_floor, 0.08 * p95)
    n_active = int(np.sum(rms > thresh))
    return float(n_active * hop) / float(sr)


def probe_audio_durations(key_to_path: Dict[str, Path], max_workers: int = 16) -> Dict[str, float]:
    """Fast header-only total duration lookup (seconds) via soundfile.info (multi-threaded)."""
    if not key_to_path:
        return {}

    def _one(kv: Tuple[str, Path]) -> Tuple[str, float]:
        k, p = kv
        try:
            return k, float(sf.info(str(p)).duration)
        except Exception:
            return k, 0.0

    items = list(key_to_path.items())
    if len(items) < 64 or max_workers <= 1:
        return dict(_one(kv) for kv in items)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return dict(ex.map(_one, items))


def probe_active_durations(key_to_path: Dict[str, Path], max_workers: int = 16) -> Dict[str, float]:
    """Compute true active speech duration (seconds) per clip without chopping (multi-threaded)."""
    if not key_to_path:
        return {}

    def _one(kv: Tuple[str, Path]) -> Tuple[str, float]:
        k, p = kv
        try:
            wav, sr = sf.read(str(p), dtype="float32", always_2d=False)
            return k, compute_active_duration_sec(wav, sr=int(sr))
        except Exception:
            return k, 0.0

    items = list(key_to_path.items())
    if len(items) < 64 or max_workers <= 1:
        return dict(_one(kv) for kv in items)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return dict(ex.map(_one, items))


# ---------------------------------------------------------------------------
# Stress Transforms (RTC 50% Digital-Zero Padding, Whisper -15 dB, 16s Concat)
# ---------------------------------------------------------------------------
def apply_rtc_zero_pad_50pct(
    wav: np.ndarray,
    sr: int = 16000,
    floor_db: float = SILENCE_DB_DEFAULT,
    seed: int = 0,
) -> np.ndarray:
    """Insert 50% total-length RTC digital-zero / -65 dBFS padding (lead, 2 mid gaps, trail).

    For an input of length N, appends N samples of silence/dropout (total length 2N, so 50% of
    the resulting waveform is digital-zero / -65 dBFS floor):
      - 30% of N as leading digital zeros
      - 20% of N as mid-utterance RTC zero burst at N//3
      - 20% of N as mid-utterance -65 dBFS floor burst at 2*N//3
      - 30% of N as trailing -65 dBFS floor / digital zeros
    """
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    n = len(arr)
    if n == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)

    rng = np.random.RandomState(seed & 0x7FFFFFFF)
    floor_rms = float(10.0 ** (floor_db / 20.0))

    n_lead = int(round(0.30 * n))
    n_mid1 = int(round(0.20 * n))
    n_mid2 = int(round(0.20 * n))
    n_trail = max(0, n - n_lead - n_mid1 - n_mid2)

    lead = np.zeros(n_lead, dtype=np.float32)
    mid1 = np.zeros(n_mid1, dtype=np.float32)
    mid2 = (rng.randn(n_mid2).astype(np.float32) * floor_rms) if n_mid2 > 0 else np.zeros(0, dtype=np.float32)
    trail = (rng.randn(n_trail).astype(np.float32) * floor_rms) if n_trail > 0 else np.zeros(0, dtype=np.float32)

    c1 = n // 3
    c2 = (2 * n) // 3
    out = np.concatenate([lead, arr[:c1], mid1, arr[c1:c2], mid2, arr[c2:], trail], axis=0)
    return np.ascontiguousarray(out, dtype=np.float32)


def _synthesize_pink_room_noise(n: int, sr: int, rng: np.random.RandomState) -> np.ndarray:
    """Synthesize deterministic pink + classroom-tone ambient noise normalized to unit RMS."""
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    white = rng.randn(n).astype(np.float64)
    if n < 8:
        rms = float(np.sqrt(np.mean(white ** 2))) + 1e-12
        return (white / rms).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(max(sr, 1)))
    # Pink 1/sqrt(f + f0) spectrum with gentle room high-frequency rolloff above ~4.5 kHz
    pink = 1.0 / np.sqrt(freqs + 60.0)
    room_lp = 1.0 / np.sqrt(1.0 + (freqs / 4500.0) ** 4)
    shaped = spec * pink * room_lp
    shaped[0] = 0.0  # zero DC
    noise = np.fft.irfft(shaped, n=n)
    noise -= float(np.mean(noise))
    rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-12
    return (noise / rms).astype(np.float32)


def apply_whisper_attenuation(
    wav: np.ndarray,
    gain_db: float = -15.0,
    sr: int = 16000,
    ambient_floor_dbfs: float = -44.0,
    spectral_tilt_alpha: float = 0.72,
    tilt_blend: float = 0.65,
    breath_noise_ratio: float = 0.08,
    seed: int = 0,
) -> np.ndarray:
    """Apply true physical low-SNR classroom whisper degradation (NOT a pure scalar No-Op).

    Pure scalar multiplication (`0.1778 * x`) is exactly canceled by ReDimNet2's input
    `NormalizeAudio` + CMN (`mean_cos_vs_clean == 1.0000`). To model genuine soft/whispered
    classroom speech at `-15 dB` relative to normal volume, we combine:
      1. Mild whisper spectral tilt (first-order low-frequency/F0 attenuation + breathy emphasis).
      2. Subtle speech-envelope-modulated breathy aspiration noise.
      3. Speech attenuation by `gain_db` (default `-15 dB`, factor `0.1778`).
      4. Addition of a fixed absolute classroom ambient pink+room noise floor calibrated to
         `ambient_floor_dbfs` (default `-44 dBFS`, yielding ~0 to +5 dB SNR on typical `-27 dBFS`
         classroom child speech — a real 15 dB SNR drop vs clean).
    """
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    n = len(arr)
    if n == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)

    rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
    orig_rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))

    # 1. Mild whisper spectral tilt (gentle low-frequency / F0 attenuation)
    if n >= 2 and spectral_tilt_alpha > 0.0 and tilt_blend > 0.0:
        pre = np.empty(n, dtype=np.float32)
        pre[0] = arr[0]
        pre[1:] = arr[1:] - float(spectral_tilt_alpha) * arr[:-1]
        pre_rms = float(np.sqrt(np.mean(pre.astype(np.float64) ** 2)))
        if pre_rms > 1e-12 and orig_rms > 1e-12:
            pre = pre * np.float32(orig_rms / pre_rms)
        w_blend = float(np.clip(tilt_blend, 0.0, 1.0))
        tilted = w_blend * pre + (1.0 - w_blend) * arr
    else:
        tilted = arr.copy()

    # 2. Mild envelope-modulated breathy aspiration noise (high-passed white noise)
    if n >= 4 and breath_noise_ratio > 0.0 and orig_rms > 1e-12:
        win = max(1, int(round(0.020 * sr)))
        env = np.abs(arr)
        if win > 1 and n >= win:
            kernel = np.ones(win, dtype=np.float32) / float(win)
            env = np.convolve(env, kernel, mode="same")
        raw_b = rng.randn(n).astype(np.float32)
        hp_b = np.empty_like(raw_b)
        hp_b[0] = raw_b[0]
        hp_b[1:] = raw_b[1:] - 0.85 * raw_b[:-1]
        breath = hp_b * env
        b_rms = float(np.sqrt(np.mean(breath.astype(np.float64) ** 2)))
        if b_rms > 1e-12:
            tilted = tilted + breath * np.float32(float(breath_noise_ratio) * orig_rms / b_rms)

    # Restore exact pre-attenuation speech RMS, then attenuate by gain_db
    tilted_rms = float(np.sqrt(np.mean(tilted.astype(np.float64) ** 2)))
    if tilted_rms > 1e-12 and orig_rms > 1e-12:
        tilted = tilted * np.float32(orig_rms / tilted_rms)
    scale = float(10.0 ** (float(gain_db) / 20.0))
    attenuated_speech = tilted * np.float32(scale)

    # 3. Fixed absolute classroom ambient pink+room noise floor
    floor_rms = float(10.0 ** (float(ambient_floor_dbfs) / 20.0))
    ambient = _synthesize_pink_room_noise(n, sr=sr, rng=rng) * np.float32(floor_rms)
    out = np.clip(attenuated_speech + ambient, -1.0, 1.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def assert_stress_transform_not_noop(
    mean_cos_vs_clean: float,
    max_cos_threshold: float = 0.995,
    transform_name: str = "whisper_minus15db",
) -> None:
    """Diagnostic guard asserting a stress transform materially perturbs embeddings."""
    val = float(mean_cos_vs_clean)
    if not math.isfinite(val) or val >= float(max_cos_threshold):
        raise RuntimeError(
            f"Stress transform {transform_name!r} failed No-Op guard: "
            f"mean_cos_vs_clean={val:.6f} >= {float(max_cos_threshold):.6f}"
        )


def build_concatenated_long_clips(
    spk_to_items: Dict[str, List[Tuple[str, Path]]],
    target_sec: float = 16.0,
    pause_sec: float = 0.10,
    sr: int = 16000,
) -> List[Tuple[str, np.ndarray, List[str]]]:
    """Deterministically concatenate same-speaker clips with 100ms pauses to target_sec (16s)."""
    n_target = int(round(target_sec * sr))
    n_pause = int(round(pause_sec * sr))
    pause = np.zeros(n_pause, dtype=np.float32)
    results: List[Tuple[str, np.ndarray, List[str]]] = []

    for spk in sorted(spk_to_items.keys()):
        items = sorted(spk_to_items[spk], key=lambda x: x[0])
        if not items:
            continue
        chunks: List[np.ndarray] = []
        used_keys: List[str] = []
        total_len = 0
        pass_idx = 0
        while total_len < n_target and pass_idx < 10:
            for k, p in items:
                try:
                    w, _ = sf.read(str(p), dtype="float32", always_2d=False)
                except Exception:
                    continue
                if w.ndim > 1:
                    w = w.mean(axis=-1)
                if len(w) == 0:
                    continue
                if chunks:
                    chunks.append(pause)
                    total_len += n_pause
                chunks.append(np.ascontiguousarray(w, dtype=np.float32))
                total_len += len(w)
                if pass_idx == 0:
                    used_keys.append(k)
                if total_len >= n_target:
                    break
            pass_idx += 1
        if not chunks:
            continue
        cat = np.concatenate(chunks, axis=0)
        if len(cat) > n_target:
            cat = cat[:n_target]
        results.append((spk, np.ascontiguousarray(cat, dtype=np.float32), used_keys))
    return results


# ---------------------------------------------------------------------------
# Strict Eligibility Filtering & Deterministic Continuous VarLen Sampling
# ---------------------------------------------------------------------------
def filter_eligible_trials(
    trials: Sequence[Tuple[int, str, str]],
    durations: Dict[str, float],
    target_sec: Optional[float],
    min_ratio: float = LONG_ELIGIBILITY_MIN_RATIO,
    min_target_sec_for_filter: float = LONG_ELIGIBILITY_THRESHOLD_SEC,
    check_enroll: bool = False,
    check_test: bool = True,
) -> Tuple[List[Tuple[int, str, str]], Dict[str, object]]:
    """Filter trials strictly to clips meeting >= target_sec * min_ratio for long buckets.

    Never silently duplicates short clips (e.g., a 2.5s clip) into an 8.0s bucket.
    """
    n_tot = len(trials)
    if target_sec is None or float(target_sec) < float(min_target_sec_for_filter):
        max_dur = max((float(v) for v in durations.values()), default=0.0) if durations else 0.0
        return list(trials), {
            "eligible_trials": n_tot,
            "total_trials": n_tot,
            "filtered_out": 0,
            "eligibility_applied": False,
            "min_required_sec": 0.0,
            "max_dataset_dur_sec": round(max_dur, 4),
            "status": "ok" if n_tot > 0 else "empty",
        }

    min_req = float(target_sec) * float(min_ratio)
    kept: List[Tuple[int, str, str]] = []
    for lab, k1, k2 in trials:
        if check_enroll and k1 in durations and durations[k1] < min_req:
            continue
        if check_test and durations.get(k2, 0.0) < min_req:
            continue
        kept.append((lab, k1, k2))
    max_dur = 0.0
    if durations:
        cand_keys = [k2 for _, _, k2 in trials if k2 in durations] if check_test else list(durations.keys())
        if cand_keys:
            max_dur = max(float(durations[k]) for k in cand_keys)
        else:
            max_dur = max(float(v) for v in durations.values())
    if len(kept) == 0 and n_tot > 0 and max_dur > 0.0 and min_req > max_dur:
        status = f"not_applicable_max_dur_{int(round(max_dur))}s"
    elif len(kept) == 0:
        status = "empty"
    else:
        status = "ok"
    return kept, {
        "eligible_trials": len(kept),
        "total_trials": n_tot,
        "filtered_out": n_tot - len(kept),
        "eligibility_applied": True,
        "min_required_sec": round(min_req, 4),
        "max_dataset_dur_sec": round(max_dur, 4),
        "status": status,
    }


def filter_eligible_items(
    items: Sequence[Tuple[str, Path]],
    durations: Dict[str, float],
    target_sec: Optional[float],
    min_ratio: float = LONG_ELIGIBILITY_MIN_RATIO,
    min_target_sec_for_filter: float = LONG_ELIGIBILITY_THRESHOLD_SEC,
) -> List[Tuple[str, Path]]:
    """Skip extracting ineligible short clips on >= 5.0s long buckets."""
    if target_sec is None or float(target_sec) < float(min_target_sec_for_filter):
        return list(items)
    min_req = float(target_sec) * float(min_ratio)
    return [(k, p) for k, p in items if durations.get(k, 0.0) >= min_req]


def sample_continuous_varlen_durations(
    key_to_dur: Dict[str, float],
    min_sec: float = 0.25,
    max_sec: float = 12.0,
    seed: int = 20261215,
) -> Dict[str, float]:
    """Deterministic frozen per-utterance log-uniform duration in [0.25s, min(dur, 12.0s)].

    Uses SHA-256(f"{seed}:{key}") so sampled durations are completely invariant to dict order,
    subsetting, or DDP rank sharding.
    """
    log_lo = math.log(float(min_sec))
    out: Dict[str, float] = {}
    for k, dur in key_to_dur.items():
        hi = min(float(dur), float(max_sec))
        if hi <= float(min_sec):
            out[k] = max(0.0, float(dur))
            continue
        digest = hashlib.sha256(f"{seed}:{k}".encode("utf-8")).digest()
        u = int.from_bytes(digest[:8], "big") / float(1 << 64)
        sampled = math.exp(log_lo + u * (math.log(hi) - log_lo))
        out[k] = round(float(sampled), 6)
    return out


# ---------------------------------------------------------------------------
# Core Scoring, Pooled VarLen Single-Threshold, Natural Binned & Cartesian
# ---------------------------------------------------------------------------
def compute_scores_for_trials(
    trials: Sequence[Tuple[int, str, str]],
    embs_enroll: Dict[str, np.ndarray],
    embs_test: Dict[str, np.ndarray],
    enroll_groups: Optional[Dict[str, List[str]]] = None,
    chunk_size: int = 250_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Memory-bounded chunked vectorized cosine scoring returning (scores_f64, labels_i32)."""
    en_dict = embs_enroll
    if enroll_groups:
        en_dict = {}
        for k, members in enroll_groups.items():
            vecs = [embs_enroll[m] for m in members if m in embs_enroll]
            if vecs:
                v = np.mean(vecs, axis=0)
                en_dict[k] = v / max(float(np.linalg.norm(v)), 1e-8)

    k1_list: List[str] = []
    k2_list: List[str] = []
    lab_list: List[int] = []
    for lab, k1, k2 in trials:
        if k1 in en_dict and k2 in embs_test:
            k1_list.append(k1)
            k2_list.append(k2)
            lab_list.append(int(lab))
    n_tot = len(lab_list)
    if n_tot == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32)

    e1_keys = list(dict.fromkeys(k1_list))
    e2_keys = list(dict.fromkeys(k2_list))
    e1_idx = {k: i for i, k in enumerate(e1_keys)}
    e2_idx = {k: i for i, k in enumerate(e2_keys)}
    m1 = np.stack([en_dict[k] for k in e1_keys], axis=0).astype(np.float32)
    m2 = np.stack([embs_test[k] for k in e2_keys], axis=0).astype(np.float32)
    i1 = np.fromiter((e1_idx[k] for k in k1_list), dtype=np.int32, count=n_tot)
    i2 = np.fromiter((e2_idx[k] for k in k2_list), dtype=np.int32, count=n_tot)

    scores = np.empty(n_tot, dtype=np.float64)
    for start in range(0, n_tot, chunk_size):
        end = min(n_tot, start + chunk_size)
        scores[start:end] = np.sum(m1[i1[start:end]] * m2[i2[start:end]], axis=1, dtype=np.float64)
    return scores, np.asarray(lab_list, dtype=np.int32)


def _metrics_from_roc(
    fpr: np.ndarray,
    tpr: np.ndarray,
    thresholds: np.ndarray,
    ref_thresh: Optional[float] = None,
) -> Dict[str, float]:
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
    far_at_tar95 = float(np.min(fpr[ge95]) * 100.0) if ge95.size > 0 else 100.0

    le01 = np.where(fpr <= 0.01)[0]
    if le01.size > 0:
        best_i = le01[int(np.argmin(fnr[le01]))]
        frr_at_far1 = float(fnr[best_i] * 100.0)
        tau_far1 = float(thresholds[best_i])
    else:
        frr_at_far1 = 100.0
        tau_far1 = float(np.max(thresholds))

    out: Dict[str, float] = {
        "eer": round(eer * 100.0, 4),
        "eer_thresh": round(eer_thresh, 6),
        "minDCF05": round(mindcf05, 6),
        "minDCF01": round(mindcf01, 6),
        "far_at_tar95": round(far_at_tar95, 4),
        "frr_at_far1": round(frr_at_far1, 4),
        "tau_far1": round(tau_far1, 6),
    }
    if ref_thresh is not None and np.isfinite(ref_thresh):
        out["abs_delta_tau"] = round(abs(eer_thresh - float(ref_thresh)), 6)
    return out


def wilson_ci_95(k: float, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Return 95% Wilson score confidence interval (lo_pct, hi_pct) in [0.0, 100.0]."""
    if n <= 0 or not math.isfinite(float(k)):
        return float("nan"), float("nan")
    p = max(0.0, min(1.0, float(k) / float(n)))
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    return round(max(0.0, center - half) * 100.0, 4), round(min(1.0, center + half) * 100.0, 4)


def bootstrap_eer_ci_95(
    labels: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 200,
    seed: int = 20261217,
) -> Tuple[float, float]:
    """Stratified bootstrap 95% CI (lo_pct, hi_pct) for EER."""
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size < 2 or neg.size < 2:
        return float("nan"), float("nan")
    rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
    eers: List[float] = []
    for _ in range(int(n_boot)):
        bp = pos[rng.randint(0, pos.size, size=pos.size)]
        bn = neg[rng.randint(0, neg.size, size=neg.size)]
        by = np.concatenate([np.ones(pos.size, dtype=np.int32), np.zeros(neg.size, dtype=np.int32)])
        bs = np.concatenate([bp, bn])
        fpr, tpr, _ = roc_curve(by, bs, pos_label=1)
        eer = float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)) * 100.0
        eers.append(eer)
    return round(float(np.percentile(eers, 2.5)), 4), round(float(np.percentile(eers, 97.5)), 4)


def compute_metrics_with_tau(
    labels: np.ndarray,
    scores: np.ndarray,
    ref_thresh: Optional[float] = None,
    compute_bootstrap_ci: bool = False,
) -> Dict[str, object]:
    """Compute full verification metrics (including tau_far1, n_pos/n_neg, 95% CIs, low_n_warning)."""
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    low_n_warn = bool(n_pos < LOW_N_POS_THRESHOLD)
    if y.size == 0 or n_pos == 0 or n_neg == 0:
        out: Dict[str, object] = {
            "eer": float("nan"),
            "eer_thresh": float("nan"),
            "minDCF05": float("nan"),
            "minDCF01": float("nan"),
            "far_at_tar95": float("nan"),
            "frr_at_far1": float("nan"),
            "tau_far1": float("nan"),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "low_n_warning": low_n_warn,
            "eer_ci95_lo": float("nan"),
            "eer_ci95_hi": float("nan"),
            "far_at_tar95_ci95_lo": float("nan"),
            "far_at_tar95_ci95_hi": float("nan"),
            "frr_at_far1_ci95_lo": float("nan"),
            "frr_at_far1_ci95_hi": float("nan"),
        }
        if ref_thresh is not None:
            out["abs_delta_tau"] = float("nan")
        return out
    fpr, tpr, thresholds = roc_curve(y, s, pos_label=1)
    out = dict(_metrics_from_roc(fpr, tpr, thresholds, ref_thresh=ref_thresh))
    out["n_pos"] = n_pos
    out["n_neg"] = n_neg
    out["low_n_warning"] = low_n_warn
    if compute_bootstrap_ci and n_pos <= 5000 and (n_pos + n_neg) <= 200_000:
        eer_lo, eer_hi = bootstrap_eer_ci_95(y, s)
    else:
        eer_lo, eer_hi = wilson_ci_95((float(out["eer"]) / 100.0) * n_pos, n_pos)
    far95_lo, far95_hi = wilson_ci_95((float(out["far_at_tar95"]) / 100.0) * n_neg, n_neg)
    frr1_lo, frr1_hi = wilson_ci_95((float(out["frr_at_far1"]) / 100.0) * n_pos, n_pos)
    out["eer_ci95_lo"] = eer_lo
    out["eer_ci95_hi"] = eer_hi
    out["far_at_tar95_ci95_lo"] = far95_lo
    out["far_at_tar95_ci95_hi"] = far95_hi
    out["frr_at_far1_ci95_lo"] = frr1_lo
    out["frr_at_far1_ci95_hi"] = frr1_hi
    return out


def score_pooled_varlen(
    bucket_scores_and_labels: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, object]:
    """THE #1 Production VarLen Metric: Pooled Mixed-Length Single-Threshold Scoring.

    Args:
        bucket_scores_and_labels: Ordered mapping {bucket_name: (scores, labels)}
            where scores is 1D float array and labels is 1D {0, 1} int array.

    Returns:
        Dict with pooled_eer_pct, pooled_mindcf05, pooled_mindcf01, pooled_far_at_tar95_pct,
        pooled_frr_at_far1_pct, tau_global_eer, tau_global_far1, total_trials, and
        per_bucket_at_global_tau reporting exact FRR/FAR under the ONE global threshold.
    """
    valid_scores: List[np.ndarray] = []
    valid_labels: List[np.ndarray] = []
    normalized_buckets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for bname, (sc, lb) in bucket_scores_and_labels.items():
        s_arr = np.asarray(sc, dtype=np.float64).reshape(-1)
        y_arr = np.asarray(lb, dtype=np.int32).reshape(-1)
        if s_arr.size != y_arr.size:
            raise ValueError(f"Bucket {bname}: scores len {s_arr.size} != labels len {y_arr.size}")
        normalized_buckets[bname] = (s_arr, y_arr)
        if s_arr.size > 0:
            valid_scores.append(s_arr)
            valid_labels.append(y_arr)

    if not valid_scores:
        return {
            "pooled_eer_pct": float("nan"),
            "pooled_mindcf05": float("nan"),
            "pooled_mindcf01": float("nan"),
            "pooled_far_at_tar95_pct": float("nan"),
            "pooled_frr_at_far1_pct": float("nan"),
            "tau_global_eer": float("nan"),
            "tau_global_far1": float("nan"),
            "total_trials": 0,
            "total_pos": 0,
            "total_neg": 0,
            "per_bucket_at_global_tau": {},
        }

    all_scores = np.concatenate(valid_scores, axis=0)
    all_labels = np.concatenate(valid_labels, axis=0)
    n_pos_tot = int(np.sum(all_labels == 1))
    n_neg_tot = int(np.sum(all_labels == 0))

    m = compute_metrics_with_tau(all_labels, all_scores)
    tau_eer = float(m["eer_thresh"])
    tau_far1 = float(m["tau_far1"])

    per_bucket: Dict[str, Dict[str, object]] = {}
    for bname, (s_arr, y_arr) in normalized_buckets.items():
        n_tr = int(y_arr.size)
        pos_mask = y_arr == 1
        neg_mask = y_arr == 0
        n_p = int(np.sum(pos_mask))
        n_n = int(np.sum(neg_mask))
        if n_p > 0 and np.isfinite(tau_eer):
            frr_eer = round(float(np.mean(s_arr[pos_mask] < tau_eer) * 100.0), 4)
            frr_f1 = round(float(np.mean(s_arr[pos_mask] < tau_far1) * 100.0), 4)
        else:
            frr_eer = float("nan")
            frr_f1 = float("nan")
        if n_n > 0 and np.isfinite(tau_eer):
            far_eer = round(float(np.mean(s_arr[neg_mask] >= tau_eer) * 100.0), 4)
            far_f1 = round(float(np.mean(s_arr[neg_mask] >= tau_far1) * 100.0), 4)
        else:
            far_eer = float("nan")
            far_f1 = float("nan")

        bm = (
            compute_metrics_with_tau(y_arr, s_arr)
            if (n_p > 0 and n_n > 0)
            else {"eer": float("nan"), "eer_thresh": float("nan")}
        )
        per_bucket[bname] = {
            "n_trials": n_tr,
            "n_pos": n_p,
            "n_neg": n_n,
            "low_n_warning": bool(n_p < LOW_N_POS_THRESHOLD),
            "frr_at_global_eer": frr_eer,
            "far_at_global_eer": far_eer,
            "frr_at_global_far1": frr_f1,
            "far_at_global_far1": far_f1,
            "bucket_eer_pct": bm["eer"],
            "bucket_eer_ci95_lo": bm.get("eer_ci95_lo", float("nan")),
            "bucket_eer_ci95_hi": bm.get("eer_ci95_hi", float("nan")),
            "bucket_tau_eer": bm["eer_thresh"],
        }

    return {
        "pooled_eer_pct": m["eer"],
        "pooled_mindcf05": m["minDCF05"],
        "pooled_mindcf01": m["minDCF01"],
        "pooled_far_at_tar95_pct": m["far_at_tar95"],
        "pooled_frr_at_far1_pct": m["frr_at_far1"],
        "tau_global_eer": round(tau_eer, 6) if np.isfinite(tau_eer) else float("nan"),
        "tau_global_far1": round(tau_far1, 6) if np.isfinite(tau_far1) else float("nan"),
        "total_trials": int(all_labels.size),
        "total_pos": n_pos_tot,
        "total_neg": n_neg_tot,
        "per_bucket_at_global_tau": per_bucket,
    }


def assign_natural_duration_bin(dur_sec: float) -> str:
    """Map an active duration (seconds) into one of the 6 natural duration bins."""
    d = float(dur_sec)
    for lbl, lo, hi in NATURAL_ACTIVE_BINS:
        if lo <= d < hi:
            return lbl
    return ">=8.0s"


def score_natural_duration_bins(
    trials: Sequence[Tuple[int, str, str]],
    embs_enroll: Dict[str, np.ndarray],
    embs_test: Dict[str, np.ndarray],
    key_to_active_dur: Dict[str, float],
    enroll_groups: Optional[Dict[str, List[str]]] = None,
    bin_side: str = "test",
) -> Dict[str, object]:
    """Natural Active-Duration Binned Scoring (zero artificial chopping) + Pooled Single-Threshold."""
    binned_trials: Dict[str, List[Tuple[int, str, str]]] = {lbl: [] for lbl, _, _ in NATURAL_ACTIVE_BINS}
    for lab, k1, k2 in trials:
        if bin_side == "min" and k1 in key_to_active_dur and k2 in key_to_active_dur:
            d = min(key_to_active_dur[k1], key_to_active_dur[k2])
        else:
            d = key_to_active_dur.get(k2, 0.0)
        binned_trials[assign_natural_duration_bin(d)].append((lab, k1, k2))

    bucket_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    per_bin_metrics: Dict[str, Dict[str, object]] = {}
    for lbl, _, _ in NATURAL_ACTIVE_BINS:
        tr = binned_trials[lbl]
        sc, lb = compute_scores_for_trials(tr, embs_enroll, embs_test, enroll_groups=enroll_groups)
        bucket_scores[lbl] = (sc, lb)
        m = compute_metrics_with_tau(lb, sc)
        m.pop("tau_far1", None)
        per_bin_metrics[lbl] = {
            **m,
            "n_trials": int(lb.size),
            "n_pos": int(np.sum(lb == 1)),
            "n_neg": int(np.sum(lb == 0)),
        }

    pooled = score_pooled_varlen(bucket_scores)
    return {
        "per_bin": per_bin_metrics,
        "pooled": pooled,
    }


def score_cartesian_enroll_test(
    enroll_spks: Sequence[str],
    enroll_groups: Dict[str, List[str]],
    test_utts: Sequence[str],
    test_utt2spk: Dict[str, str],
    embs_enroll: Dict[str, np.ndarray],
    embs_test: Dict[str, np.ndarray],
    chunk_test: int = 2000,
    n_bins: int = 400_000,
    exact_pair_limit: int = 2_000_000,
) -> Dict[str, float]:
    """Exact, memory-safe chunked matrix scoring for huge Cartesian protocols (e.g. KeSpeech 87.5M).

    For <= 2M pairs, runs exact roc_curve directly. For larger Cartesian products, computes exact
    E_enroll @ E_test.T in chunks and accumulates exact positive scores + a 400k-bin negative
    histogram on [-1.0001, 1.0001] (bin width 5e-6) so EER / minDCF / FAR@TAR95 / FRR@FAR1 are
    exact to < 5e-5 with < 100 MB RAM.
    """
    valid_en_spks: List[str] = []
    en_vecs: List[np.ndarray] = []
    for spk in enroll_spks:
        members = enroll_groups.get(spk, [])
        vecs = [embs_enroll[u] for u in members if u in embs_enroll]
        if vecs:
            v = np.mean(vecs, axis=0)
            nrm = float(np.linalg.norm(v))
            if nrm > 0:
                valid_en_spks.append(spk)
                en_vecs.append((v / nrm).astype(np.float32))

    valid_te_utts = [u for u in test_utts if u in embs_test]
    if not valid_en_spks or not valid_te_utts:
        return {
            "eer": float("nan"),
            "eer_thresh": float("nan"),
            "minDCF05": float("nan"),
            "minDCF01": float("nan"),
            "far_at_tar95": float("nan"),
            "frr_at_far1": float("nan"),
            "total_trials": 0,
            "n_pos": 0,
            "n_neg": 0,
        }

    spk_to_row = {s: i for i, s in enumerate(valid_en_spks)}
    E_en = np.stack(en_vecs, axis=0)  # (N_en, D)
    n_en = E_en.shape[0]
    n_te = len(valid_te_utts)
    total_pairs = n_en * n_te

    if total_pairs <= int(exact_pair_limit):
        E_te = np.stack([embs_test[u] for u in valid_te_utts], axis=0).astype(np.float32)
        S = (E_en @ E_te.T).astype(np.float64)
        Y = np.zeros((n_en, n_te), dtype=np.int32)
        for j, u in enumerate(valid_te_utts):
            r = spk_to_row.get(test_utt2spk.get(u, ""))
            if r is not None:
                Y[r, j] = 1
        m = compute_metrics_with_tau(Y.ravel(), S.ravel())
        m.pop("tau_far1", None)
        m["total_trials"] = int(total_pairs)
        m["n_pos"] = int(Y.sum())
        m["n_neg"] = int(total_pairs - int(Y.sum()))
        return m

    lo_edge, hi_edge = -1.0001, 1.0001
    scale = float(n_bins) / (hi_edge - lo_edge)
    neg_hist = np.zeros(n_bins, dtype=np.int64)
    pos_scores_chunks: List[np.ndarray] = []

    for start in range(0, n_te, chunk_test):
        end = min(n_te, start + chunk_test)
        u_chunk = valid_te_utts[start:end]
        E_te_c = np.stack([embs_test[u] for u in u_chunk], axis=0).astype(np.float32)
        S = E_en @ E_te_c.T

        pos_rows: List[int] = []
        pos_cols: List[int] = []
        for j, u in enumerate(u_chunk):
            r = spk_to_row.get(test_utt2spk.get(u, ""))
            if r is not None:
                pos_rows.append(r)
                pos_cols.append(j)
        if pos_rows:
            pr = np.asarray(pos_rows, dtype=np.int32)
            pc = np.asarray(pos_cols, dtype=np.int32)
            p_sc = S[pr, pc].astype(np.float64)
            pos_scores_chunks.append(p_sc)

        b_all = np.clip(((S.ravel() - lo_edge) * scale).astype(np.int64), 0, n_bins - 1)
        neg_hist += np.bincount(b_all, minlength=n_bins)
        if pos_rows:
            b_pos = np.clip(((p_sc - lo_edge) * scale).astype(np.int64), 0, n_bins - 1)
            neg_hist -= np.bincount(b_pos, minlength=n_bins)

    if not pos_scores_chunks:
        return {
            "eer": float("nan"),
            "eer_thresh": float("nan"),
            "minDCF05": float("nan"),
            "minDCF01": float("nan"),
            "far_at_tar95": float("nan"),
            "frr_at_far1": float("nan"),
            "total_trials": int(total_pairs),
            "n_pos": 0,
            "n_neg": int(total_pairs),
        }

    pos_scores = np.concatenate(pos_scores_chunks, axis=0)
    n_pos = int(pos_scores.size)
    n_neg = int(neg_hist.sum())

    b_pos_all = np.clip(((pos_scores - lo_edge) * scale).astype(np.int64), 0, n_bins - 1)
    pos_hist = np.bincount(b_pos_all, minlength=n_bins)

    tp_cum = np.cumsum(pos_hist[::-1], dtype=np.float64)
    fp_cum = np.cumsum(neg_hist[::-1], dtype=np.float64)
    tpr = np.concatenate([[0.0], tp_cum / float(n_pos)])
    fpr = np.concatenate([[0.0], fp_cum / float(n_neg)])
    edges = np.linspace(lo_edge, hi_edge, n_bins + 1, dtype=np.float64)
    thresholds = edges[::-1]

    m = _metrics_from_roc(fpr, tpr, thresholds)
    m.pop("tau_far1", None)
    m["total_trials"] = int(n_pos + n_neg)
    m["n_pos"] = n_pos
    m["n_neg"] = n_neg
    return m


# ---------------------------------------------------------------------------
# Zero-Leakage Dataset Loaders: KeSpeech_SV, Samromur_Child, 9.13, 9.28
# ---------------------------------------------------------------------------
def load_kespeech_sv_protocol(
    kespeech_root: Path = KESPEECH_ROOT,
    subset: str = "eval_combined",
    max_spks: int = 0,
) -> Dict[str, object]:
    """Load official KeSpeech SpeakerVeri eval protocol (eval_combined or eval_subdialect-mandarin).

    Verified 100% Cartesian product: enroll_spks x test_utts with target=1 iff enroll_spk == test_utt2spk[utt].
    Never reads training splits; avoids loading 2.5GB trials text file into RAM.
    """
    subset_dirs = {
        "eval_combined": ("enroll_phase1-phase2", "test_phase1-phase2"),
        "eval_subdialect-mandarin": ("enroll_phase1_subdialect", "test_phase2_mandarin"),
    }
    if subset not in subset_dirs:
        raise ValueError(f"Unsupported KeSpeech subset: {subset}")
    en_sub, te_sub = subset_dirs[subset]
    base = Path(kespeech_root) / "Tasks" / "SpeakerVeri" / subset
    en_dir = base / en_sub
    te_dir = base / te_sub
    if not (en_dir / "wav.scp").exists() or not (te_dir / "wav.scp").exists():
        return {
            "subset": subset,
            "enroll_spks": [],
            "enroll_groups": {},
            "test_utts": [],
            "test_utt2spk": {},
            "wav_map": {},
        }

    wav_map: Dict[str, Path] = {}
    for d in (en_dir, te_dir):
        for ln in (d / "wav.scp").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) == 2:
                p = Path(parts[1])
                if not p.is_absolute():
                    p = Path(kespeech_root) / p
                wav_map[parts[0]] = p

    enroll_groups: Dict[str, List[str]] = {}
    enroll_spks: List[str] = []
    for ln in (en_dir / "spk2utt").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2:
            spk = parts[0]
            utts = [u for u in parts[1:] if u in wav_map]
            if utts:
                enroll_spks.append(spk)
                enroll_groups[spk] = utts

    test_utt2spk: Dict[str, str] = {}
    test_utts: List[str] = []
    for ln in (te_dir / "utt2spk").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2 and parts[0] in wav_map:
            test_utts.append(parts[0])
            test_utt2spk[parts[0]] = parts[1]

    if max_spks > 0 and len(enroll_spks) > max_spks:
        enroll_spks = enroll_spks[:max_spks]
        spk_set = set(enroll_spks)
        enroll_groups = {s: enroll_groups[s] for s in enroll_spks}
        test_utts = [u for u in test_utts if test_utt2spk[u] in spk_set]
        test_utt2spk = {u: test_utt2spk[u] for u in test_utts}
        used = set(test_utts)
        for us in enroll_groups.values():
            used.update(us)
        wav_map = {k: v for k, v in wav_map.items() if k in used}

    return {
        "subset": subset,
        "enroll_spks": enroll_spks,
        "enroll_groups": enroll_groups,
        "test_utts": test_utts,
        "test_utt2spk": test_utt2spk,
        "wav_map": wav_map,
    }


def load_samromur_child_devtest(
    samromur_root: Path = SAMROMUR_ROOT,
) -> Dict[str, List[Path]]:
    """Zero-leakage Samromur_Child loader strictly reading dev + test ONLY (NEVER train)."""
    root = Path(samromur_root)
    spk_to_paths: Dict[str, List[Path]] = defaultdict(list)
    if not root.exists():
        return dict(spk_to_paths)

    allowed_splits = ("dev", "test")
    for split in allowed_splits:
        assert split != "train", "Zero-leak violation: Samromur train split is forbidden!"
        tsv = root / "files" / f"metadata_{split}.tsv"
        if not tsv.exists():
            continue
        lines = tsv.read_text(encoding="utf-8").splitlines()
        for ln in lines[1:]:
            cols = ln.split("\t")
            if len(cols) < 2:
                continue
            audio_id, spk_id = cols[0].strip(), cols[1].strip()
            p = root / "speech" / split / spk_id / f"{audio_id}.flac"
            assert "/speech/train/" not in str(p).replace("\\", "/"), f"Train leak detected: {p}"
            if p.exists():
                spk_to_paths[spk_id].append(p)
    return dict(spk_to_paths)


def load_nf_0913_classroom(root_0913: Path = NF_0913_ROOT) -> Dict[str, object]:
    """Load real classroom 9.13 frozen manifest (both redim_baseline_045 & redim_exploratory_060)."""
    root = Path(root_0913)
    fm_path = (
        root
        / "9 月业务课堂声纹与家长讲话的对照材料_cocktailasr_eval"
        / "处理与核验脚本"
        / "frozen_manifest.json"
    )
    audio_root = root / "音频" / "9 月业务课堂声纹与家长讲话的对照材料_interaction"
    if not fm_path.exists() or not audio_root.exists():
        return {"available": False, "arms": {}, "wav_map": {}}

    wav_by_name: Dict[str, Path] = {p.name: p for p in audio_root.rglob("*.wav")}
    fm = json.loads(fm_path.read_text(encoding="utf-8"))
    wav_map: Dict[str, Path] = {}
    arms_out: Dict[str, Dict[str, object]] = {}

    for arm_name, arm_data in fm.get("arms", {}).items():
        galleries: Dict[str, List[str]] = {}
        for sid, rinfo in arm_data.get("registration", {}).items():
            g_keys: List[str] = []
            for g in rinfo.get("gallery", []):
                bn = Path(g.get("remote_wav") or g.get("local_wav") or "").name
                if bn in wav_by_name:
                    k = f"nf0913::{sid}::{bn}"
                    wav_map[k] = wav_by_name[bn]
                    g_keys.append(k)
            if g_keys:
                galleries[sid] = g_keys

        probes_out: List[Dict[str, object]] = []
        for pr in arm_data.get("probes", []):
            sid = pr["session_id"]
            bn = Path(pr.get("remote_wav") or pr.get("local_wav") or "").name
            if bn not in wav_by_name:
                continue
            k = f"nf0913::{sid}::{bn}"
            wav_map[k] = wav_by_name[bn]
            probes_out.append({
                "key": k,
                "session_id": sid,
                "record_id": pr.get("record_id", ""),
                "file_id": pr.get("file_id", ""),
                "binary": pr.get("binary", ""),
                "manual_case": pr.get("manual_case", ""),
                "used_duration_sec": float(pr.get("used_duration_sec") or 0.0),
            })

        arms_out[arm_name] = {
            "galleries": galleries,
            "probes": probes_out,
        }

    return {"available": True, "arms": arms_out, "wav_map": wav_map}


def evaluate_nf_0913_classroom(
    spec_0913: Dict[str, object],
    embs_map: Dict[str, np.ndarray],
    thresholds: Sequence[float] = (0.40, 0.45),
) -> Dict[str, object]:
    """Compute exact 9.13 student pass rate, non-student/parent/echo reject rate, AUC & EER."""
    if not spec_0913.get("available"):
        return {"available": False}

    out: Dict[str, object] = {"available": True, "arms": {}}
    for arm_name, arm in spec_0913["arms"].items():
        centroids: Dict[str, np.ndarray] = {}
        for sid, g_keys in arm["galleries"].items():
            vecs = [embs_map[k] for k in g_keys if k in embs_map]
            if vecs:
                c = np.mean(vecs, axis=0)
                centroids[sid] = c / max(float(np.linalg.norm(c)), 1e-8)

        pos_scores: List[float] = []
        neg_scores: List[float] = []
        case_scores: Dict[str, List[float]] = defaultdict(list)
        n_excluded = 0

        for pr in arm["probes"]:
            sid = pr["session_id"]
            k = pr["key"]
            if sid not in centroids or k not in embs_map:
                continue
            sc = float(np.dot(centroids[sid], embs_map[k]))
            case_lbl = str(pr.get("manual_case") or "unknown")
            case_scores[case_lbl].append(sc)
            b = str(pr.get("binary") or "")
            if b == "学生":
                pos_scores.append(sc)
            elif b == "非学生":
                neg_scores.append(sc)
            else:
                n_excluded += 1

        y = np.asarray([1] * len(pos_scores) + [0] * len(neg_scores), dtype=np.int32)
        s = np.asarray(pos_scores + neg_scores, dtype=np.float64)
        if len(pos_scores) > 0 and len(neg_scores) > 0:
            auc = round(float(roc_auc_score(y, s)), 6)
            m = compute_metrics_with_tau(y, s)
            tau_eer = float(m["eer_thresh"])
            stu_pass_eer = round(float(np.mean(np.asarray(pos_scores) >= tau_eer) * 100.0), 4)
            non_rej_eer = round(float(np.mean(np.asarray(neg_scores) < tau_eer) * 100.0), 4)
            margin = round(float(min(pos_scores) - max(neg_scores)), 6)
        else:
            auc = float("nan")
            m = {"eer": float("nan"), "eer_thresh": float("nan"), "minDCF05": float("nan"), "minDCF01": float("nan")}
            stu_pass_eer = float("nan")
            non_rej_eer = float("nan")
            margin = float("nan")

        arm_res: Dict[str, object] = {
            "n_student": len(pos_scores),
            "n_nonstudent": len(neg_scores),
            "n_pos": len(pos_scores),
            "n_neg": len(neg_scores),
            "low_n_warning": bool(len(pos_scores) < LOW_N_POS_THRESHOLD),
            "eer_ci95_lo": m.get("eer_ci95_lo", float("nan")),
            "eer_ci95_hi": m.get("eer_ci95_hi", float("nan")),
            "n_excluded_audit": n_excluded,
            "auc": auc,
            "eer_pct": m["eer"],
            "eer_thresh": m["eer_thresh"],
            "student_pass_rate_at_eer_pct": stu_pass_eer,
            "nonstudent_reject_rate_at_eer_pct": non_rej_eer,
            "min_student_score": round(min(pos_scores), 6) if pos_scores else float("nan"),
            "mean_student_score": round(float(np.mean(pos_scores)), 6) if pos_scores else float("nan"),
            "max_nonstudent_score": round(max(neg_scores), 6) if neg_scores else float("nan"),
            "mean_nonstudent_score": round(float(np.mean(neg_scores)), 6) if neg_scores else float("nan"),
            "separation_margin": margin,
            "by_manual_case": {
                c: {
                    "n": len(vs),
                    "min": round(min(vs), 6),
                    "mean": round(float(np.mean(vs)), 6),
                    "max": round(max(vs), 6),
                }
                for c, vs in sorted(case_scores.items())
            },
        }
        for thr in thresholds:
            tag = f"{int(round(thr * 100)):03d}"
            sp = sum(x >= thr for x in pos_scores)
            nr = sum(x < thr for x in neg_scores)
            arm_res[f"student_pass_at_{tag}"] = f"{sp}/{len(pos_scores)}"
            arm_res[f"student_pass_rate_at_{tag}_pct"] = (
                round(100.0 * sp / len(pos_scores), 4) if pos_scores else float("nan")
            )
            arm_res[f"nonstudent_reject_at_{tag}"] = f"{nr}/{len(neg_scores)}"
            arm_res[f"nonstudent_reject_rate_at_{tag}_pct"] = (
                round(100.0 * nr / len(neg_scores), 4) if neg_scores else float("nan")
            )
            for cname, key_prefix in (("干扰人", "parent_reject"), ("回声/漏回声", "echo_reject")):
                cvals = case_scores.get(cname, [])
                if cvals:
                    cr = sum(x < thr for x in cvals)
                    arm_res[f"{key_prefix}_at_{tag}"] = f"{cr}/{len(cvals)}"
                    arm_res[f"{key_prefix}_rate_at_{tag}_pct"] = round(100.0 * cr / len(cvals), 4)
        out["arms"][arm_name] = arm_res
    return out


def load_nf_0928_classroom(root_0928: Path = NF_0928_ROOT) -> Dict[str, object]:
    """Load real classroom 9.28 sessions, frozen galleries, and post-enrollment test probes."""
    root = Path(root_0928)
    res_dir = root / "处理结果"
    audio_root = root / "音频" / "9 月 28 日课堂的声纹检查材料_interaction"
    if not res_dir.exists() or not audio_root.exists():
        return {"available": False, "galleries": {}, "probes": [], "wav_map": {}}

    wav_by_name: Dict[str, Path] = {p.name: p for p in audio_root.rglob("*.wav")}
    galleries: Dict[str, List[str]] = {}
    probes: List[Dict[str, object]] = []
    wav_map: Dict[str, Path] = {}

    for jf in sorted(res_dir.glob("*.result.json")):
        gf = Path(str(jf).replace(".result.json", ".gallery.json"))
        if not gf.exists():
            continue
        r = json.loads(jf.read_text(encoding="utf-8"))
        g = json.loads(gf.read_text(encoding="utf-8"))
        sid = r["session_id"]

        reg_names = set()
        g_keys: List[str] = []
        for c in g.get("clips", []):
            bn = Path(c.get("path", "")).name
            if bn in wav_by_name:
                reg_names.add(bn)
                k = f"nf0928::{sid}::{bn}"
                wav_map[k] = wav_by_name[bn]
                g_keys.append(k)
        if not g_keys:
            continue
        galleries[sid] = g_keys

        for pr in r.get("probes", []):
            fid = str(pr.get("file_id", ""))
            bn = f"{fid}.wav"
            if bn in reg_names or bn not in wav_by_name:
                continue
            k = f"nf0928::{sid}::{bn}"
            wav_map[k] = wav_by_name[bn]
            probes.append({
                "key": k,
                "session_id": sid,
                "file_id": fid,
                "analysis_status": str(pr.get("analysis_status") or ""),
                "decision": str(pr.get("decision") or ""),
                "llm_judge": str(pr.get("llm_judge") or ""),
                "used_duration_sec": float(pr.get("used_duration_sec") or 0.0),
            })

    return {"available": True, "galleries": galleries, "probes": probes, "wav_map": wav_map}


def classify_nf_0928_probe_gt(probe: Dict[str, object]) -> str:
    """Classify an nf_0928 probe into verified_student vs contaminated/unreviewed buckets (C-P1-1)."""
    status = str(probe.get("analysis_status") or "").strip()
    decision = str(probe.get("decision") or "").strip()
    llm_judge = str(probe.get("llm_judge") or "").strip()
    if status in ("no_speech", "insufficient_speech"):
        return "contaminated_no_speech_or_insuff"
    if decision == "auto_accept_before_registration" or status.startswith("not_analyzed"):
        return "unreviewed_auto_accept"
    if status == "multi_speaker":
        return "multi_speaker_overlap"
    if status == "single_speaker" and decision == "accept":
        return "verified_student"
    if status == "single_speaker" and decision == "reject_mismatch" and llm_judge == "正确/正确":
        return "verified_student"
    return "unverified_reject_mismatch"


def evaluate_nf_0928_classroom(
    spec_0928: Dict[str, object],
    embs_enroll: Dict[str, np.ndarray],
    embs_test: Dict[str, np.ndarray],
    key_to_active_dur: Dict[str, float],
    thresholds: Sequence[float] = (0.40, 0.45),
) -> Dict[str, object]:
    """Evaluate 9.28 natural-duration binned verification with BOTH nf_0928_clean (verified student
    positives only) and legacy nf_0928_raw (all probes, kept at top-level for backward compatibility)."""
    if not spec_0928.get("available"):
        return {"available": False}

    galleries: Dict[str, List[str]] = spec_0928["galleries"]
    probes: List[Dict[str, object]] = spec_0928["probes"]

    centroids: Dict[str, np.ndarray] = {}
    for sid, g_keys in galleries.items():
        vecs = [embs_enroll[k] for k in g_keys if k in embs_enroll]
        if vecs:
            c = np.mean(vecs, axis=0)
            centroids[sid] = c / max(float(np.linalg.norm(c)), 1e-8)

    valid_sids = sorted(centroids.keys())
    if len(valid_sids) < 2:
        return {"available": False}

    def _score_probe_subset(sub_probes: Sequence[Dict[str, object]]) -> Tuple[Dict[str, Dict[str, object]], Dict[str, object], int]:
        b_trials: Dict[str, List[Tuple[int, str, str]]] = {lbl: [] for lbl, _, _ in NATURAL_ACTIVE_BINS}
        b_own: Dict[str, List[float]] = {lbl: [] for lbl, _, _ in NATURAL_ACTIVE_BINS}
        for pr in sub_probes:
            sid = pr["session_id"]
            k = pr["key"]
            if sid not in centroids or k not in embs_test:
                continue
            act_dur = key_to_active_dur.get(k, 0.0)
            b_lbl = assign_natural_duration_bin(act_dur)
            own_sc = float(np.dot(centroids[sid], embs_test[k]))
            b_own[b_lbl].append(own_sc)
            for cand_sid in valid_sids:
                b_trials[b_lbl].append((1 if cand_sid == sid else 0, cand_sid, k))

        b_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        p_bin: Dict[str, Dict[str, object]] = {}
        for lbl, _, _ in NATURAL_ACTIVE_BINS:
            sc, lb = compute_scores_for_trials(b_trials[lbl], centroids, embs_test)
            b_scores[lbl] = (sc, lb)
            m = compute_metrics_with_tau(lb, sc)
            m.pop("tau_far1", None)
            own = b_own[lbl]
            row: Dict[str, object] = {
                "n_clips": len(own),
                "n_trials": int(lb.size),
                "mean_own_score": round(float(np.mean(own)), 6) if own else float("nan"),
                **m,
            }
            for thr in thresholds:
                tag = f"{int(round(thr * 100)):03d}"
                row[f"pass_rate_at_{tag}_pct"] = (
                    round(100.0 * sum(x >= thr for x in own) / len(own), 4) if own else float("nan")
                )
            p_bin[lbl] = row
        return p_bin, score_pooled_varlen(b_scores), sum(len(v) for v in b_own.values())

    clean_probes: List[Dict[str, object]] = []
    gt_counts_all: Dict[str, int] = defaultdict(int)
    gt_counts_lt05: Dict[str, int] = defaultdict(int)
    insuff_scores: List[float] = []
    rej_correct_scores: List[float] = []

    for pr in probes:
        sid = pr["session_id"]
        k = pr["key"]
        if sid not in centroids or k not in embs_test:
            continue
        act_dur = key_to_active_dur.get(k, 0.0)
        cat = classify_nf_0928_probe_gt(pr)
        gt_counts_all[cat] += 1
        if act_dur < 0.5:
            gt_counts_lt05[cat] += 1
        if cat == "verified_student":
            clean_probes.append(pr)

        own_sc = float(np.dot(centroids[sid], embs_test[k]))
        if pr["analysis_status"] == "insufficient_speech":
            insuff_scores.append(own_sc)
        if pr["decision"] == "reject_mismatch" and pr["llm_judge"] == "正确/正确":
            rej_correct_scores.append(own_sc)

    raw_per_bin, raw_pooled, raw_n = _score_probe_subset(probes)
    clean_per_bin, clean_pooled, clean_n = _score_probe_subset(clean_probes)

    def _rescue_summary(vals: List[float]) -> Dict[str, object]:
        res: Dict[str, object] = {
            "n": len(vals),
            "mean_score": round(float(np.mean(vals)), 6) if vals else float("nan"),
            "min_score": round(min(vals), 6) if vals else float("nan"),
        }
        for thr in thresholds:
            tag = f"{int(round(thr * 100)):03d}"
            p = sum(x >= thr for x in vals)
            res[f"pass_at_{tag}"] = f"{p}/{len(vals)}"
            res[f"pass_rate_at_{tag}_pct"] = round(100.0 * p / len(vals), 4) if vals else float("nan")
        return res

    return {
        "available": True,
        "n_sessions": len(valid_sids),
        "n_probes": raw_n,
        "per_active_bin": raw_per_bin,
        "pooled_cross_session": raw_pooled,
        "nf_0928_raw": {
            "n_probes": raw_n,
            "per_active_bin": raw_per_bin,
            "pooled_cross_session": raw_pooled,
        },
        "nf_0928_clean": {
            "n_probes": clean_n,
            "per_active_bin": clean_per_bin,
            "pooled_cross_session": clean_pooled,
        },
        "probe_gt_breakdown": {
            "all": dict(gt_counts_all),
            "lt_0.5s": dict(gt_counts_lt05),
        },
        "insufficient_speech_rescue": _rescue_summary(insuff_scores),
        "reject_correct_rescue": _rescue_summary(rej_correct_scores),
    }


# ---------------------------------------------------------------------------
# C-P1-2: 50kids Clean vs Dirty / Language Subset Partitioning
# ---------------------------------------------------------------------------
def classify_50kids_clip_quality(wav_path: Path) -> Dict[str, object]:
    """Classify a 50kids test clip via its companion *_student_content.txt metadata."""
    p = Path(wav_path)
    txt_p = p.with_name(p.stem + "_student_content.txt")
    txt = txt_p.read_text(encoding="utf-8", errors="ignore").strip() if txt_p.exists() else ""
    low = txt.lower()
    if low in ("", "nan", "none", "null"):
        return {"content_category": "nan_or_empty", "is_clean": False, "text": txt}
    has_zh = bool(re.search(r"[一-鿿]", txt))
    has_en = bool(re.search(r"[A-Za-z]", txt))
    has_digit = bool(re.search(r"[0-9]", txt))
    if has_zh and has_en:
        cat = "code_switch"
        is_clean = True
    elif has_en:
        cat = "en_only"
        is_clean = True
    elif has_zh:
        cat = "zh_only"
        is_clean = True
    elif has_digit:
        cat = "digits_valid"
        is_clean = True
    else:
        cat = "punct_only"
        is_clean = False
    return {"content_category": cat, "is_clean": is_clean, "text": txt}


def partition_50kids_trials(
    trials: Sequence[Tuple[int, str, str]],
    test_map: Dict[str, Path],
    active_durs: Optional[Dict[str, float]] = None,
    min_clean_active_sec: float = 0.25,
) -> Tuple[Dict[str, List[Tuple[int, str, str]]], Dict[str, int]]:
    """Split 50kids trials into 50kids_full, 50kids_clean, language slices, and 50kids_dirty_or_nan."""
    key_meta: Dict[str, Dict[str, object]] = {}
    clip_counts: Dict[str, int] = defaultdict(int)
    for k, wav_p in test_map.items():
        info = classify_50kids_clip_quality(wav_p)
        act_ok = True
        if active_durs is not None and k in active_durs:
            act_ok = float(active_durs[k]) >= float(min_clean_active_sec)
        is_clean = bool(info["is_clean"]) and act_ok
        cat = str(info["content_category"])
        key_meta[k] = {"is_clean": is_clean, "cat": cat, "act_ok": act_ok}
        clip_counts["full"] += 1
        clip_counts["clean" if is_clean else "dirty_or_nan"] += 1
        clip_counts[f"cat_{cat}"] += 1

    subsets: Dict[str, List[Tuple[int, str, str]]] = {
        "50kids_full": list(trials),
        "50kids_clean": [],
        "50kids_en_only": [],
        "50kids_zh_only": [],
        "50kids_code_switch": [],
        "50kids_dirty_or_nan": [],
    }
    for tr in trials:
        k2 = tr[2]
        m = key_meta.get(k2)
        if m is None:
            continue
        if m["is_clean"]:
            subsets["50kids_clean"].append(tr)
            if m["cat"] == "en_only":
                subsets["50kids_en_only"].append(tr)
            elif m["cat"] == "zh_only":
                subsets["50kids_zh_only"].append(tr)
            elif m["cat"] == "code_switch":
                subsets["50kids_code_switch"].append(tr)
        else:
            subsets["50kids_dirty_or_nan"].append(tr)
    return subsets, dict(clip_counts)


# ---------------------------------------------------------------------------
# Zero-Leakage ShrinkZCA Calibrator
# ---------------------------------------------------------------------------
class ShrinkZCACalibrator:
    """Applies pre-fit ShrinkZCA whitening & L2-normalization to speaker embeddings."""

    def __init__(
        self,
        mu: np.ndarray,
        whitening_matrix: np.ndarray,
        shrinkage: float = 0.7,
        power_alpha: float = 1.0,
        metadata: Optional[Dict[str, object]] = None,
    ):
        self.mu = np.asarray(mu, dtype=np.float64).reshape(-1)
        self.W = np.asarray(whitening_matrix, dtype=np.float64)
        if self.W.ndim != 2 or self.W.shape[0] != self.mu.shape[0] or self.W.shape[1] != self.mu.shape[0]:
            raise ValueError(f"Invalid ZCA shapes: mu={self.mu.shape}, W={self.W.shape}")
        self.shrinkage = float(shrinkage)
        self.power_alpha = float(power_alpha)
        self.metadata = metadata or {}

    @classmethod
    def load(cls, path: Path) -> "ShrinkZCACalibrator":
        data = np.load(str(path), allow_pickle=True)
        mu = data["mu"]
        W = data["whitening_matrix"]
        shrinkage = float(data["shrinkage"]) if "shrinkage" in data else 0.7
        power_alpha = float(data["power_alpha"]) if "power_alpha" in data else 1.0
        meta: Dict[str, object] = {}
        if "metadata_json" in data:
            try:
                meta = json.loads(str(data["metadata_json"].item()))
            except Exception:
                meta = {"raw": str(data["metadata_json"])}
        return cls(mu=mu, whitening_matrix=W, shrinkage=shrinkage, power_alpha=power_alpha, metadata=meta)

    def transform_matrix(self, embs: np.ndarray) -> np.ndarray:
        arr = np.asarray(embs, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] != self.mu.shape[0]:
            raise ValueError(f"Embedding dim {arr.shape[1]} != calibrator dim {self.mu.shape[0]}")
        out = (arr - self.mu[None, :]) @ self.W.T
        if abs(self.power_alpha - 1.0) > 1e-6:
            out = np.sign(out) * (np.abs(out) ** self.power_alpha)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        out = out / np.maximum(norms, 1e-8)
        return out.astype(np.float32)

    def transform_dict(self, embs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if not embs:
            return {}
        keys = list(embs.keys())
        mat = np.stack([embs[k] for k in keys], axis=0)
        cal = self.transform_matrix(mat)
        return {k: cal[i] for i, k in enumerate(keys)}
