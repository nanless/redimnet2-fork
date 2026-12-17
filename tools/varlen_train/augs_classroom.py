"""Metadata-aware acoustic augmentation for E1 (LM-1 matched) and E2-E4/V4 (Classroom).

Fixes verified by red-team audit:
  - O(1) PCM seek via sf.SoundFile instead of reading entire 13-min MUSAN WAVs.
  - Separates MUSAN noise / music / speech; speech mixes 3-5 tracks into true babble
    (plus explicit controlled 2-speaker near-field overlap at SIR 5-15 dB in V4).
  - Separates sim_rirs vs real_rirs vs farfield_rirs vs classroom_rirs: when
    enable_classroom_channel=False (E1), uses sim_rirs ONLY at p_rev=0.14.
  - A-P0-1: Removes the blanket stage3_gentle_long >=2.0s early return; replaces with
    a mild-but-real long-clip profile keeping RTC digital zero (p=0.12, max_frac=0.50),
    mild codec/AGC/low-SNR (p=0.15), mild far-field RIR (p=0.25), 2-speaker near-field
    overlap (p=0.08, SIR 5-15 dB), and simulated tablet AEC residual echo (p=0.08).
  - A-P0-2: Supports aug_file_lists_v4.json stratified small/medium/large sim_rirs +
    real_rirs + farfield_rirs + shuffled classroom_rirs, with 1.2s RIR tail retention
    and parametric far-field Schroeder RIR fallback when disk RIRs are absent.
  - NO wide same-speaker speed/pitch perturbation (protects vocal-tract identity).
"""

from __future__ import annotations

import json
import math
import pickle
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
from scipy import signal

DEFAULT_AUG_CACHE = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/aug_file_lists.json")
DEFAULT_V4_AUG_CACHE = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index/aug_file_lists_v4.json")
DEFAULT_MUSAN_ROOT = Path("/root/group-shared/voiceprint/data/wespeaker_data/raw/musan")
DEFAULT_SIM_RIR_ROOT = Path("/root/group-shared/voiceprint/data/wespeaker_data/raw/rirs/simulated_rirs")
DEFAULT_CLASSROOM_RIR_LIST = Path("/root/data/lists/rir/rirs_monaural_16k_all_distances_20250527.list")


def _load_rir_array(path: Path, max_tail_samples: int = 19200) -> Optional[np.ndarray]:
    try:
        if path.suffix == ".pkl":
            with open(path, "rb") as f:
                obj = pickle.load(f)
            arr = obj["source_rir"] if isinstance(obj, dict) else obj
            rir = np.asarray(arr, dtype=np.float32).reshape(-1)
        else:
            rir, _ = sf.read(str(path), dtype="float32", always_2d=False)
            if rir.ndim > 1:
                rir = rir[:, 0]
        peak = float(np.max(np.abs(rir)))
        if peak < 1e-6:
            return None
        p_idx = int(np.argmax(np.abs(rir)))
        # Keep up to 1.20s tail (19200 @ 16kHz) so medium/large/real far-field RT60 0.6-1.2s is preserved
        rir = rir[max(0, p_idx - 16) : min(len(rir), p_idx + int(max_tail_samples))]
        norm = float(np.sqrt(np.sum(rir * rir)) + 1e-8)
        return (rir / norm).astype(np.float32)
    except Exception:
        return None


def _synthesize_farfield_rir(sr: int, rng: random.Random, rt60_lo: float = 0.45, rt60_hi: float = 1.15) -> np.ndarray:
    """Parametric Schroeder exponentially decaying diffuse far-field RIR fallback (1-5m room tail)."""
    rt60 = rng.uniform(rt60_lo, rt60_hi)
    n = max(int(round(0.25 * sr)), min(int(round(rt60 * 1.1 * sr)), int(round(1.20 * sr))))
    np_rng = np.random.default_rng(rng.randrange(1 << 60))
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Exponential decay to -60 dB at t=rt60 -> tau = rt60 / ln(1000)
    tau = max(rt60 / 6.907755, 0.05)
    env = np.exp(-t / tau).astype(np.float32)
    tail = np_rng.standard_normal(n).astype(np.float32) * env
    # Low-pass late tail (air absorption above 5 kHz)
    sos = signal.butter(2, min(4800.0 / (0.5 * sr), 0.95), btype="lowpass", output="sos")
    tail = signal.sosfilt(sos, tail).astype(np.float32)
    # Direct path + early reflections (far-field DRR ~ -2 to +4 dB)
    drr_db = rng.uniform(-2.0, 4.0)
    tail_rms = float(np.sqrt(np.mean(tail * tail) + 1e-12))
    tail = tail / max(tail_rms, 1e-6)
    rir = tail * (10.0 ** (-drr_db / 20.0)) / math.sqrt(float(n))
    rir[0] += 1.0
    for _ in range(rng.randint(3, 7)):
        d_s = rng.randint(max(1, int(0.005 * sr)), min(n - 1, int(0.045 * sr)))
        rir[d_s] += rng.uniform(-0.35, 0.35)
    norm = float(np.sqrt(np.sum(rir * rir)) + 1e-8)
    return (rir / norm).astype(np.float32)


def _read_random_segment_seek(path: Path, need_samples: int, rng: random.Random) -> Optional[np.ndarray]:
    """O(1) PCM seek slice — avoids reading full 3-13 minute MUSAN WAVs."""
    try:
        with sf.SoundFile(str(path), "r") as f:
            total = len(f)
            if total <= 0:
                return None
            if total >= need_samples:
                off = rng.randint(0, total - need_samples)
                f.seek(off)
                seg = f.read(need_samples, dtype="float32", always_2d=False)
            else:
                seg = f.read(total, dtype="float32", always_2d=False)
                if seg.ndim > 1:
                    seg = seg[:, 0]
                reps = (need_samples // max(len(seg), 1)) + 1
                seg = np.tile(seg, reps)[:need_samples]
            if seg.ndim > 1:
                seg = seg[:, 0]
            if len(seg) < need_samples:
                seg = np.pad(seg, (0, need_samples - len(seg)))
            return seg.astype(np.float32, copy=False)
    except Exception:
        return None


def _apply_biquad_bandlimit(wav: np.ndarray, sr: int, rng: random.Random) -> np.ndarray:
    nyq = 0.5 * sr
    y = wav
    if rng.random() < 0.70:
        hp = rng.uniform(80.0, 300.0)
        sos = signal.butter(2, hp / nyq, btype="highpass", output="sos")
        y = signal.sosfilt(sos, y).astype(np.float32)
    if rng.random() < 0.70:
        lp = rng.uniform(3400.0, 7000.0)
        sos = signal.butter(4, lp / nyq, btype="lowpass", output="sos")
        y = signal.sosfilt(sos, y).astype(np.float32)
    return y


def _apply_codec_agc_sim(wav: np.ndarray, sr: int, rng: random.Random) -> np.ndarray:
    y = wav.astype(np.float32)
    cutoff = rng.choice([3400.0, 4000.0, 5200.0, 6500.0])
    sos = signal.butter(4, cutoff / (0.5 * sr), btype="lowpass", output="sos")
    y = signal.sosfilt(sos, y).astype(np.float32)
    if rng.random() < 0.65:
        drive = rng.uniform(1.2, 2.6)
        rms = float(np.sqrt(np.mean(y * y) + 1e-8))
        y = (np.tanh((y / max(rms, 1e-4)) * (0.35 * drive)) * (rms / (0.35 * drive))).astype(np.float32)
    if rng.random() < 0.50:
        mu = rng.choice([127.0, 255.0])
        peak = float(np.max(np.abs(y)) + 1e-7)
        xn = np.clip(y / peak, -1.0, 1.0)
        enc = np.sign(xn) * np.log1p(mu * np.abs(xn)) / math.log1p(mu)
        q = np.round(enc * 64.0) / 64.0
        dec = np.sign(q) * (np.expm1(np.abs(q) * math.log1p(mu)) / mu)
        y = (dec * peak).astype(np.float32)
    return y


def apply_two_speaker_overlap(
    wav: np.ndarray,
    interferer_wav: np.ndarray,
    rng: random.Random,
    sir_db_lo: float = 5.0,
    sir_db_hi: float = 15.0,
    min_overlap_frac: float = 0.45,
    max_overlap_frac: float = 1.0,
    sr: int = 16000,
) -> np.ndarray:
    """Mix a single near-field competing speaker at positive SIR (5-15 dB) over 45%-100% of clip.

    Target speaker remains acoustically dominant (SIR >= 5 dB), modeling realistic classroom
    parent/teacher near-field vocal bleed without creating ambiguous 0 dB identity swaps.
    """
    n = len(wav)
    if n == 0 or interferer_wav is None or len(interferer_wav) == 0:
        return wav.astype(np.float32, copy=True)

    intf = np.asarray(interferer_wav, dtype=np.float32).reshape(-1)
    if len(intf) < n:
        reps = (n // max(len(intf), 1)) + 1
        intf = np.tile(intf, reps)[:n]
    elif len(intf) > n:
        off = rng.randint(0, len(intf) - n)
        intf = intf[off : off + n]

    ov_frac = rng.uniform(float(min_overlap_frac), float(max_overlap_frac))
    ov_len = max(min(n, int(round(0.15 * sr))), int(round(n * ov_frac)))
    ov_len = min(n, ov_len)
    start = rng.randint(0, max(0, n - ov_len))
    end = start + ov_len

    # Smooth 15ms edge taper on the interferer segment so no click transients occur
    seg_i = intf[start:end].copy()
    fade = min(int(round(0.015 * sr)), ov_len // 4)
    if fade > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32)))
        seg_i[:fade] *= ramp
        seg_i[-fade:] *= ramp[::-1]

    w_p = float(np.mean(wav[start:end] ** 2) + 1e-9)
    i_p = float(np.mean(seg_i * seg_i) + 1e-9)
    if i_p < 1e-9:
        return wav.astype(np.float32, copy=True)

    sir_db = rng.uniform(float(sir_db_lo), float(sir_db_hi))
    scale = math.sqrt(w_p / (i_p * (10.0 ** (sir_db / 10.0))))

    out = wav.astype(np.float32, copy=True)
    out[start:end] += scale * seg_i
    return out


def apply_tablet_aec_residual_echo(
    wav: np.ndarray,
    sr: int,
    rng: random.Random,
    far_end_wav: Optional[np.ndarray] = None,
    delay_ms_lo: float = 25.0,
    delay_ms_hi: float = 180.0,
    atten_db_lo: float = 10.0,
    atten_db_hi: float = 22.0,
) -> np.ndarray:
    """Simulate tablet speaker-to-mic AEC residual echo (delayed, attenuated, spectrally colored).

    Models imperfect acoustic echo cancellation on classroom tablets:
      1) Source is either self-echo (delayed wav) or far-end tablet speaker leak (if far_end_wav given),
      2) Tablet micro-speaker bandpass coloration (320-4200 Hz, lacking <300 Hz bass!),
      3) Mild speaker nonlinear saturation + short metallic comb reflections (12-45 ms),
      4) Delayed by 25-180 ms and attenuated by 10-22 dB relative to target speech RMS.
    """
    n = len(wav)
    if n < max(64, int(round(0.05 * sr))):
        return wav.astype(np.float32, copy=True)

    use_far = (far_end_wav is not None) and (len(far_end_wav) > 0) and (rng.random() < 0.50)
    if use_far:
        src = np.asarray(far_end_wav, dtype=np.float32).reshape(-1)
        if len(src) < n:
            reps = (n // max(len(src), 1)) + 1
            src = np.tile(src, reps)[:n]
        elif len(src) > n:
            off = rng.randint(0, len(src) - n)
            src = src[off : off + n]
    else:
        src = wav.astype(np.float32, copy=True)

    # 1) Tablet micro-speaker bandpass coloration (strong <300Hz rolloff + >4.2kHz rolloff)
    nyq = 0.5 * sr
    hp_hz = rng.uniform(320.0, 580.0)
    lp_hz = rng.uniform(3200.0, 4600.0)
    sos_bp = signal.butter(3, [hp_hz / nyq, min(lp_hz / nyq, 0.95)], btype="bandpass", output="sos")
    echo = signal.sosfilt(sos_bp, src).astype(np.float32)

    # 2) Mild nonlinear tablet speaker saturation (residual harmonic distortion AEC cannot cancel linearly)
    e_rms = float(np.sqrt(np.mean(echo * echo) + 1e-12))
    if e_rms < 1e-7:
        return wav.astype(np.float32, copy=True)
    drive = rng.uniform(1.4, 2.8)
    echo = (np.tanh((echo / e_rms) * (0.45 * drive)) * (e_rms / (0.45 * drive))).astype(np.float32)

    # 3) Short metallic comb / casing reflection taps (12-45 ms)
    comb = echo.copy()
    for _ in range(rng.randint(2, 3)):
        tap = rng.randint(int(round(0.012 * sr)), min(n - 1, int(round(0.045 * sr))))
        tap_gain = rng.uniform(0.20, 0.45) * rng.choice([-1.0, 1.0])
        if tap < n:
            comb[tap:] += tap_gain * echo[: n - tap]
    echo = comb

    # 4) Acoustic + DSP loop delay (25-180 ms, clamped to <= 35% of clip length for short 0.5s clips)
    max_delay = max(int(round(0.025 * sr)), min(int(round(delay_ms_hi * sr / 1000.0)), int(0.35 * n)))
    min_delay = min(int(round(delay_ms_lo * sr / 1000.0)), max_delay)
    delay = rng.randint(min_delay, max_delay)
    delayed = np.zeros(n, dtype=np.float32)
    if delay < n:
        delayed[delay:] = echo[: n - delay]

    w_rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    d_rms = float(np.sqrt(np.mean(delayed * delayed) + 1e-12))
    if d_rms < 1e-7:
        return wav.astype(np.float32, copy=True)

    atten_db = rng.uniform(float(atten_db_lo), float(atten_db_hi))
    scale = (w_rms / d_rms) * (10.0 ** (-atten_db / 20.0))
    return (wav + scale * delayed).astype(np.float32)


def apply_rtc_digital_zero(
    wav: np.ndarray,
    sr: int,
    rng: random.Random,
    min_frac: float = 0.05,
    max_frac: float = 0.35,
    min_dur_s: float = 0.75,
) -> np.ndarray:
    """Simulate RTC/AEC digital-zero frame dropouts by zeroing frame-aligned segments.

    Guarded to clips with duration >= min_dur_s (default 0.75s) so short 0.25-0.50s
    sole-vowel utterances are never wiped out. Pass max_frac=0.50 to cover RTC-50%.
    """
    n = len(wav)
    frame_samples = max(1, int(round(0.020 * sr)))  # 20ms RTC packet frame
    if n < max(int(round(min_dur_s * sr)), 2 * frame_samples):
        return wav.astype(np.float32, copy=True)

    frac = rng.uniform(float(min_frac), float(max_frac))
    target_zero = int(round(n * frac))
    target_zero = max(frame_samples, min(target_zero, int(math.floor(n * float(max_frac)))))
    n_segs = rng.randint(1, min(4, max(1, target_zero // frame_samples)))

    # Partition target_zero into n_segs chunk lengths (>= frame_samples each)
    seg_lens: List[int] = []
    rem = target_zero
    for k in range(n_segs):
        left = n_segs - k - 1
        max_here = rem - left * frame_samples
        if left == 0 or max_here <= frame_samples:
            ln = max(frame_samples, rem)
        else:
            ln = rng.randint(frame_samples, max_here)
        seg_lens.append(ln)
        rem -= ln

    out = wav.astype(np.float32, copy=True)
    # Place segments cleanly across non-overlapping slots so actual zero fraction stays in [min_frac, max_frac]
    occupied = np.zeros(n, dtype=bool)
    for ln in seg_lens:
        placed = False
        for _ in range(16):
            pos = rng.randint(0, max(0, n - ln))
            pos = (pos // frame_samples) * frame_samples
            end = min(n, pos + ln)
            if not occupied[pos:end].any():
                occupied[pos:end] = True
                placed = True
                break
        if not placed:
            # Deterministic fallback: pick first free gap
            free_idx = np.flatnonzero(~occupied)
            if len(free_idx) > 0:
                p0 = int(free_idx[0])
                occupied[p0 : min(n, p0 + ln)] = True

    out[occupied] = 0.0
    return out


def apply_whisper_low_rms(
    wav: np.ndarray,
    sr: int,
    rng: random.Random,
    target_dbfs_lo: float = -36.0,
    target_dbfs_hi: float = -26.0,
) -> np.ndarray:
    """Simulate genuine quiet-mic capture that survives per-utterance NormalizeAudio.

    Applies:
      1) Mild high-frequency spectral tilt (soft/whispered voice & distant mic rolloff),
      2) Active speech scaling to -36..-26 dBFS,
      3) Low-SNR (8-16 dB) colored room noise floor,
      4) 16-bit PCM quantization at the low capture level.
    """
    y = wav.astype(np.float32, copy=True)
    n = len(y)
    if n == 0:
        return y

    # Estimate active speech RMS from top 50% energy frames (fallback overall RMS)
    win = min(n, max(160, int(round(0.025 * sr))))
    hop = max(80, win // 2)
    if n >= win:
        n_frm = (n - win) // hop + 1
        idx = np.arange(0, n_frm * hop, hop)
        frames = np.lib.stride_tricks.sliding_window_view(y, win)[idx]
        f_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        thr = float(np.median(f_rms))
        active_rms = float(np.sqrt(np.mean(f_rms[f_rms >= thr] ** 2) + 1e-12))
    else:
        active_rms = float(np.sqrt(np.mean(y * y) + 1e-12))

    if active_rms < 1e-6:
        return y

    # 1) Mild high-frequency spectral tilt (1-pole low-pass tilt typical of soft/distant speech)
    if n >= 16:
        tilt_a = rng.uniform(0.20, 0.45)
        y = signal.lfilter([1.0 - tilt_a], [1.0, -tilt_a], y).astype(np.float32)
        if n >= win:
            frames_t = np.lib.stride_tricks.sliding_window_view(y, win)[idx]
            f_rms_t = np.sqrt(np.mean(frames_t * frames_t, axis=1) + 1e-12)
            thr_t = float(np.median(f_rms_t))
            active_rms = float(np.sqrt(np.mean(f_rms_t[f_rms_t >= thr_t] ** 2) + 1e-12))
        else:
            active_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
        if active_rms < 1e-6:
            return wav.astype(np.float32, copy=True)

    # 2) Scale active speech to -36..-26 dBFS
    target_db = rng.uniform(float(target_dbfs_lo), float(target_dbfs_hi))
    target_rms = 10.0 ** (target_db / 20.0)
    y = y * (target_rms / active_rms)

    # 3) Low-SNR (8-16 dB) colored room noise floor (survives NormalizeAudio)
    np_rng = np.random.default_rng(rng.randrange(1 << 60))
    noise = np_rng.standard_normal(n).astype(np.float32)
    if n >= 32:
        sos = signal.butter(2, min(2800.0 / (0.5 * sr), 0.95), btype="lowpass", output="sos")
        noise = signal.sosfilt(sos, noise).astype(np.float32)
    n_rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
    floor_db = target_db - rng.uniform(8.0, 16.0)
    floor_rms = 10.0 ** (floor_db / 20.0)
    y = y + noise * (floor_rms / max(n_rms, 1e-8))

    # 4) 16-bit PCM quantization at low capture level
    y = np.clip(y, -1.0, 1.0)
    y = (np.round(y * 32767.0) / 32767.0).astype(np.float32)
    return y


def apply_hann_edge_fade(wav: np.ndarray, tight_left: bool, tight_right: bool, sr: int = 16000, fade_ms: float = 8.0) -> np.ndarray:
    n_fade = min(int(round(fade_ms * sr / 1000.0)), len(wav) // 4)
    if n_fade <= 1:
        return wav
    out = wav.copy()
    half = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_fade, dtype=np.float32)))
    if tight_left:
        out[:n_fade] *= half
    if tight_right:
        out[-n_fade:] *= half[::-1]
    return out


def pass_short_waveform_gate(seg: np.ndarray, clip_rms_db: float, sr: int = 16000) -> bool:
    if len(seg) < int(0.25 * sr):
        return False
    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    seg_db = 20.0 * math.log10(max(rms, 1e-6))
    if seg_db < -45.0 or seg_db < (clip_rms_db - 10.0):
        return False
    win = 400
    hop = 160
    n_frm = max(1, (len(seg) - win) // hop + 1)
    idx = np.arange(0, n_frm * hop, hop)
    frames = np.lib.stride_tricks.sliding_window_view(seg, win)[idx]
    f_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(np.max(f_rms))
    if peak_rms < 1e-5:
        return False
    zcr = np.mean((frames[:, 1:] * frames[:, :-1]) < 0.0, axis=1)
    voiced = (f_rms >= 0.10 * peak_rms) & (zcr < 0.18)
    return float(np.mean(voiced)) >= 0.30


class ClassroomAugmentor:
    def __init__(
        self,
        musan_root: Optional[Path] = DEFAULT_MUSAN_ROOT,
        sim_rir_root: Optional[Path] = DEFAULT_SIM_RIR_ROOT,
        classroom_rir_list: Optional[Path] = DEFAULT_CLASSROOM_RIR_LIST,
        aug_cache: Optional[Path] = DEFAULT_AUG_CACHE,
        enable_classroom_channel: bool = True,
        stage3_gentle_long: bool = False,
        enable_v3_augs: bool = False,
        enable_v4_augs: bool = False,
        rtc_zero_prob: float = 0.25,
        rtc_zero_max_frac: float = 0.50,
        whisper_rms_prob: float = 0.20,
        overlap_prob: float = 0.08,
        aec_echo_prob: float = 0.08,
        long_rtc_zero_prob: float = 0.12,
        long_codec_prob: float = 0.15,
        long_whisper_prob: float = 0.15,
        long_reverb_prob: float = 0.25,
        long_overlap_prob: float = 0.08,
        long_aec_echo_prob: float = 0.08,
        sr: int = 16000,
    ):
        self.sr = sr
        self.enable_classroom_channel = enable_classroom_channel
        self.stage3_gentle_long = stage3_gentle_long
        self.enable_v3_augs = bool(enable_v3_augs)
        self.enable_v4_augs = bool(enable_v4_augs)
        self.rtc_zero_prob = float(rtc_zero_prob)
        self.rtc_zero_max_frac = float(rtc_zero_max_frac)
        self.whisper_rms_prob = float(whisper_rms_prob)
        self.overlap_prob = float(overlap_prob)
        self.aec_echo_prob = float(aec_echo_prob)
        self.long_rtc_zero_prob = float(long_rtc_zero_prob)
        self.long_codec_prob = float(long_codec_prob)
        self.long_whisper_prob = float(long_whisper_prob)
        self.long_reverb_prob = float(long_reverb_prob)
        self.long_overlap_prob = float(long_overlap_prob)
        self.long_aec_echo_prob = float(long_aec_echo_prob)

        self.musan_noise: List[Path] = []
        self.musan_music: List[Path] = []
        self.musan_speech: List[Path] = []
        self.sim_rirs: List[Path] = []
        self.real_rirs: List[Path] = []
        self.farfield_rirs: List[Path] = []
        self.classroom_rirs: List[Path] = []

        use_disk_pools = (musan_root is not None or sim_rir_root is not None or classroom_rir_list is not None)
        explicit_custom_cache = (aug_cache is not None and aug_cache != DEFAULT_AUG_CACHE)
        if explicit_custom_cache and not aug_cache.exists():
            raise FileNotFoundError(f"Requested aug_file_lists cache does not exist: {aug_cache}")

        if aug_cache and aug_cache.exists() and (use_disk_pools or explicit_custom_cache):
            cached = json.loads(aug_cache.read_text(encoding="utf-8"))
            for x in cached.get("musan", []):
                p = Path(x)
                if "/noise/" in x:
                    self.musan_noise.append(p)
                elif "/music/" in x:
                    self.musan_music.append(p)
                elif "/speech/" in x:
                    self.musan_speech.append(p)
            self.sim_rirs = [Path(x) for x in cached.get("sim_rirs", [])]
            self.real_rirs = [Path(x) for x in cached.get("real_rirs", [])]
            self.farfield_rirs = [Path(x) for x in cached.get("farfield_rirs", [])]
            self.classroom_rirs = [Path(x) for x in cached.get("classroom_rirs", [])]
        else:
            if musan_root and musan_root.exists():
                for sub, dst in (("noise", self.musan_noise), ("music", self.musan_music), ("speech", self.musan_speech)):
                    sd = musan_root / sub
                    if sd.exists():
                        dst.extend(sorted(sd.rglob("*.wav")))
            if sim_rir_root and sim_rir_root.exists():
                # Balanced stratified fallback across smallroom / mediumroom / largeroom (not smallroom-only!)
                per_sub: List[List[Path]] = []
                for sub_name in ("smallroom", "mediumroom", "largeroom"):
                    sd = sim_rir_root / sub_name
                    if sd.exists():
                        per_sub.append(sorted(sd.rglob("*.wav"))[:4000])
                if per_sub:
                    for i in range(max(len(x) for x in per_sub)):
                        for arr in per_sub:
                            if i < len(arr):
                                self.sim_rirs.append(arr[i])
                else:
                    self.sim_rirs = sorted(sim_rir_root.rglob("*.wav"))[:12000]
            if classroom_rir_list and classroom_rir_list.exists():
                with open(classroom_rir_list, "r", encoding="utf-8") as f:
                    for line in f:
                        s = line.strip()
                        if "actual_rt0." in s:
                            try:
                                rt = float(s.split("actual_rt", 1)[1].split(".pkl")[0])
                                if 0.25 <= rt <= 0.85:
                                    self.classroom_rirs.append(Path(s))
                            except Exception:
                                pass
                        if len(self.classroom_rirs) >= 15000:
                            break

        self.musan_files = self.musan_noise + self.musan_music + self.musan_speech
        self.rir_files = (
            (self.sim_rirs + self.real_rirs + self.farfield_rirs + self.classroom_rirs)
            if enable_classroom_channel
            else self.sim_rirs
        )

        # Startup spot-check: verify 5 files per active RIR/MUSAN pool exist on disk (catches missing cloud mounts!)
        if use_disk_pools or explicit_custom_cache:
            pools_to_check = [
                ("musan", self.musan_files),
                ("sim_rirs", self.sim_rirs),
            ]
            if enable_classroom_channel:
                pools_to_check.append(("classroom_rirs", self.classroom_rirs))
                if self.real_rirs:
                    pools_to_check.append(("real_rirs", self.real_rirs))
                if self.farfield_rirs:
                    pools_to_check.append(("farfield_rirs", self.farfield_rirs))
            for pool_name, pool_paths in pools_to_check:
                if not pool_paths:
                    if explicit_custom_cache:
                        raise FileNotFoundError(
                            f"Augmentation pool {pool_name!r} is empty in {aug_cache}"
                        )
                    continue
                n_p = len(pool_paths)
                sample_idxs = sorted({min(n_p - 1, (k * (n_p - 1)) // 4) for k in range(5)})
                missing = [str(pool_paths[i]) for i in sample_idxs if not pool_paths[i].exists()]
                if missing:
                    raise FileNotFoundError(
                        f"Augmentation pool {pool_name!r} missing {len(missing)}/{len(sample_idxs)} "
                        f"spot-checked files (first missing: {missing[0]})"
                    )

    def _add_noise(self, wav: np.ndarray, snr_lo: float, snr_hi: float, rng: random.Random) -> np.ndarray:
        cats = []
        if self.musan_noise:
            cats.append("noise")
        if self.musan_music:
            cats.append("music")
        if self.musan_speech:
            cats.append("babble")
        if not cats:
            return wav
        cat = rng.choice(cats)
        need = len(wav)
        if cat == "noise":
            n_seg = _read_random_segment_seek(rng.choice(self.musan_noise), need, rng)
            lo, hi = snr_lo, snr_hi
        elif cat == "music":
            n_seg = _read_random_segment_seek(rng.choice(self.musan_music), need, rng)
            lo, hi = max(snr_lo, 5.0), snr_hi
        else:
            # Multi-speaker babble (3-5 summed tracks) avoids unlabeled 2-speaker overlap
            n_tracks = rng.randint(3, 5)
            acc = np.zeros(need, dtype=np.float32)
            got = 0
            for _ in range(n_tracks):
                s = _read_random_segment_seek(rng.choice(self.musan_speech), need, rng)
                if s is not None:
                    acc += s
                    got += 1
            n_seg = acc if got > 0 else None
            lo, hi = max(snr_lo, 10.0), max(snr_hi, 20.0)
        if n_seg is None:
            return wav
        w_p = float(np.mean(wav * wav) + 1e-9)
        n_p = float(np.mean(n_seg * n_seg) + 1e-9)
        snr_db = rng.uniform(lo, hi)
        scale = math.sqrt(w_p / (n_p * (10.0 ** (snr_db / 10.0))))
        return (wav + scale * n_seg).astype(np.float32)

    def _sample_rir_path(self, rng: random.Random, prefer_farfield: bool = False) -> Optional[Path]:
        if not self.enable_classroom_channel:
            return rng.choice(self.sim_rirs) if self.sim_rirs else None

        # Weighted stratified selection so 325 real 1-5m RIRs and 12k farfield RIRs are never drowned out by 60k sim_rirs
        buckets: List[tuple[List[Path], float]] = []
        if prefer_farfield:
            if self.real_rirs:
                buckets.append((self.real_rirs, 0.25))
            if self.farfield_rirs:
                buckets.append((self.farfield_rirs, 0.35))
            if self.sim_rirs:
                buckets.append((self.sim_rirs, 0.25))
            if self.classroom_rirs:
                buckets.append((self.classroom_rirs, 0.15))
        else:
            if self.real_rirs:
                buckets.append((self.real_rirs, 0.15))
            if self.farfield_rirs:
                buckets.append((self.farfield_rirs, 0.25))
            if self.sim_rirs:
                buckets.append((self.sim_rirs, 0.35))
            if self.classroom_rirs:
                buckets.append((self.classroom_rirs, 0.25))

        if not buckets:
            return None
        tot_w = sum(w for _, w in buckets)
        u = rng.random() * tot_w
        acc = 0.0
        for pool, w in buckets:
            acc += w
            if u <= acc:
                return rng.choice(pool)
        return rng.choice(buckets[-1][0])

    def _add_reverb(
        self,
        wav: np.ndarray,
        rng: random.Random,
        prefer_farfield: bool = False,
        allow_synthetic_fallback: bool = False,
    ) -> np.ndarray:
        rir_path = self._sample_rir_path(rng, prefer_farfield=prefer_farfield)
        if rir_path is not None:
            rir = _load_rir_array(rir_path)
        elif allow_synthetic_fallback:
            rir = _synthesize_farfield_rir(self.sr, rng)
        else:
            return wav
        if rir is None:
            return wav
        y = signal.fftconvolve(wav, rir, mode="full")[: len(wav)].astype(np.float32)
        rms_in = float(np.sqrt(np.mean(wav * wav) + 1e-9))
        rms_out = float(np.sqrt(np.mean(y * y) + 1e-9))
        return (y * (rms_in / rms_out)).astype(np.float32)

    def _sample_speech_interferer(self, need: int, rng: random.Random) -> Optional[np.ndarray]:
        if self.musan_speech:
            seg = _read_random_segment_seek(rng.choice(self.musan_speech), need, rng)
            if seg is not None:
                return seg
        return None

    def _add_two_speaker_overlap(
        self,
        wav: np.ndarray,
        rng: random.Random,
        sir_db_lo: float = 5.0,
        sir_db_hi: float = 15.0,
    ) -> tuple[np.ndarray, bool]:
        intf = self._sample_speech_interferer(len(wav), rng)
        if intf is None:
            return wav, False
        return (
            apply_two_speaker_overlap(
                wav, intf, rng, sir_db_lo=sir_db_lo, sir_db_hi=sir_db_hi, sr=self.sr
            ),
            True,
        )

    def __call__(
        self,
        wav: np.ndarray,
        dur_s: float,
        sub_tier: int,
        rng: random.Random,
        strong_decouple: bool = False,
        skip_noise: bool = False,
        trace: Optional[Dict[str, bool]] = None,
    ) -> np.ndarray:
        y = wav
        is_heavy_bgm = (sub_tier == 24) or bool(skip_noise)  # SUB_A4 or low-SNR metadata
        is_short = dur_s < 1.5
        use_v3_v4 = self.enable_v3_augs or self.enable_v4_augs

        def _mark(k: str) -> None:
            if trace is not None:
                trace[k] = True

        if not self.enable_classroom_channel and not strong_decouple:
            # E1 LM-1 matched recipe: sim_rirs only at p=0.14, MUSAN at p=0.56 (disabled on A4)
            if rng.random() < 0.14:
                y = self._add_reverb(y, rng, prefer_farfield=False)
                _mark("reverb")
            if not is_heavy_bgm and rng.random() < 0.56:
                y = self._add_noise(y, 5.0, 20.0, rng)
                _mark("noise")
            gain = 10.0 ** (rng.uniform(-4.0, 3.0) / 20.0)
            return np.clip(y * gain, -1.0, 1.0).astype(np.float32)

        if self.stage3_gentle_long and dur_s >= 2.0 and not strong_decouple:
            # A-P0-1 fix: mild-but-real long-clip profile (no blanket early return!)
            # Keeps mild far-field RIR (p=0.25), mild noise, mild codec/AGC/low-SNR (p=0.15),
            # 2-speaker near-field overlap (p=0.08, SIR 5-15 dB), tablet AEC residual echo (p=0.08),
            # and RTC digital zero (p=0.12, max_frac=0.50) so long clips stay robust to RTC-50% & VOICES.
            if rng.random() < self.long_reverb_prob:
                y = self._add_reverb(
                    y,
                    rng,
                    prefer_farfield=True,
                    allow_synthetic_fallback=(use_v3_v4 and not self.rir_files),
                )
                _mark("reverb")
            if not is_heavy_bgm and rng.random() < 0.45:
                y = self._add_noise(y, 8.0, 22.0, rng)
                _mark("noise")
            if self.enable_classroom_channel:
                if rng.random() < self.long_codec_prob:
                    y = _apply_biquad_bandlimit(y, self.sr, rng)
                    _mark("bandlimit")
                if rng.random() < self.long_codec_prob:
                    y = _apply_codec_agc_sim(y, self.sr, rng)
                    _mark("codec_agc")
            if use_v3_v4:
                if rng.random() < self.long_overlap_prob:
                    y, fired = self._add_two_speaker_overlap(y, rng, sir_db_lo=5.0, sir_db_hi=15.0)
                    if fired:
                        _mark("two_spk_overlap")
                if rng.random() < self.long_aec_echo_prob:
                    far_seg = self._sample_speech_interferer(len(y), rng)
                    y = apply_tablet_aec_residual_echo(y, self.sr, rng, far_end_wav=far_seg)
                    _mark("aec_echo")
                did_whisper = False
                if rng.random() < self.long_whisper_prob:
                    y = apply_whisper_low_rms(y, self.sr, rng)
                    did_whisper = True
                    _mark("whisper")
                # Run RTC digital-zero AFTER whisper/noise so digital zeros remain exact 0.0
                if dur_s >= 0.75 and rng.random() < self.long_rtc_zero_prob:
                    y = apply_rtc_digital_zero(y, self.sr, rng, max_frac=self.rtc_zero_max_frac)
                    _mark("rtc_zero")
                if did_whisper:
                    return np.clip(y, -1.0, 1.0).astype(np.float32)

            gain = 10.0 ** (rng.uniform(-4.0, 3.0) / 20.0)
            return np.clip(y * gain, -1.0, 1.0).astype(np.float32)

        # Standard / short / strong_decouple classroom & metadata-aware recipe
        p_rev = 0.70 if strong_decouple else (0.20 if is_heavy_bgm else (0.28 if is_short else 0.36))
        if rng.random() < p_rev:
            y = self._add_reverb(
                y,
                rng,
                prefer_farfield=(not is_short),
                allow_synthetic_fallback=(self.enable_v4_augs and not self.rir_files),
            )
            _mark("reverb")

        if not is_heavy_bgm or strong_decouple:
            p_noise = 0.75 if strong_decouple else (0.50 if is_short else 0.65)
            if rng.random() < p_noise:
                snr_lo, snr_hi = (8.0, 18.0) if strong_decouple else ((10.0, 25.0) if is_short else (5.0, 20.0))
                y = self._add_noise(y, snr_lo, snr_hi, rng)
                _mark("noise")

        if self.enable_classroom_channel:
            if rng.random() < (0.60 if strong_decouple else 0.25):
                y = _apply_biquad_bandlimit(y, self.sr, rng)
                _mark("bandlimit")
            if rng.random() < (0.55 if strong_decouple else 0.22):
                y = _apply_codec_agc_sim(y, self.sr, rng)
                _mark("codec_agc")

        if use_v3_v4:
            if rng.random() < self.overlap_prob:
                y, fired = self._add_two_speaker_overlap(y, rng, sir_db_lo=5.0, sir_db_hi=15.0)
                if fired:
                    _mark("two_spk_overlap")
            if rng.random() < self.aec_echo_prob:
                far_seg = self._sample_speech_interferer(len(y), rng)
                y = apply_tablet_aec_residual_echo(y, self.sr, rng, far_end_wav=far_seg)
                _mark("aec_echo")
            did_whisper = False
            if rng.random() < self.whisper_rms_prob:
                y = apply_whisper_low_rms(y, self.sr, rng)
                did_whisper = True
                _mark("whisper")
            # Run RTC digital-zero AFTER whisper (so noise floor never fills digital zeros)
            # and strictly guard to dur_s >= 0.75s (never wiping 0.25-0.50s sole vowels)
            if dur_s >= 0.75 and rng.random() < self.rtc_zero_prob:
                y = apply_rtc_digital_zero(y, self.sr, rng, max_frac=self.rtc_zero_max_frac)
                _mark("rtc_zero")
            if did_whisper:
                return np.clip(y, -1.0, 1.0).astype(np.float32)

        gain = 10.0 ** (rng.uniform(-6.0, 3.0) / 20.0)
        return np.clip(y * gain, -1.0, 1.0).astype(np.float32)
