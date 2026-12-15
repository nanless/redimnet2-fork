"""Metadata-aware acoustic augmentation for E1 (LM-1 matched) and E2-E4 (Classroom).

Fixes verified by red-team audit:
  - O(1) PCM seek via sf.SoundFile instead of reading entire 13-min MUSAN WAVs.
  - Separates MUSAN noise / music / speech; speech mixes 3-5 tracks into true babble
    (never unlabeled single-speaker overlap).
  - Separates sim_rirs vs classroom_rirs: when enable_classroom_channel=False (E1),
    uses sim_rirs ONLY at p_rev=0.14 (matching LM-1, zero farfield classroom leakage).
  - NO wide same-speaker speed/pitch perturbation (protects vocal-tract identity).
"""

from __future__ import annotations

import json
import math
import pickle
import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
from scipy import signal

DEFAULT_AUG_CACHE = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index/aug_file_lists.json")
DEFAULT_MUSAN_ROOT = Path("/root/group-shared/voiceprint/data/wespeaker_data/raw/musan")
DEFAULT_SIM_RIR_ROOT = Path("/root/group-shared/voiceprint/data/wespeaker_data/raw/rirs/simulated_rirs")
DEFAULT_CLASSROOM_RIR_LIST = Path("/root/data/lists/rir/rirs_monaural_16k_all_distances_20250527.list")


def _load_rir_array(path: Path) -> Optional[np.ndarray]:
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
        rir = rir[max(0, p_idx - 16) : min(len(rir), p_idx + 8000)]
        norm = float(np.sqrt(np.sum(rir * rir)) + 1e-8)
        return (rir / norm).astype(np.float32)
    except Exception:
        return None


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


def apply_rtc_digital_zero(
    wav: np.ndarray,
    sr: int,
    rng: random.Random,
    min_frac: float = 0.05,
    max_frac: float = 0.35,
    min_dur_s: float = 0.75,
) -> np.ndarray:
    """Simulate RTC/AEC digital-zero frame dropouts by zeroing 5%-35% frame-aligned segments.

    Guarded to clips with duration >= min_dur_s (default 0.75s) so short 0.25-0.50s
    sole-vowel utterances are never wiped out.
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
        rtc_zero_prob: float = 0.25,
        whisper_rms_prob: float = 0.20,
        sr: int = 16000,
    ):
        self.sr = sr
        self.enable_classroom_channel = enable_classroom_channel
        self.stage3_gentle_long = stage3_gentle_long
        self.enable_v3_augs = enable_v3_augs
        self.rtc_zero_prob = float(rtc_zero_prob)
        self.whisper_rms_prob = float(whisper_rms_prob)
        self.musan_noise: List[Path] = []
        self.musan_music: List[Path] = []
        self.musan_speech: List[Path] = []
        self.sim_rirs: List[Path] = []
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
            self.classroom_rirs = [Path(x) for x in cached.get("classroom_rirs", [])]
        else:
            if musan_root and musan_root.exists():
                for sub, dst in (("noise", self.musan_noise), ("music", self.musan_music), ("speech", self.musan_speech)):
                    sd = musan_root / sub
                    if sd.exists():
                        dst.extend(sorted(sd.rglob("*.wav")))
            if sim_rir_root and sim_rir_root.exists():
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
        self.rir_files = (self.sim_rirs + self.classroom_rirs) if enable_classroom_channel else self.sim_rirs

        # Startup spot-check: verify 5 files per active RIR/MUSAN pool exist on disk (catches missing cloud mounts!)
        if use_disk_pools or explicit_custom_cache:
            pools_to_check = [
                ("musan", self.musan_files),
                ("sim_rirs", self.sim_rirs),
            ]
            if enable_classroom_channel:
                pools_to_check.append(("classroom_rirs", self.classroom_rirs))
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

    def _add_reverb(self, wav: np.ndarray, rng: random.Random) -> np.ndarray:
        pool = self.rir_files
        if not pool:
            return wav
        rir = _load_rir_array(rng.choice(pool))
        if rir is None:
            return wav
        y = signal.fftconvolve(wav, rir, mode="full")[: len(wav)].astype(np.float32)
        rms_in = float(np.sqrt(np.mean(wav * wav) + 1e-9))
        rms_out = float(np.sqrt(np.mean(y * y) + 1e-9))
        return (y * (rms_in / rms_out)).astype(np.float32)

    def __call__(self, wav: np.ndarray, dur_s: float, sub_tier: int, rng: random.Random, strong_decouple: bool = False) -> np.ndarray:
        y = wav
        is_heavy_bgm = (sub_tier == 24)  # SUB_A4
        is_short = dur_s < 1.5

        if not self.enable_classroom_channel and not strong_decouple:
            # E1 LM-1 matched recipe: sim_rirs only at p=0.14, MUSAN at p=0.56 (disabled on A4)
            if rng.random() < 0.14:
                y = self._add_reverb(y, rng)
            if not is_heavy_bgm and rng.random() < 0.56:
                y = self._add_noise(y, 5.0, 20.0, rng)
            gain = 10.0 ** (rng.uniform(-4.0, 3.0) / 20.0)
            return np.clip(y * gain, -1.0, 1.0).astype(np.float32)

        if self.stage3_gentle_long and dur_s >= 2.0 and not strong_decouple:
            # Stage-3 Joint LM: clean LM-grade aug on long clips so Tier 1 reaches peak fidelity
            if rng.random() < 0.18:
                y = self._add_reverb(y, rng)
            if not is_heavy_bgm and rng.random() < 0.52:
                y = self._add_noise(y, 8.0, 22.0, rng)
            gain = 10.0 ** (rng.uniform(-4.0, 3.0) / 20.0)
            return np.clip(y * gain, -1.0, 1.0).astype(np.float32)

        # E2-E4 classroom & metadata-aware recipe
        p_rev = 0.70 if strong_decouple else (0.20 if is_heavy_bgm else (0.28 if is_short else 0.36))
        if rng.random() < p_rev:
            y = self._add_reverb(y, rng)

        if not is_heavy_bgm or strong_decouple:
            p_noise = 0.75 if strong_decouple else (0.50 if is_short else 0.65)
            if rng.random() < p_noise:
                snr_lo, snr_hi = (8.0, 18.0) if strong_decouple else ((10.0, 25.0) if is_short else (5.0, 20.0))
                y = self._add_noise(y, snr_lo, snr_hi, rng)

        if self.enable_classroom_channel:
            if rng.random() < (0.60 if strong_decouple else 0.25):
                y = _apply_biquad_bandlimit(y, self.sr, rng)
            if rng.random() < (0.55 if strong_decouple else 0.22):
                y = _apply_codec_agc_sim(y, self.sr, rng)

        if self.enable_v3_augs:
            did_whisper = False
            if rng.random() < self.whisper_rms_prob:
                y = apply_whisper_low_rms(y, self.sr, rng)
                did_whisper = True
            # Run RTC digital-zero AFTER whisper (so noise floor never fills digital zeros)
            # and strictly guard to dur_s >= 0.75s (never wiping 0.25-0.50s sole vowels)
            if dur_s >= 0.75 and rng.random() < self.rtc_zero_prob:
                y = apply_rtc_digital_zero(y, self.sr, rng)
            if did_whisper:
                return np.clip(y, -1.0, 1.0).astype(np.float32)

        gain = 10.0 ** (rng.uniform(-6.0, 3.0) / 20.0)
        return np.clip(y * gain, -1.0, 1.0).astype(np.float32)
