#!/usr/bin/env python3
"""Build & pre-flight audit unified Phase-1 First-Tier Public Authorized Corpora manifest (strictly CPU-only).

Discovers live paths on disk for all 10 First-Tier authorized public corpora, verifies 100% file
existence and audio header specs (sample_rate, num_channels, dur_ms), computes exact active-speech
bounds for King-ASR-EN-Kid (trimmed of fixed ~1.61s leading/trailing silence), runs strict
zero-leakage assertions against ALL Tier 1-3 (+ dev/test/v2) evaluation sets, and writes:
  - /root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_public/tier1_public_manifest.parquet
  - /root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_public/tier1_public_summary.json

Strictly CPU-only: enforces CUDA_VISIBLE_DEVICES="" at import/entry.
"""

from __future__ import annotations

import os

# Enforce strictly CPU-only execution before any numerical imports
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import datetime
import json
import random
import re
import struct
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

# ---------------------------------------------------------------------------
# Default paths on dev_a800_2gpus
# ---------------------------------------------------------------------------
DATA_SV = Path("/root/group-shared/voiceprint/data/speech/speaker_verification")
DATA_SE = Path("/root/group-shared/voiceprint/data/speech/speech_enhancement")
DATA_MERGED_AUDIO = Path(
    "/root/group-shared/voiceprint/data/speech/speaker_diarization/"
    "merged_datasets_20250610_vad_segments_mtfaa_enhanced_extend_kid_withclone_addlibrilight_1130/audio"
)
VARLEN_V2_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index")
DEFAULT_OUT_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_public")
ARTIFACTS_ROOT = Path("/root/group-shared/voiceprint/artifacts/redimnet2")

VOX1_ROOT = DATA_SV / "voxceleb1"
VOICES_ROOT = DATA_SV / "voices"
CNCELEB_ROOT = DATA_SV / "cnceleb"
THREED_ROOT = DATA_SV / "3dspeaker"
BAAI_ROOT = DATA_SV / "BAAI-ChildMandarin41.25H"
KING_ROOT = DATA_SV / "King-ASR-EN-Kid"
SPEECHOCEAN_ROOT = DATA_SV / "speechocean762"
KESPEECH_ROOT = DATA_SV / "KeSpeech/KeSpeech.splits/KeSpeech"
TIDYVOICE_ROOT = DATA_SV / "tidyvoice"
SAMROMUR_ROOT = DATA_SE / "samromur_children/corpus"
KOREAN_CHILD_ROOT = DATA_MERGED_AUDIO / "child207m-korean-filtered"
SENIORTALK_ROOT = DATA_MERGED_AUDIO / "seniortalk_mossformergan"
ONLINE_50KIDS_ROOT = Path(
    "/root/group-shared/voiceprint/data/test_data/speaker_verification/online_data_20250530_50kids/downloaded_audio"
)

CORPUS_TO_ID: Dict[str, int] = {
    "baai_child_mandarin": 0,
    "king_asr_en_kid": 1,
    "speechocean762": 2,
    "child207m_korean": 3,
    "samromur_children": 4,
    "3dspeaker": 5,
    "kespeech": 6,
    "cnceleb1_dev": 7,
    "tidyvoicex_train": 8,
    "seniortalk": 9,
}

MANIFEST_SCHEMA = pa.schema(
    [
        ("corpus", pa.string()),
        ("corpus_id", pa.uint8()),
        ("speaker_id", pa.string()),
        ("raw_speaker_id", pa.string()),
        ("utt_id", pa.string()),
        ("audio_path", pa.string()),
        ("rec_key", pa.string()),
        ("dur_ms", pa.uint32()),
        ("sample_rate", pa.uint32()),
        ("num_channels", pa.uint8()),
        ("active_start_ms", pa.uint32()),
        ("active_end_ms", pa.uint32()),
        ("needs_vad_trim", pa.bool_()),
        ("iso_lang", pa.string()),
        ("age_raw", pa.string()),
        ("age_years", pa.int16()),
        ("age_group", pa.string()),
        ("gender", pa.string()),
        ("device", pa.string()),
        ("genre_or_env", pa.string()),
    ]
)

# ---------------------------------------------------------------------------
# Fast audio header probing (pure Python 128-byte RIFF/WAVE & FLAC STREAMINFO
# with automatic soundfile fallback)
# ---------------------------------------------------------------------------

def probe_audio_header(path: str) -> Optional[Tuple[int, int, int]]:
    """Verify file exists & return (sample_rate, num_channels, dur_ms), or None if missing/corrupt."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(128)
    except OSError:
        return None
    if len(hdr) < 42:
        return None

    # Fast path 1: RIFF/WAVE PCM
    if hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE":
        pos = 12
        ch = sr = bps = data_sz = fmt_tag = 0
        hlen = len(hdr)
        while pos + 8 <= hlen:
            cid = hdr[pos : pos + 4]
            csz = struct.unpack_from("<I", hdr, pos + 4)[0]
            if cid == b"fmt " and pos + 24 <= hlen:
                fmt_tag = struct.unpack_from("<H", hdr, pos + 8)[0]
                ch = struct.unpack_from("<H", hdr, pos + 10)[0]
                sr = struct.unpack_from("<I", hdr, pos + 12)[0]
                bps = struct.unpack_from("<H", hdr, pos + 22)[0]
            elif cid == b"data":
                data_sz = csz
                break
            pos += 8 + csz + (csz & 1)
        if fmt_tag in (1, 3) and ch > 0 and sr > 0 and bps > 0 and data_sz > 0:
            dur_ms = int(round(data_sz / (ch * sr * (bps // 8)) * 1000.0))
            return (sr, ch, dur_ms)

    # Fast path 2: FLAC STREAMINFO
    elif hdr[:4] == b"fLaC" and (hdr[4] & 0x7F) == 0:
        val = struct.unpack_from(">Q", hdr, 18)[0]
        sr = (val >> 44) & 0xFFFFF
        ch = ((val >> 41) & 0x7) + 1
        total_samples = val & 0xFFFFFFFFF
        if sr > 0 and ch > 0 and total_samples > 0:
            dur_ms = int(round(total_samples / sr * 1000.0))
            return (sr, ch, dur_ms)

    # Fallback: libsndfile full header parse (guard against streaming/corrupt SF_COUNT_MAX frames)
    try:
        info = sf.info(path)
        if info.samplerate > 0 and info.channels > 0 and 0 < info.frames < (1 << 40):
            dur_ms = int(round(info.frames / info.samplerate * 1000.0))
            if 0 < dur_ms <= 86_400_000:
                return (int(info.samplerate), int(info.channels), dur_ms)
        # Streaming/unknown-length header (e.g. FLAC total_samples==0): verify full decode
        wav, sr_dec = sf.read(path, dtype="float32", always_2d=False)
        n_samp = wav.shape[0] if wav.ndim >= 1 else 0
        ch_dec = int(wav.shape[1]) if wav.ndim > 1 else 1
        if sr_dec > 0 and ch_dec > 0 and n_samp > 0:
            dur_ms = int(round(n_samp / sr_dec * 1000.0))
            if 0 < dur_ms <= 86_400_000:
                return (int(sr_dec), ch_dec, dur_ms)
    except Exception:
        return None
    return None


def probe_king_wav_with_vad(path: str) -> Optional[Tuple[int, int, int, int, int]]:
    """Read King-ASR-EN-Kid WAV & return (sr, ch, dur_ms, active_start_ms, active_end_ms)."""
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        return None
    if wav.ndim > 1:
        ch = int(wav.shape[1])
        mono = wav[:, 0]
    else:
        ch = 1
        mono = wav
    n = len(mono)
    if n == 0 or sr <= 0:
        return None
    dur_ms = int(round(n / sr * 1000.0))

    hop = max(1, int(round(0.010 * sr)))   # 10ms hop
    win = max(1, int(round(0.025 * sr)))   # 25ms window
    if n < win:
        return (int(sr), ch, dur_ms, 0, dur_ms)

    n_frm = (n - win) // hop + 1
    idx = np.arange(0, n_frm * hop, hop)
    frames = np.lib.stride_tricks.sliding_window_view(mono, win)[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p95 = float(np.percentile(rms, 95))
    thr = max(1e-3, 0.08 * p95)
    mask = rms >= thr

    active = np.where(mask)[0]
    if len(active) >= 3:
        kern = np.ones(3, dtype=np.int32)
        sus = np.where(np.convolve(mask.astype(np.int32), kern, mode="same") >= 3)[0]
        if len(sus) > 0:
            active = sus

    if len(active) == 0:
        return (int(sr), ch, dur_ms, 0, dur_ms)

    raw_start_ms = int(active[0]) * 10
    raw_end_ms = int(active[-1]) * 10 + 25
    # Conservative 50ms edge pad so onset/offset consonants are never clipped
    start_ms = max(0, raw_start_ms - 50)
    end_ms = min(dur_ms, raw_end_ms + 50)
    if end_ms <= start_ms:
        start_ms, end_ms = 0, dur_ms
    return (int(sr), ch, dur_ms, start_ms, end_ms)


def batch_probe_headers(paths: Sequence[str], workers: int = 64) -> List[Optional[Tuple[int, int, int]]]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(probe_audio_header, paths, chunksize=64))


def batch_probe_king(paths: Sequence[str], workers: int = 64) -> List[Optional[Tuple[int, int, int, int, int]]]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(probe_king_wav_with_vad, paths, chunksize=32))


# ---------------------------------------------------------------------------
# Age / Gender Helpers
# ---------------------------------------------------------------------------

def classify_age_group(age_years: int, age_raw: str = "", default_group: str = "unknown") -> str:
    if age_years >= 0:
        if age_years <= 12:
            return "child_le12"
        if age_years <= 17:
            return "teen_13_17"
        if age_years >= 60:
            return "senior"
        return "adult"
    if age_raw == "13-17":
        return "teen_13_17"
    return default_group


def norm_gender(g: str) -> str:
    s = g.strip().lower()
    if s in ("m", "male", "boy"):
        return "M"
    if s in ("f", "female", "girl"):
        return "F"
    if s in ("o", "other"):
        return "O"
    return ""


# ---------------------------------------------------------------------------
# Exact King-ASR-EN-Kid seed=202 eval split (mirrors run_e0_four_tier_eval.py)
# ---------------------------------------------------------------------------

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


def get_king_eval300_speakers() -> Tuple[Set[str], Dict[str, Any]]:
    """Replicate exact run_e0_four_tier_eval.py seed=202 King eval 300 speaker selection & cross-check frozen trials."""
    prep_dir = KING_ROOT / "kaldi_files/prepared_data"
    spk_map = load_kaldi_spk_map(prep_dir)
    rng = random.Random(202)
    eligible = sorted([s for s, ps in spk_map.items() if len(ps) >= 2])
    assert len(eligible) >= 300, f"King eligible speakers {len(eligible)} < 300"
    eval300 = set(rng.sample(eligible, 300))

    frozen_checks: Dict[str, bool] = {}
    for p in sorted(ARTIFACTS_ROOT.glob("eval_varlen_v2*/frozen_trials/t3_king_en_kid.txt")):
        fspks: Set[str] = set()
        for ln in p.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) == 3:
                fspks.add(parts[1].split("::")[0])
                fspks.add(parts[2].split("::")[0])
        matched = (fspks == eval300)
        frozen_checks[p.parent.parent.name] = matched
        assert matched, f"King seed=202 eval300 mismatch vs frozen trial {p}!"

    return eval300, {
        "total_speakers_in_kaldi": len(spk_map),
        "eligible_speakers_ge2": len(eligible),
        "eval_excluded_speakers": len(eval300),
        "train_remaining_speakers": len(spk_map) - len(eval300),
        "frozen_trial_cross_checks": frozen_checks,
    }


# ---------------------------------------------------------------------------
# Eval-set reference collectors for strict zero-leakage audit
# ---------------------------------------------------------------------------

def collect_all_eval_sets(king_eval300: Set[str]) -> Dict[str, Dict[str, Any]]:
    """Collect speakers, resolved paths, and filenames/utt_ids for ALL Tier 1-3 (+ bonus) eval sets."""
    evals: Dict[str, Dict[str, Any]] = {}

    # 1. Vox1 (O/E/H/B protocols + wav/ dirs)
    vox1_spks: Set[str] = set()
    vox1_paths: Set[str] = set()
    vox1_bnames: Set[str] = set()
    vox1_vids: Set[str] = set()
    wav_root = VOX1_ROOT / "wav"
    if wav_root.exists():
        for e in os.scandir(wav_root):
            if e.is_dir():
                vox1_spks.add(e.name)
    proto_dir = VOX1_ROOT / "protocols"
    if proto_dir.exists():
        for fn in ("veri_test2.txt", "list_test_all2.txt", "list_test_hard2.txt", "list_test_bilingual.txt"):
            fp = proto_dir / fn
            if not fp.exists():
                continue
            for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = ln.strip().split()
                if len(parts) < 3:
                    continue
                for u in (parts[1], parts[2]):
                    segs = u.split("/")
                    if len(segs) >= 3:
                        vox1_spks.add(segs[0])
                        vox1_vids.add(segs[1])
                        vox1_bnames.add(u)
                        vox1_paths.add(str(wav_root / u))
    evals["Vox1"] = {
        "speakers": vox1_spks,
        "paths": vox1_paths,
        "rel_keys": vox1_bnames,
        "video_ids": vox1_vids,
    }

    # 2. CN-Celeb.E (200 eval speakers)
    cnc_spks: Set[str] = set()
    cnc_paths: Set[str] = set()
    cnc_keys: Set[str] = set()
    eval_lists = CNCELEB_ROOT / "CN-Celeb_flac/eval/lists"
    if (eval_lists / "enroll.lst").exists():
        for ln in (eval_lists / "enroll.lst").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                spk = parts[0].split("-")[0]
                cnc_spks.add(spk)
                rel = parts[1]
                cnc_keys.add(f"{spk}/{Path(rel).stem}")
                cnc_paths.add(str(CNCELEB_ROOT / "CN-Celeb_flac/eval" / rel))
                cnc_paths.add(str(CNCELEB_ROOT / "CN-Celeb_wav/eval" / rel.replace(".flac", ".wav")))
    if (eval_lists / "test.lst").exists():
        for ln in (eval_lists / "test.lst").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if parts:
                rel = parts[0]
                stem = Path(rel).stem
                spk = stem.split("-")[0]
                cnc_spks.add(spk)
                cnc_keys.add(f"{spk}/{stem}")
                cnc_paths.add(str(CNCELEB_ROOT / "CN-Celeb_flac/eval" / rel))
                cnc_paths.add(str(CNCELEB_ROOT / "CN-Celeb_wav/eval" / rel.replace(".flac", ".wav")))
    evals["CN-Celeb.E"] = {"speakers": cnc_spks, "paths": cnc_paths, "rel_keys": cnc_keys}

    # 3. 3DSpk test (240 speakers)
    td_spks: Set[str] = set()
    td_paths: Set[str] = set()
    td_keys: Set[str] = set()
    if (THREED_ROOT / "files/test_utt2spk").exists():
        for ln in (THREED_ROOT / "files/test_utt2spk").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                td_spks.add(parts[1])
                td_keys.add(parts[0])
    if (THREED_ROOT / "files/test_wav.scp").exists():
        for ln in (THREED_ROOT / "files/test_wav.scp").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                td_paths.add(str(THREED_ROOT / parts[1]))
    if (THREED_ROOT / "test").exists():
        for e in os.scandir(THREED_ROOT / "test"):
            if e.is_dir():
                td_spks.add(e.name)
    evals["3DSpk_test"] = {"speakers": td_spks, "paths": td_paths, "rel_keys": td_keys}

    # 4. BAAI test (dev + test = 80 eval speakers)
    baai_spks: Set[str] = set()
    baai_paths: Set[str] = set()
    baai_keys: Set[str] = set()
    for split in ("dev", "test"):
        sdir = BAAI_ROOT / split
        if sdir.exists():
            for spk_e in os.scandir(sdir):
                if spk_e.is_dir():
                    baai_spks.add(spk_e.name)
                    for f in os.scandir(spk_e.path):
                        if f.is_file() and f.name.lower().endswith(".wav"):
                            baai_paths.add(f.path)
                            baai_keys.add(f.name)
    evals["BAAI_dev_test"] = {"speakers": baai_spks, "paths": baai_paths, "rel_keys": baai_keys}

    # 5. King eval 300
    king_paths: Set[str] = set()
    king_keys: Set[str] = set()
    prep_dir = KING_ROOT / "kaldi_files/prepared_data"
    u2p: Dict[str, str] = {}
    for ln in (prep_dir / "wav.scp").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) == 2:
            u2p[parts[0]] = parts[1]
    for ln in (prep_dir / "utt2spk").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) == 2 and parts[1] in king_eval300 and parts[0] in u2p:
            king_paths.add(u2p[parts[0]])
            king_keys.add(parts[0])
    evals["King_eval_300"] = {"speakers": set(king_eval300), "paths": king_paths, "rel_keys": king_keys}

    # 6. speechocean762 test (125 speakers)
    so_spks: Set[str] = set()
    so_paths: Set[str] = set()
    so_keys: Set[str] = set()
    for ln in (SPEECHOCEAN_ROOT / "test/utt2spk").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2:
            so_keys.add(parts[0])
            so_spks.add(parts[1])
    for ln in (SPEECHOCEAN_ROOT / "test/wav.scp").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) == 2:
            so_paths.add(str(SPEECHOCEAN_ROOT / parts[1]))
    evals["speechocean762_test"] = {"speakers": so_spks, "paths": so_paths, "rel_keys": so_keys}

    # 7. KeSpeech test (ASR/test 1,999 spks + SpeakerVeri/eval_* 2,000 spks)
    ks_spks: Set[str] = set()
    ks_paths: Set[str] = set()
    ks_keys: Set[str] = set()
    ks_test_dirs = [KESPEECH_ROOT / "Tasks/ASR/test"]
    for ev_dir in sorted((KESPEECH_ROOT / "Tasks/SpeakerVeri").glob("eval_*")):
        for sub in ev_dir.iterdir():
            if sub.is_dir() and (sub / "utt2spk").exists():
                ks_test_dirs.append(sub)
    for d in ks_test_dirs:
        if (d / "utt2spk").exists():
            for ln in (d / "utt2spk").read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) >= 2:
                    ks_keys.add(parts[0])
                    ks_spks.add(parts[1])
        if (d / "wav.scp").exists():
            for ln in (d / "wav.scp").read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split(None, 1)
                if len(parts) == 2:
                    ks_paths.add(str(KESPEECH_ROOT / parts[1]))
    evals["KeSpeech_test_and_SV_eval"] = {"speakers": ks_spks, "paths": ks_paths, "rel_keys": ks_keys}

    # 8. Bonus: samromur_children dev + test (catches leaked 010363!)
    sam_spks: Set[str] = set()
    sam_keys: Set[str] = set()
    sam_paths: Set[str] = set()
    for split in ("dev", "test"):
        tsv = SAMROMUR_ROOT / f"files/metadata_{split}.tsv"
        if tsv.exists():
            for ln in tsv.read_text(encoding="utf-8").splitlines()[1:]:
                cols = ln.split("\t")
                if len(cols) >= 2:
                    sam_keys.add(cols[0])
                    sam_spks.add(cols[1])
                    sam_paths.add(str(SAMROMUR_ROOT / f"speech/{split}/{cols[1]}/{cols[0]}.flac"))
    evals["samromur_dev_test"] = {"speakers": sam_spks, "paths": sam_paths, "rel_keys": sam_keys}

    # 9. Bonus: TidyVoiceX_Dev + TidyVoiceX2_ASV
    tv_eval_spks: Set[str] = set()
    for d in (
        TIDYVOICE_ROOT / "TidyVoiceX/TidyVoiceX_ASV/TidyVoiceX_Dev",
        TIDYVOICE_ROOT / "TidyVoiceX2_ASV/TidyVoiceX2_ASV",
    ):
        if d.exists():
            for e in os.scandir(d):
                if e.is_dir():
                    tv_eval_spks.add(e.name)
    evals["TidyVoiceX_Dev_and_X2"] = {"speakers": tv_eval_spks, "paths": set(), "rel_keys": set()}

    # 10. Bonus: CN-Celeb2 speakers in varlen_v2_index
    cnc2_spks: Set[str] = set()
    spk2idx_path = VARLEN_V2_DIR / "spk2idx.json"
    if spk2idx_path.exists():
        s2i = json.loads(spk2idx_path.read_text(encoding="utf-8"))
        for k in s2i.get("spk2class", {}):
            if k.startswith("C_"):
                cnc2_spks.add(k[2:])
    evals["varlen_v2_CNCeleb2"] = {"speakers": cnc2_spks, "paths": set(), "rel_keys": set()}

    # 11. Bonus: Tier 4 online_50kids
    k50_paths: Set[str] = set()
    k50_spks: Set[str] = set()
    if ONLINE_50KIDS_ROOT.exists():
        for spk_e in os.scandir(ONLINE_50KIDS_ROOT):
            if spk_e.is_dir():
                k50_spks.add(spk_e.name)
                for f in os.scandir(spk_e.path):
                    if f.is_file() and f.name.lower().endswith(".wav"):
                        k50_paths.add(f.path)
    evals["Tier4_online_50kids"] = {"speakers": k50_spks, "paths": k50_paths, "rel_keys": set()}

    return evals


# ---------------------------------------------------------------------------
# Individual Corpus Builders
# ---------------------------------------------------------------------------

def _empty_cols() -> Dict[str, List[Any]]:
    return {field.name: [] for field in MANIFEST_SCHEMA}


def _append_row(
    cols: Dict[str, List[Any]],
    *,
    corpus: str,
    speaker_id: str,
    raw_speaker_id: str,
    utt_id: str,
    audio_path: str,
    rec_key: str,
    dur_ms: int,
    sample_rate: int,
    num_channels: int,
    active_start_ms: int,
    active_end_ms: int,
    needs_vad_trim: bool,
    iso_lang: str,
    age_raw: str,
    age_years: int,
    age_group: str,
    gender: str,
    device: str,
    genre_or_env: str,
) -> None:
    cols["corpus"].append(corpus)
    cols["corpus_id"].append(CORPUS_TO_ID[corpus])
    cols["speaker_id"].append(speaker_id)
    cols["raw_speaker_id"].append(raw_speaker_id)
    cols["utt_id"].append(utt_id)
    cols["audio_path"].append(audio_path)
    cols["rec_key"].append(rec_key)
    cols["dur_ms"].append(int(dur_ms))
    cols["sample_rate"].append(int(sample_rate))
    cols["num_channels"].append(int(num_channels))
    cols["active_start_ms"].append(int(active_start_ms))
    cols["active_end_ms"].append(int(active_end_ms))
    cols["needs_vad_trim"].append(bool(needs_vad_trim))
    cols["iso_lang"].append(iso_lang)
    cols["age_raw"].append(age_raw)
    cols["age_years"].append(int(age_years))
    cols["age_group"].append(age_group)
    cols["gender"].append(gender)
    cols["device"].append(device)
    cols["genre_or_env"].append(genre_or_env)


def build_baai_child_mandarin(workers: int) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    t0 = time.time()
    train_root = BAAI_ROOT / "train"
    items: List[Tuple[str, str, str, str, int, str, str]] = []
    for part_e in sorted(os.scandir(train_root), key=lambda e: e.name):
        if not part_e.is_dir():
            continue
        for spk_e in sorted(os.scandir(part_e.path), key=lambda e: e.name):
            if not spk_e.is_dir():
                continue
            raw_spk = spk_e.name
            for f in sorted(os.scandir(spk_e.path), key=lambda e: e.name):
                if not (f.is_file() and f.name.lower().endswith(".wav")):
                    continue
                stem = Path(f.name).stem
                parts = stem.split("_")
                age_raw, age_y, gender, device = "", -1, "", ""
                if len(parts) >= 6:
                    if parts[1].isdigit():
                        age_raw = parts[1]
                        age_y = int(parts[1])
                    gender = norm_gender(parts[2])
                    device = parts[5]
                items.append((raw_spk, stem, f.path, age_raw, age_y, gender, device))

    infos = batch_probe_headers([x[2] for x in items], workers=workers)
    cols = _empty_cols()
    missing = 0
    sr_ch = Counter()
    for item, info in zip(items, infos):
        if info is None:
            missing += 1
            continue
        raw_spk, utt_id, path, age_raw, age_y, gender, device = item
        sr, ch, dur_ms = info
        sr_ch[f"{sr}Hz_{ch}ch"] += 1
        _append_row(
            cols,
            corpus="baai_child_mandarin",
            speaker_id=f"BAAI_{raw_spk}",
            raw_speaker_id=raw_spk,
            utt_id=utt_id,
            audio_path=path,
            rec_key=f"{raw_spk}/{device or 'default'}",
            dur_ms=dur_ms,
            sample_rate=sr,
            num_channels=ch,
            active_start_ms=0,
            active_end_ms=dur_ms,
            needs_vad_trim=False,
            iso_lang="zh",
            age_raw=age_raw,
            age_years=age_y,
            age_group=classify_age_group(age_y, age_raw, default_group="child_le12"),
            gender=gender,
            device=device,
            genre_or_env="read_child",
        )
    return cols, {
        "live_path": str(train_root),
        "candidates": len(items),
        "missing_or_corrupt": missing,
        "sr_ch_counts": dict(sr_ch),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def build_king_asr_en_kid(king_eval300: Set[str], workers: int) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    t0 = time.time()
    prep_dir = KING_ROOT / "kaldi_files/prepared_data"
    u2p: Dict[str, str] = {}
    for ln in (prep_dir / "wav.scp").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) == 2:
            u2p[parts[0]] = parts[1]

    items: List[Tuple[str, str, str, str]] = []
    excluded_eval_utts = 0
    for ln in (prep_dir / "utt2spk").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) != 2:
            continue
        utt_id, raw_spk = parts[0], parts[1]
        if raw_spk in king_eval300:
            excluded_eval_utts += 1
            continue
        path = u2p.get(utt_id)
        if not path:
            continue
        p_obj = Path(path)
        session = p_obj.parent.name
        rec_key = f"{raw_spk}/{session}"
        items.append((raw_spk, utt_id, path, rec_key))

    infos = batch_probe_king([x[2] for x in items], workers=workers)
    cols = _empty_cols()
    missing = 0
    sr_ch = Counter()
    lead_sil_ms_list: List[int] = []
    trail_sil_ms_list: List[int] = []
    active_dur_ms_sum = 0
    for item, info in zip(items, infos):
        if info is None:
            missing += 1
            continue
        raw_spk, utt_id, path, rec_key = item
        sr, ch, dur_ms, act_s, act_e = info
        sr_ch[f"{sr}Hz_{ch}ch"] += 1
        lead_sil_ms_list.append(act_s)
        trail_sil_ms_list.append(max(0, dur_ms - act_e))
        active_dur_ms_sum += max(0, act_e - act_s)
        subcorpus = "King-ASR-612" if "King-ASR-612" in raw_spk else "King-ASR-725"
        _append_row(
            cols,
            corpus="king_asr_en_kid",
            speaker_id=f"KING_{raw_spk}",
            raw_speaker_id=raw_spk,
            utt_id=utt_id,
            audio_path=path,
            rec_key=rec_key,
            dur_ms=dur_ms,
            sample_rate=sr,
            num_channels=ch,
            active_start_ms=act_s,
            active_end_ms=act_e,
            needs_vad_trim=True,
            iso_lang="en",
            age_raw="",
            age_years=-1,
            age_group="child_le12",
            gender="",
            device="",
            genre_or_env=subcorpus,
        )

    lead_arr = np.asarray(lead_sil_ms_list, dtype=np.float64) if lead_sil_ms_list else np.zeros(1)
    trail_arr = np.asarray(trail_sil_ms_list, dtype=np.float64) if trail_sil_ms_list else np.zeros(1)
    tot_trim_arr = lead_arr + trail_arr
    return cols, {
        "live_path": str(prep_dir),
        "candidates": len(items),
        "excluded_eval300_utts": excluded_eval_utts,
        "missing_or_corrupt": missing,
        "sr_ch_counts": dict(sr_ch),
        "vad_trim_stats": {
            "active_hours": round(active_dur_ms_sum / 3_600_000.0, 3),
            "median_lead_trim_ms": round(float(np.median(lead_arr)), 1),
            "median_trail_trim_ms": round(float(np.median(trail_arr)), 1),
            "median_total_trim_ms": round(float(np.median(tot_trim_arr)), 1),
            "p90_total_trim_ms": round(float(np.percentile(tot_trim_arr, 90)), 1),
            "pad_ms_each_side": 50,
            "method": "rms_25ms_10ms_p95x0.08_sustain3_pad50ms",
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


def build_speechocean762(workers: int) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    t0 = time.time()
    tr_dir = SPEECHOCEAN_ROOT / "train"
    spk2age: Dict[str, str] = {}
    if (tr_dir / "spk2age").exists():
        for ln in (tr_dir / "spk2age").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                spk2age[parts[0]] = parts[1]
    spk2gender: Dict[str, str] = {}
    if (tr_dir / "spk2gender").exists():
        for ln in (tr_dir / "spk2gender").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                spk2gender[parts[0]] = norm_gender(parts[1])

    u2p: Dict[str, str] = {}
    for ln in (tr_dir / "wav.scp").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) == 2:
            p = Path(parts[1])
            if not p.is_absolute():
                p = SPEECHOCEAN_ROOT / p
            u2p[parts[0]] = str(p)

    items: List[Tuple[str, str, str]] = []
    for ln in (tr_dir / "utt2spk").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2 and parts[0] in u2p:
            items.append((parts[1], parts[0], u2p[parts[0]]))

    infos = batch_probe_headers([x[2] for x in items], workers=workers)
    cols = _empty_cols()
    missing = 0
    sr_ch = Counter()
    age_groups = Counter()
    for (raw_spk, utt_id, path), info in zip(items, infos):
        if info is None:
            missing += 1
            continue
        sr, ch, dur_ms = info
        sr_ch[f"{sr}Hz_{ch}ch"] += 1
        age_raw = spk2age.get(raw_spk, "")
        age_y = int(age_raw) if age_raw.isdigit() else -1
        ag = classify_age_group(age_y, age_raw)
        age_groups[ag] += 1
        _append_row(
            cols,
            corpus="speechocean762",
            speaker_id=f"SO762_{raw_spk}",
            raw_speaker_id=raw_spk,
            utt_id=utt_id,
            audio_path=path,
            rec_key=f"{raw_spk}/session0",
            dur_ms=dur_ms,
            sample_rate=sr,
            num_channels=ch,
            active_start_ms=0,
            active_end_ms=dur_ms,
            needs_vad_trim=False,
            iso_lang="en",
            age_raw=age_raw,
            age_years=age_y,
            age_group=ag,
            gender=spk2gender.get(raw_spk, ""),
            device="",
            genre_or_env="read_l2_english",
        )
    return cols, {
        "live_path": str(tr_dir),
        "candidates": len(items),
        "missing_or_corrupt": missing,
        "sr_ch_counts": dict(sr_ch),
        "age_group_utts": dict(age_groups),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def build_child207m_korean(workers: int) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    t0 = time.time()
    items: List[Tuple[str, str, str, str]] = []
    shard_re = re.compile(r"(train-\d+-of-\d+)")
    for spk_e in sorted(os.scandir(KOREAN_CHILD_ROOT), key=lambda e: e.name):
        if not spk_e.is_dir():
            continue
        raw_spk = spk_e.name
        for f in sorted(os.scandir(spk_e.path), key=lambda e: e.name):
            if not (f.is_file() and f.name.lower().endswith(".wav")):
                continue
            stem = Path(f.name).stem
            m = shard_re.search(stem)
            shard = m.group(1) if m else "default"
            items.append((raw_spk, stem, f.path, f"{raw_spk}/{shard}"))

    infos = batch_probe_headers([x[2] for x in items], workers=workers)
    cols = _empty_cols()
    missing = 0
    sr_ch = Counter()
    for (raw_spk, utt_id, path, rec_key), info in zip(items, infos):
        if info is None:
            missing += 1
            continue
        sr, ch, dur_ms = info
        sr_ch[f"{sr}Hz_{ch}ch"] += 1
        _append_row(
            cols,
            corpus="child207m_korean",
            speaker_id=f"KRCHILD_{raw_spk}",
            raw_speaker_id=raw_spk,
            utt_id=utt_id,
            audio_path=path,
            rec_key=rec_key,
            dur_ms=dur_ms,
            sample_rate=sr,
            num_channels=ch,
            active_start_ms=0,
            active_end_ms=dur_ms,
            needs_vad_trim=False,
            iso_lang="ko",
            age_raw="",
            age_years=-1,
            age_group="child_le12",
            gender="",
            device="",
            genre_or_env="vad_segment_child",
        )
    return cols, {
        "live_path": str(KOREAN_CHILD_ROOT),
        "candidates": len(items),
        "missing_or_corrupt": missing,
        "sr_ch_counts": dict(sr_ch),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def build_samromur_children(workers: int) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    t0 = time.time()
    excluded_spks = {"010363"}
    spk_to_part: Dict[str, str] = {}
    for part in ("train_part_01", "train_part_02", "train_part_03"):
        pdir = SAMROMUR_ROOT / "speech/train" / part
        for e in os.scandir(pdir):
            if e.is_dir():
                spk_to_part[e.name] = part

    tsv = SAMROMUR_ROOT / "files/metadata_train.tsv"
    items: List[Tuple[str, str, str, str, str, int, str]] = []
    excluded_leaked_utts = 0
    missing_part = 0
    for ln in tsv.read_text(encoding="utf-8").splitlines()[1:]:
        cols_tsv = ln.split("\t")
        if len(cols_tsv) < 5:
            continue
        aid, raw_spk, gender_raw, age_raw = cols_tsv[0], cols_tsv[1], cols_tsv[2], cols_tsv[3]
        if raw_spk in excluded_spks:
            excluded_leaked_utts += 1
            continue
        part = spk_to_part.get(raw_spk)
        if part is None:
            missing_part += 1
            continue
        fp = str(SAMROMUR_ROOT / "speech/train" / part / raw_spk / f"{aid}.flac")
        age_y = int(age_raw) if age_raw.isdigit() else -1
        items.append((raw_spk, aid, fp, f"{raw_spk}/{part}", age_raw, age_y, norm_gender(gender_raw)))

    infos = batch_probe_headers([x[2] for x in items], workers=workers)
    cols = _empty_cols()
    missing = missing_part
    corrupt_paths: List[str] = []
    sr_ch = Counter()
    age_groups = Counter()
    spks_le12: Set[str] = set()
    spks_gt12: Set[str] = set()
    for (raw_spk, utt_id, path, rec_key, age_raw, age_y, gender), info in zip(items, infos):
        if info is None:
            missing += 1
            if len(corrupt_paths) < 50:
                corrupt_paths.append(path)
            continue
        sr, ch, dur_ms = info
        sr_ch[f"{sr}Hz_{ch}ch"] += 1
        ag = classify_age_group(age_y, age_raw)
        age_groups[ag] += 1
        if ag == "child_le12":
            spks_le12.add(raw_spk)
        else:
            spks_gt12.add(raw_spk)
        _append_row(
            cols,
            corpus="samromur_children",
            speaker_id=f"SAMROM_{raw_spk}",
            raw_speaker_id=raw_spk,
            utt_id=utt_id,
            audio_path=path,
            rec_key=rec_key,
            dur_ms=dur_ms,
            sample_rate=sr,
            num_channels=ch,
            active_start_ms=0,
            active_end_ms=dur_ms,
            needs_vad_trim=False,
            iso_lang="is",
            age_raw=age_raw,
            age_years=age_y,
            age_group=ag,
            gender=gender,
            device="",
            genre_or_env="read_child_icelandic",
        )
    return cols, {
        "live_path": str(SAMROMUR_ROOT / "speech/train"),
        "metadata_path": str(tsv),
        "candidates": len(items),
        "excluded_leaked_speakers": sorted(excluded_spks),
        "excluded_leaked_utts": excluded_leaked_utts,
        "missing_or_corrupt": missing,
        "corrupt_or_missing_samples": corrupt_paths,
        "sr_ch_counts": dict(sr_ch),
        "age_group_utts": dict(age_groups),
        "speakers_le12": len(spks_le12),
        "speakers_gt12_only": len(spks_gt12 - spks_le12),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def build_3dspeaker(workers: int) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    t0 = time.time()
    info_csv = THREED_ROOT / "files/train_utt2info.csv"
    items: List[Tuple[str, str, str, str, str, str]] = []
    with open(info_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            utt_id = row["Utt-id"].strip()
            raw_spk = row["Spk-id"].strip()
            seg_id = row["Seg-id"].strip()
            device = row["Device"].strip()
            dist = row["Distance"].strip()
            dialect = row["Dialect"].strip()
            path = str(THREED_ROOT / "train" / raw_spk / f"{utt_id}.wav")
            genre_env = f"{dialect}|dist={dist}" if dist else dialect
            items.append((raw_spk, utt_id, path, seg_id, device, genre_env))

    infos = batch_probe_headers([x[2] for x in items], workers=workers)
    cols = _empty_cols()
    missing = 0
    sr_ch = Counter()
    dev_sr_ch = Counter()
    for (raw_spk, utt_id, path, seg_id, device, genre_env), info in zip(items, infos):
        if info is None:
            missing += 1
            continue
        sr, ch, dur_ms = info
        sr_ch[f"{sr}Hz_{ch}ch"] += 1
        dev_sr_ch[f"{device}:{sr}Hz_{ch}ch"] += 1
        _append_row(
            cols,
            corpus="3dspeaker",
            speaker_id=f"3DSPK_{raw_spk}",
            raw_speaker_id=raw_spk,
            utt_id=utt_id,
            audio_path=path,
            rec_key=seg_id,
            dur_ms=dur_ms,
            sample_rate=sr,
            num_channels=ch,
            active_start_ms=0,
            active_end_ms=dur_ms,
            needs_vad_trim=False,
            iso_lang="zh",
            age_raw="",
            age_years=-1,
            age_group="adult",
            gender="",
            device=device,
            genre_or_env=genre_env,
        )
    return cols, {
        "live_path": str(THREED_ROOT / "train"),
        "metadata_path": str(info_csv),
        "candidates": len(items),
        "missing_or_corrupt": missing,
        "sr_ch_counts": dict(sr_ch),
        "device_sr_ch_counts": dict(sorted(dev_sr_ch.items())),
        "rec_key_semantics": "Seg-id (simultaneous multi-mic capture group); device column holds Device for single-device LOO",
        "elapsed_sec": round(time.time() - t0, 2),
    }


def build_kespeech(workers: int) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    t0 = time.time()
    meta_dir = KESPEECH_ROOT / "Metadata"
    spk2age: Dict[str, str] = {}
    if (meta_dir / "spk2age").exists():
        for ln in (meta_dir / "spk2age").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                spk2age[parts[0]] = parts[1]
    spk2gender: Dict[str, str] = {}
    if (meta_dir / "spk2gender").exists():
        for ln in (meta_dir / "spk2gender").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2:
                spk2gender[parts[0]] = norm_gender(parts[1])
    utt2subd: Dict[str, str] = {}
    if (meta_dir / "phase1.utt2subdialect").exists():
        for ln in (meta_dir / "phase1.utt2subdialect").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) == 2:
                utt2subd[parts[0]] = parts[1]
    utt2env: Dict[str, str] = {}
    if (meta_dir / "phase2.utt2env").exists():
        for ln in (meta_dir / "phase2.utt2env").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) == 2:
                utt2env[parts[0]] = parts[1]

    items: List[Tuple[str, str, str, str, str]] = []
    seen_utts: Set[str] = set()
    for phase, sub_name in (("phase1", "dev_phase1"), ("phase2", "dev_phase2")):
        sdir = KESPEECH_ROOT / "Tasks/SpeakerVeri" / sub_name
        u2p: Dict[str, str] = {}
        for ln in (sdir / "wav.scp").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) == 2:
                u2p[parts[0]] = str(KESPEECH_ROOT / parts[1])
        for ln in (sdir / "utt2spk").read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2 and parts[0] in u2p and parts[0] not in seen_utts:
                seen_utts.add(parts[0])
                env = utt2subd.get(parts[0], "") if phase == "phase1" else utt2env.get(parts[0], "")
                items.append((parts[1], parts[0], u2p[parts[0]], phase, f"{phase}:{env}" if env else phase))

    infos = batch_probe_headers([x[2] for x in items], workers=workers)
    cols = _empty_cols()
    missing = 0
    sr_ch = Counter()
    phase_counts = Counter()
    for (raw_spk, utt_id, path, phase, env), info in zip(items, infos):
        if info is None:
            missing += 1
            continue
        sr, ch, dur_ms = info
        sr_ch[f"{sr}Hz_{ch}ch"] += 1
        phase_counts[phase] += 1
        age_raw = spk2age.get(raw_spk, "")
        age_y = int(age_raw) if age_raw.isdigit() else -1
        _append_row(
            cols,
            corpus="kespeech",
            speaker_id=f"KESP_{raw_spk}",
            raw_speaker_id=raw_spk,
            utt_id=utt_id,
            audio_path=path,
            rec_key=f"{raw_spk}/{phase}",
            dur_ms=dur_ms,
            sample_rate=sr,
            num_channels=ch,
            active_start_ms=0,
            active_end_ms=dur_ms,
            needs_vad_trim=False,
            iso_lang="zh",
            age_raw=age_raw,
            age_years=age_y,
            age_group=classify_age_group(age_y, age_raw),
            gender=spk2gender.get(raw_spk, ""),
            device="",
            genre_or_env=env,
        )
    return cols, {
        "live_path": str(KESPEECH_ROOT),
        "candidates": len(items),
        "missing_or_corrupt": missing,
        "sr_ch_counts": dict(sr_ch),
        "phase_utts": dict(phase_counts),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def build_cnceleb1_dev(workers: int) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    t0 = time.time()
    dev_lst_path = CNCELEB_ROOT / "CN-Celeb_flac/dev/dev.lst"
    wav_data_root = CNCELEB_ROOT / "CN-Celeb_wav/data"
    dev_spks = [ln.strip() for ln in dev_lst_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(dev_spks) == 797, f"Expected 797 CN-Celeb1 dev speakers, got {len(dev_spks)}"

    items: List[Tuple[str, str, str, str, str]] = []
    for raw_spk in sorted(dev_spks):
        sdir = wav_data_root / raw_spk
        if not sdir.exists():
            continue
        for f in sorted(os.scandir(sdir), key=lambda e: e.name):
            if not (f.is_file() and f.name.lower().endswith(".wav")):
                continue
            stem = Path(f.name).stem
            parts = stem.split("-")
            genre = parts[0] if parts else ""
            rec_key = f"{raw_spk}/{parts[0]}-{parts[1]}" if len(parts) >= 2 else f"{raw_spk}/{stem}"
            items.append((raw_spk, f"{raw_spk}/{stem}", f.path, rec_key, genre))

    infos = batch_probe_headers([x[2] for x in items], workers=workers)
    cols = _empty_cols()
    missing = 0
    sr_ch = Counter()
    genres = Counter()
    for (raw_spk, utt_id, path, rec_key, genre), info in zip(items, infos):
        if info is None:
            missing += 1
            continue
        sr, ch, dur_ms = info
        sr_ch[f"{sr}Hz_{ch}ch"] += 1
        genres[genre] += 1
        _append_row(
            cols,
            corpus="cnceleb1_dev",
            speaker_id=f"CNC1_{raw_spk}",
            raw_speaker_id=raw_spk,
            utt_id=utt_id,
            audio_path=path,
            rec_key=rec_key,
            dur_ms=dur_ms,
            sample_rate=sr,
            num_channels=ch,
            active_start_ms=0,
            active_end_ms=dur_ms,
            needs_vad_trim=False,
            iso_lang="zh",
            age_raw="",
            age_years=-1,
            age_group="adult",
            gender="",
            device="",
            genre_or_env=genre,
        )
    return cols, {
        "live_path": str(wav_data_root),
        "whitelist_path": str(dev_lst_path),
        "whitelist_speakers": len(dev_spks),
        "candidates": len(items),
        "missing_or_corrupt": missing,
        "sr_ch_counts": dict(sr_ch),
        "genre_utts": dict(genres.most_common()),
        "format_note": "Uses CN-Celeb_wav/data (verified 1:1 parity with CN-Celeb_flac/data, avoids FLAC seek overhead)",
        "elapsed_sec": round(time.time() - t0, 2),
    }


def build_tidyvoicex_train(workers: int) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    t0 = time.time()
    tv_train = TIDYVOICE_ROOT / "TidyVoiceX/TidyVoiceX_ASV/TidyVoiceX_Train"
    archives_found: List[str] = []
    for d in (TIDYVOICE_ROOT, TIDYVOICE_ROOT / "TidyVoiceX", TIDYVOICE_ROOT / "TidyVoiceX/TidyVoiceX_ASV"):
        if d.exists():
            for e in os.scandir(d):
                if e.is_file() and (e.name.endswith(".tar.gz") or e.name.endswith(".tgz") or e.name.endswith(".tar")):
                    archives_found.append(e.path)

    if not tv_train.exists():
        return _empty_cols(), {
            "status": "deferred_not_extracted",
            "live_path": str(tv_train),
            "archives_found": archives_found,
            "candidates": 0,
            "missing_or_corrupt": 0,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    items: List[Tuple[str, str, str, str, str]] = []
    for spk_e in sorted(os.scandir(tv_train), key=lambda e: e.name):
        if not spk_e.is_dir():
            continue
        raw_spk = spk_e.name
        for lang_e in sorted(os.scandir(spk_e.path), key=lambda e: e.name):
            if not lang_e.is_dir():
                continue
            lang = lang_e.name
            for f in sorted(os.scandir(lang_e.path), key=lambda e: e.name):
                if not (f.is_file() and f.name.lower().endswith(".wav")):
                    continue
                stem = Path(f.name).stem
                items.append((raw_spk, f"{raw_spk}/{lang}/{stem}", f.path, f"{raw_spk}/{lang}", lang))

    infos = batch_probe_headers([x[2] for x in items], workers=workers)
    cols = _empty_cols()
    missing = 0
    sr_ch = Counter()
    langs = Counter()
    for (raw_spk, utt_id, path, rec_key, lang), info in zip(items, infos):
        if info is None:
            missing += 1
            continue
        sr, ch, dur_ms = info
        sr_ch[f"{sr}Hz_{ch}ch"] += 1
        langs[lang] += 1
        _append_row(
            cols,
            corpus="tidyvoicex_train",
            speaker_id=f"TVX_{raw_spk}",
            raw_speaker_id=raw_spk,
            utt_id=utt_id,
            audio_path=path,
            rec_key=rec_key,
            dur_ms=dur_ms,
            sample_rate=sr,
            num_channels=ch,
            active_start_ms=0,
            active_end_ms=dur_ms,
            needs_vad_trim=False,
            iso_lang=lang,
            age_raw="",
            age_years=-1,
            age_group="unknown",
            gender="",
            device="",
            genre_or_env="commonvoice_multilingual",
        )
    return cols, {
        "status": "extracted_on_disk_ready",
        "live_path": str(tv_train),
        "archives_found": archives_found,
        "unpacked_bytes_by_script": 0,
        "candidates": len(items),
        "missing_or_corrupt": missing,
        "sr_ch_counts": dict(sr_ch),
        "num_languages": len(langs),
        "top15_languages": dict(langs.most_common(15)),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def build_seniortalk(workers: int) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    t0 = time.time()
    spk_num_re = re.compile(r"_[DS]0*(\d+)")
    meta_re = re.compile(r"_(\d+)_(\d+)-(\d+)_(\d+)-([MF])_?([MF])-")

    items: List[Tuple[str, str, str, str, str, int, str]] = []
    parsed_spks: Set[str] = set()
    for spk_e in sorted(os.scandir(SENIORTALK_ROOT), key=lambda e: e.name):
        if not spk_e.is_dir():
            continue
        dir_name = spk_e.name
        m_spk = spk_num_re.search(dir_name)
        spk_int = int(m_spk.group(1)) if m_spk else -1
        raw_spk = f"D{spk_int:03d}" if m_spk else dir_name.replace("seniortalk_mossformergan_", "")
        for f in sorted(os.scandir(spk_e.path), key=lambda e: e.name):
            if not (f.is_file() and f.name.lower().endswith(".wav")):
                continue
            stem = Path(f.name).stem
            age_raw, age_y, gender = "", -1, ""
            m = meta_re.search(stem)
            if m and spk_int >= 0:
                s1, s2 = int(m.group(1)), int(m.group(2))
                a1, a2 = int(m.group(3)), int(m.group(4))
                g1, g2 = m.group(5), m.group(6)
                if spk_int == s1:
                    age_y, age_raw, gender = a1, str(a1), g1
                    parsed_spks.add(raw_spk)
                elif spk_int == s2:
                    age_y, age_raw, gender = a2, str(a2), g2
                    parsed_spks.add(raw_spk)
            rec_part = stem.rsplit("_", 1)[0] if "_" in stem else stem
            items.append((raw_spk, stem, f.path, f"{raw_spk}/{rec_part}", age_raw, age_y, gender))

    infos = batch_probe_headers([x[2] for x in items], workers=workers)
    cols = _empty_cols()
    missing = 0
    sr_ch = Counter()
    for (raw_spk, utt_id, path, rec_key, age_raw, age_y, gender), info in zip(items, infos):
        if info is None:
            missing += 1
            continue
        sr, ch, dur_ms = info
        sr_ch[f"{sr}Hz_{ch}ch"] += 1
        _append_row(
            cols,
            corpus="seniortalk",
            speaker_id=f"SENIOR_{raw_spk}",
            raw_speaker_id=raw_spk,
            utt_id=utt_id,
            audio_path=path,
            rec_key=rec_key,
            dur_ms=dur_ms,
            sample_rate=sr,
            num_channels=ch,
            active_start_ms=0,
            active_end_ms=dur_ms,
            needs_vad_trim=False,
            iso_lang="zh",
            age_raw=age_raw,
            age_years=age_y,
            age_group="senior",
            gender=gender,
            device="",
            genre_or_env="elderly_dialogue_mossformergan",
        )
    return cols, {
        "live_path": str(SENIORTALK_ROOT),
        "candidates": len(items),
        "missing_or_corrupt": missing,
        "sr_ch_counts": dict(sr_ch),
        "speakers_with_parsed_age_gender": len(parsed_spks),
        "source_speaker_dirs": 405,
        "merged_typo_duplicate_dir": "seniortalk_mossformergan_D035搁 -> D035 (same dialogue 035_036-75_75-FF session-2, merged into 404 unique speakers)",
        "provenance_note": (
            "Raw SeniorTalk parquets were cold-archived (archive_ledger.json); live extracted corpus "
            "is seniortalk_mossformergan (405 dirs -> 404 unique elderly CN speakers after merging D035/D035搁 typo dir)."
        ),
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Strict Cross-Eval-Set Zero-Leakage Verifier
# ---------------------------------------------------------------------------

def run_zero_leakage_audit(
    all_cols: Dict[str, List[Any]],
    eval_sets: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Run strict speaker ID, audio path, and filename/utt_id leakage checks across ALL eval sets."""
    n = len(all_cols["audio_path"])
    manifest_paths: Set[str] = set(all_cols["audio_path"])
    manifest_utts: Set[str] = set(all_cols["utt_id"])

    by_corpus_raw_spks: Dict[str, Set[str]] = defaultdict(set)
    by_corpus_bnames: Dict[str, Set[str]] = defaultdict(set)
    by_corpus_utts: Dict[str, Set[str]] = defaultdict(set)
    global_spks_by_corpus: Dict[str, Set[str]] = defaultdict(set)

    for i in range(n):
        c = all_cols["corpus"][i]
        by_corpus_raw_spks[c].add(all_cols["raw_speaker_id"][i])
        global_spks_by_corpus[c].add(all_cols["speaker_id"][i])
        by_corpus_bnames[c].add(os.path.basename(all_cols["audio_path"][i]))
        by_corpus_utts[c].add(all_cols["utt_id"][i])

    # 1. Verify global speaker_id disjointness across all 10 corpora
    all_global_spks: Set[str] = set()
    cross_corpus_global_collisions = 0
    for c, spks in global_spks_by_corpus.items():
        cross_corpus_global_collisions += len(all_global_spks & spks)
        all_global_spks |= spks
    assert cross_corpus_global_collisions == 0, f"Global speaker_id collision: {cross_corpus_global_collisions}"

    eval_to_source_corpus: Dict[str, Optional[str]] = {
        "Vox1": None,
        "CN-Celeb.E": "cnceleb1_dev",
        "3DSpk_test": "3dspeaker",
        "BAAI_dev_test": "baai_child_mandarin",
        "King_eval_300": "king_asr_en_kid",
        "speechocean762_test": "speechocean762",
        "KeSpeech_test_and_SV_eval": "kespeech",
        "samromur_dev_test": "samromur_children",
        "TidyVoiceX_Dev_and_X2": "tidyvoicex_train",
        "varlen_v2_CNCeleb2": "cnceleb1_dev",
        "Tier4_online_50kids": None,
    }

    report: Dict[str, Any] = {
        "global_speaker_id_cross_corpus_collisions": cross_corpus_global_collisions,
        "eval_checks": {},
        "all_passed": True,
    }

    for ev_name, ev_data in eval_sets.items():
        ev_spks: Set[str] = ev_data["speakers"]
        ev_paths: Set[str] = ev_data["paths"]
        ev_keys: Set[str] = ev_data["rel_keys"]
        ev_bnames: Set[str] = {os.path.basename(p) for p in ev_paths}

        path_ov = manifest_paths & ev_paths
        src_c = eval_to_source_corpus.get(ev_name)

        if src_c is not None and src_c in by_corpus_raw_spks:
            same_src_spk_ov = sorted(by_corpus_raw_spks[src_c] & ev_spks)
            same_src_utt_ov = sorted(by_corpus_utts[src_c] & ev_keys)
            same_src_bname_ov = sorted(by_corpus_bnames[src_c] & ev_bnames)
        else:
            same_src_spk_ov = []
            same_src_utt_ov = []
            same_src_bname_ov = []

        any_corpus_raw_spk_ov: Dict[str, int] = {}
        for c, spks in sorted(by_corpus_raw_spks.items()):
            ov = spks & ev_spks
            if ov:
                any_corpus_raw_spk_ov[c] = len(ov)

        vox1_raw_spk_fail = (ev_name == "Vox1" and bool(any_corpus_raw_spk_ov))
        global_utt_ov = sorted(manifest_utts & ev_keys) if ev_keys else []

        passed = (
            len(path_ov) == 0
            and len(same_src_spk_ov) == 0
            and len(same_src_utt_ov) == 0
            and len(same_src_bname_ov) == 0
            and len(global_utt_ov) == 0
            and not vox1_raw_spk_fail
        )
        if not passed:
            report["all_passed"] = False

        report["eval_checks"][ev_name] = {
            "eval_speakers_count": len(ev_spks),
            "eval_paths_count": len(ev_paths),
            "path_overlap_count": len(path_ov),
            "same_source_corpus": src_c,
            "same_source_speaker_overlap": len(same_src_spk_ov),
            "same_source_utt_overlap": len(same_src_utt_ov),
            "same_source_basename_overlap": len(same_src_bname_ov),
            "global_utt_overlap": len(global_utt_ov),
            "any_corpus_raw_speaker_id_matches": any_corpus_raw_spk_ov,
            "passed": passed,
        }

    assert report["all_passed"], f"ZERO-LEAKAGE AUDIT FAILED: {json.dumps(report, indent=2)}"
    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Build & audit Phase-1 Tier-1 Public Authorized Corpora manifest (CPU-only).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--workers", type=int, default=64, help="Thread workers for fast WAV/FLAC header probing.")
    args = ap.parse_args()

    t_start = time.time()
    print(f"[build_v3_public_corpora] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, workers={args.workers}", flush=True)

    # 1. Compute & cross-verify exact King eval 300 speaker split
    king_eval300, king_split_audit = get_king_eval300_speakers()
    print(f"[King split] eval300 verified ({len(king_eval300)} spks, frozen checks={king_split_audit['frozen_trial_cross_checks']})", flush=True)

    # 2. Build all 10 corpora
    builders = [
        ("baai_child_mandarin", lambda: build_baai_child_mandarin(args.workers)),
        ("king_asr_en_kid", lambda: build_king_asr_en_kid(king_eval300, args.workers)),
        ("speechocean762", lambda: build_speechocean762(args.workers)),
        ("child207m_korean", lambda: build_child207m_korean(args.workers)),
        ("samromur_children", lambda: build_samromur_children(args.workers)),
        ("3dspeaker", lambda: build_3dspeaker(args.workers)),
        ("kespeech", lambda: build_kespeech(args.workers)),
        ("cnceleb1_dev", lambda: build_cnceleb1_dev(args.workers)),
        ("tidyvoicex_train", lambda: build_tidyvoicex_train(args.workers)),
        ("seniortalk", lambda: build_seniortalk(args.workers)),
    ]

    all_cols = _empty_cols()
    per_corpus_summary: Dict[str, Any] = {}
    total_missing = 0

    for name, fn in builders:
        print(f"  -> Building {name} ...", flush=True)
        cols, audit = fn()
        n_rows = len(cols["audio_path"])
        n_spks = len(set(cols["speaker_id"]))
        tot_ms = int(sum(cols["dur_ms"]))
        tot_hrs = round(tot_ms / 3_600_000.0, 3)
        miss = int(audit.get("missing_or_corrupt", 0))
        total_missing += miss

        audit["verified_speakers"] = n_spks
        audit["verified_utterances"] = n_rows
        audit["verified_hours"] = tot_hrs
        audit["avg_dur_sec"] = round((tot_ms / 1000.0) / max(n_rows, 1), 3)
        per_corpus_summary[name] = audit

        for k in all_cols:
            all_cols[k].extend(cols[k])

        print(
            f"     [{name}] spks={n_spks:,} utts={n_rows:,} hrs={tot_hrs:,.2f}h "
            f"missing={miss} ({audit['elapsed_sec']}s)",
            flush=True,
        )

    # 3. Collect ALL Tier 1-3 (+ bonus) eval sets and run strict zero-leakage checks
    print("  -> Running strict cross-eval-set zero-leakage audit ...", flush=True)
    eval_sets = collect_all_eval_sets(king_eval300)
    leakage_report = run_zero_leakage_audit(all_cols, eval_sets)
    print(f"     Zero-leakage audit ALL PASSED ({len(leakage_report['eval_checks'])} eval sets checked).", flush=True)

    # 4. Write ZSTD Parquet manifest + JSON summary
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = args.out_dir / "tier1_public_manifest.parquet"
    out_summary = args.out_dir / "tier1_public_summary.json"

    table = pa.table(all_cols, schema=MANIFEST_SCHEMA)
    pq.write_table(table, out_parquet, compression="zstd", compression_level=6)

    parquet_bytes = out_parquet.stat().st_size
    parquet_mib = round(parquet_bytes / (1024 * 1024), 3)
    assert parquet_mib < 500.0, f"Parquet footprint {parquet_mib} MiB exceeds 500 MiB limit!"

    # Read back Parquet row count & verify integrity
    pf = pq.ParquetFile(out_parquet)
    assert pf.metadata.num_rows == len(all_cols["audio_path"]), "Parquet read-back row count mismatch!"

    total_utts = len(all_cols["audio_path"])
    total_spks = len(set(all_cols["speaker_id"]))
    total_hours = round(sum(all_cols["dur_ms"]) / 3_600_000.0, 3)

    summary: Dict[str, Any] = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "cpu_only_enforced": True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "totals": {
            "corpora_included": sum(1 for v in per_corpus_summary.values() if v["verified_utterances"] > 0),
            "verified_speakers": total_spks,
            "verified_utterances": total_utts,
            "verified_hours": total_hours,
            "total_missing_or_corrupt": total_missing,
        },
        "files": {
            "manifest_parquet": str(out_parquet),
            "parquet_bytes": parquet_bytes,
            "parquet_mib": parquet_mib,
            "footprint_lt_500_mib": parquet_mib < 500.0,
            "parquet_row_groups": pf.metadata.num_row_groups,
        },
        "king_eval300_split_verification": king_split_audit,
        "corpora": per_corpus_summary,
        "zero_leakage_audit": leakage_report,
        "elapsed_total_sec": round(time.time() - t_start, 2),
    }

    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary_bytes = out_summary.stat().st_size
    print(
        f"\n[DONE] Wrote {out_parquet} ({parquet_mib:.2f} MiB, {total_utts:,} rows, {total_spks:,} spks, {total_hours:,.2f} hrs)\n"
        f"       Wrote {out_summary} ({summary_bytes:,} bytes)\n"
        f"       Total missing/corrupt={total_missing}, Zero-leakage ALL PASSED, elapsed={summary['elapsed_total_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
