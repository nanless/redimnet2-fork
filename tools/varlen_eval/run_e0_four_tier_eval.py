#!/usr/bin/env python3
"""Unified 8-GPU DDP 4-Tier Evaluator for ReDimNet2 B6 (E0 baseline & E1-E4 checkpoints).

Evaluates one or more checkpoints across:
  - Tier 1: Official Full-Length (Vox1-O, Vox1-E, Vox1-H, Vox1-B, VOICES, CN-Celeb.E,
            plus 3D-Speaker cross-device / cross-dialect / cross-distance)
  - Tier 2: Fixed-Duration Short-Speech Matrix ({0.5, 1.0, 2.0, 3.0, Full}s, energy-onset aligned)
            on Vox1-E (300 spks, cross-video positives), CN-Celeb.E (196 spks), and 3D-Speaker test (240 spks)
  - Tier 3: Child & Mandarin Short-Speech ({0.5, 1.0, 2.0, Full}s) on BAAI-ChildMandarin (dev+test),
            King-ASR-EN-Kid (300 holdout kids), and speechocean762/test (125 speakers)
  - Tier 4: Production 50-kids online enrollment (for_register -> not_recommended, all-pairs)
            + ONNX dynamic-length parity at {0.25, 0.5, 1, 3, 8, 16}s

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
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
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
    if isinstance(ckpt, dict) and "model_config" in ckpt and "state_dict" in ckpt:
        model = ReDimNet2Wrap(**ckpt["model_config"])
        sd = ckpt["state_dict"]
    else:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        model = ReDimNet2Wrap(**cfg["model_args"])
        raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        sd = {k.replace("backbone.", "", 1): v for k, v in raw.items() if k.startswith("backbone.")}
        if not sd:
            sd = raw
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
        # Fallback: highest-energy contiguous window of length n_req
        n_req_frm = max(1, min(n_frm, n_req // hop))
        e_cs = np.cumsum(np.insert(rms * rms, 0, 0.0))
        win_e = e_cs[n_req_frm:] - e_cs[:-n_req_frm]
        start = int(np.argmax(win_e)) * hop if len(win_e) > 0 else 0

    if start + n_req > len(wav):
        start = max(0, len(wav) - n_req)
    return wav[start : start + n_req]


class EvalWavDataset(Dataset):
    def __init__(
        self,
        items: List[Tuple[str, Path]],
        crop_sec: Optional[float] = None,
        sr: int = 16000,
        crop_mode: str = "onset",
    ):
        self.items = items
        self.crop_sec = crop_sec
        self.sr = sr
        self.crop_mode = crop_mode

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        key, path = self.items[i]
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if self.crop_mode == "sustained":
            wav = sustained_energy_crop(wav, self.crop_sec, sr=sr)
        else:
            wav = energy_onset_crop(wav, self.crop_sec, sr=sr)
        return key, np.ascontiguousarray(wav, dtype=np.float32)


def extract_embeddings_ddp(
    model: ReDimNet2Wrap,
    items: List[Tuple[str, Path]],
    device: torch.device,
    rank: int,
    world_size: int,
    crop_sec: Optional[float] = None,
    num_workers: int = 4,
    crop_mode: str = "onset",
) -> Dict[str, np.ndarray]:
    """Exact single-utterance unpadded FP32 extraction sharded across GPUs; returns full dict on rank 0."""
    my_items = items[rank::world_size]
    ds = EvalWavDataset(my_items, crop_sec=crop_sec, crop_mode=crop_mode)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=num_workers, collate_fn=lambda b: b[0])
    local_embs: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for key, wav in dl:
            t = torch.from_numpy(wav).unsqueeze(0).to(device)
            emb = model(t)
            emb = F.normalize(emb.float(), dim=-1).squeeze(0).cpu().numpy()
            local_embs[key] = emb

    if world_size == 1:
        return local_embs
    # Gather onto rank 0 only to save 7x CPU RAM on multi-GPU nodes
    gathered: Optional[List[Dict[str, np.ndarray]]] = [None] * world_size if rank == 0 else None
    dist.gather_object(local_embs, gathered, dst=0)
    if rank != 0:
        return {}
    merged: Dict[str, np.ndarray] = {}
    for g in gathered:
        if g:
            merged.update(g)
    return merged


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
    # Threshold at EER operating point (monotonic interpolation against fpr)
    eer_thresh = float(interp1d(fpr, thresholds)(eer))

    def _min_dcf(p_target: float) -> float:
        c_det = p_target * fnr + (1.0 - p_target) * fpr
        c_def = min(p_target, 1.0 - p_target)
        return float(np.min(c_det) / c_def)

    mindcf05 = _min_dcf(0.05)
    mindcf01 = _min_dcf(0.01)

    # FAR (%) at TAR = 95% (lowest FAR achieving TPR >= 0.95)
    ge95 = np.where(tpr >= 0.95)[0]
    far_at_tar95 = float(np.min(fpr[ge95]) * 100.0) if len(ge95) > 0 else 100.0

    # FRR (%) at FAR = 1% (lowest FRR achieving FPR <= 0.01)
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
    en_dict = embs_enroll
    if enroll_groups:
        en_dict = {}
        for k, members in enroll_groups.items():
            vecs = [embs_enroll[m] for m in members if m in embs_enroll]
            if vecs:
                v = np.mean(vecs, axis=0)
                en_dict[k] = v / max(np.linalg.norm(v), 1e-8)

    k1_list, k2_list, lab_list = [], [], []
    for lab, k1, k2 in trials:
        if k1 in en_dict and k2 in embs_test:
            k1_list.append(k1)
            k2_list.append(k2)
            lab_list.append(lab)
    n_tot = len(lab_list)
    if n_tot == 0:
        return compute_verification_metrics(np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64), ref_thresh=ref_thresh)

    e1_keys = list(dict.fromkeys(k1_list))
    e2_keys = list(dict.fromkeys(k2_list))
    e1_idx = {k: i for i, k in enumerate(e1_keys)}
    e2_idx = {k: i for i, k in enumerate(e2_keys)}
    M1 = np.stack([en_dict[k] for k in e1_keys], axis=0).astype(np.float32)
    M2 = np.stack([embs_test[k] for k in e2_keys], axis=0).astype(np.float32)
    i1 = np.fromiter((e1_idx[k] for k in k1_list), dtype=np.int32, count=n_tot)
    i2 = np.fromiter((e2_idx[k] for k in k2_list), dtype=np.int32, count=n_tot)

    scores = np.empty(n_tot, dtype=np.float64)
    for start in range(0, n_tot, chunk_size):
        end = min(n_tot, start + chunk_size)
        scores[start:end] = np.sum(M1[i1[start:end]] * M2[i2[start:end]], axis=1, dtype=np.float64)
    return compute_verification_metrics(np.asarray(lab_list, dtype=np.int32), scores, ref_thresh=ref_thresh)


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
            # Globally unique key even when filenames (e.g. 00001.wav) repeat across video folders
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
    test_items: List[Tuple[str, str]] = []  # (true_spk, test_key)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=None, help="name=path pairs; defaults to official_b6_lm, ptn_115, lm_1")
    ap.add_argument("--cfg", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--out-dir", type=Path, default=Path("/root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v2_e0"))
    ap.add_argument("--ledger-path", type=Path, default=None, help="JSONL eval ledger path (default: <out-dir>/varlen_eval_ledger.jsonl)")
    ap.add_argument("--skip-tier1-core", action="store_true", help="Skip Vox1/VOICES/CNC Tier 1 full eval (fast Tier 2/3/4 + 3DSpk pass)")
    ap.add_argument("--allow-skip-onnx", action="store_true", help="Explicit opt-in to skip ONNX parity when onnx/ort is missing")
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

    # Tier 1 protocols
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

    # 3D-Speaker official Tier 1 protocols
    td_dev_tr, td_dev_map = load_3dspeaker_trials(THREED_ROOT / "trials_cross_device", THREED_ROOT / "test")
    td_dia_tr, td_dia_map = load_3dspeaker_trials(THREED_ROOT / "trials_cross_dialect", THREED_ROOT / "test")
    td_dis_tr, td_dis_map = load_3dspeaker_trials(THREED_ROOT / "trials_cross_distance", THREED_ROOT / "test")
    td_union = {}
    td_union.update(td_dev_map)
    td_union.update(td_dia_map)
    td_union.update(td_dis_map)

    # Tier 2 short-duration subsets (cross-video Vox1-E 300 spks + full CNC eval + 3D-Speaker 240 spks)
    vox1_e_spk: Dict[str, List[Path]] = defaultdict(list)
    for k, p in vox1_e_map.items():
        vox1_e_spk[k.split("/")[0]].append(p)
    t2_vox1e_tr, t2_vox1e_map = make_deterministic_trials(
        vox1_e_spk, max_spks=300, pos_per_spk=10, neg_ratio=3, seed=101, cross_parent_positive=True
    )
    td_test_spk = scan_spk_dir(THREED_ROOT / "test")
    t2_td_tr, t2_td_map = make_deterministic_trials(td_test_spk, max_spks=240, pos_per_spk=10, neg_ratio=3, seed=102)

    # Tier 3 child & Mandarin short-speech subsets
    t3_baai_spk = scan_spk_dir(BAAI_CHILD_ROOT / "dev")
    for s, ps in scan_spk_dir(BAAI_CHILD_ROOT / "test").items():
        t3_baai_spk[s].extend(ps)
    t3_baai_tr, t3_baai_map = make_deterministic_trials(t3_baai_spk, max_spks=250, pos_per_spk=10, neg_ratio=3, seed=201)

    t3_king_spk = load_kaldi_spk_map(KING_KID_ROOT / "kaldi_files" / "prepared_data")
    t3_king_tr, t3_king_map = make_deterministic_trials(t3_king_spk, max_spks=300, pos_per_spk=8, neg_ratio=3, seed=202)

    t3_so_spk = load_kaldi_spk_map(SPEECHOCEAN_ROOT / "test", base_dir=SPEECHOCEAN_ROOT)
    t3_so_tr, t3_so_map = make_deterministic_trials(t3_so_spk, max_spks=150, pos_per_spk=10, neg_ratio=3, seed=203)

    # Tier 4 production 50-kids (enroll for_register -> test not_recommended, all pairs)
    t4_50kids_tr, t4_50kids_groups, t4_50kids_enroll_map, t4_50kids_test_map = load_50kids_production_protocol(
        ONLINE_50KIDS_ROOT
    )

    if rank == 0:
        save_frozen_trials(args.out_dir, "t2_vox1e_cross_video", t2_vox1e_tr)
        save_frozen_trials(args.out_dir, "t2_3dspeaker", t2_td_tr)
        save_frozen_trials(args.out_dir, "t3_baai_child", t3_baai_tr)
        save_frozen_trials(args.out_dir, "t3_king_en_kid", t3_king_tr)
        save_frozen_trials(args.out_dir, "t3_speechocean762", t3_so_tr)
        save_frozen_trials(args.out_dir, "t4_50kids_prod", t4_50kids_tr)

    all_results: Dict[str, Dict[str, object]] = {}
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
            "tier3_child": {},
            "tier3_child_sustained": {},
            "tier4_prod": {},
            "tier4_prod_sustained": {},
            "metrics_detailed": {},
        }

        def _record_metric(bucket: str, key: str, m: Dict[str, float]) -> None:
            res[bucket][key] = round(float(m["eer"]), 3)
            res["metrics_detailed"][f"{bucket}.{key}"] = m

        # Tier 1 Full-Length
        cnc_full_tau: Optional[float] = None
        if not args.skip_tier1_core:
            vox1_union = {}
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
                        cnc_full_tau = m["eer_thresh"]
        else:
            # Extract only CNC enroll wavs so Tier 2 CNC_Fullx* still scores accurately
            cnc_en_keys = sorted({m for ms in cnc_groups.values() for m in ms if m in cnc_map})
            e_cnc = extract_embeddings_ddp(model, [(k, cnc_map[k]) for k in cnc_en_keys], device, rank, world_size)

        if td_union:
            e_td = extract_embeddings_ddp(model, sorted(td_union.items()), device, rank, world_size)
            if rank == 0:
                for k_td, tr_td in (
                    ("3DSpk_Device", td_dev_tr),
                    ("3DSpk_Dialect", td_dia_tr),
                    ("3DSpk_Distance", td_dis_tr),
                ):
                    _record_metric("tier1_full", k_td, score_trials_detailed(tr_td, e_td, e_td))

        # Tier 2 Fixed-Duration Matrix ({0.25, 0.35, 0.5, 1.0, 2.0, 3.0, Full}s, onset + sustained)
        t2_short_durs = (("0.25s", 0.25), ("0.35s", 0.35), ("0.5s", 0.5), ("1.0s", 1.0), ("2.0s", 2.0), ("3.0s", 3.0))
        t2_embs = {"Full": extract_embeddings_ddp(model, sorted(t2_vox1e_map.items()), device, rank, world_size, crop_sec=None)}
        t2_embs_sus = {"Full": t2_embs["Full"]}
        for d_lbl, d_sec in t2_short_durs:
            t2_embs[d_lbl] = extract_embeddings_ddp(model, sorted(t2_vox1e_map.items()), device, rank, world_size, crop_sec=d_sec, crop_mode="onset")
            t2_embs_sus[d_lbl] = extract_embeddings_ddp(model, sorted(t2_vox1e_map.items()), device, rank, world_size, crop_sec=d_sec, crop_mode="sustained")
        if rank == 0:
            m_full = score_trials_detailed(t2_vox1e_tr, t2_embs["Full"], t2_embs["Full"])
            _record_metric("tier2_short", "Vox1E_FullxFull", m_full)
            vox1e_full_tau = m_full["eer_thresh"]
            for d_lbl, _ in t2_short_durs:
                _record_metric("tier2_short", f"Vox1E_{d_lbl}x{d_lbl}", score_trials_detailed(t2_vox1e_tr, t2_embs[d_lbl], t2_embs[d_lbl], ref_thresh=vox1e_full_tau))
                _record_metric("tier2_short", f"Vox1E_Fullx{d_lbl}", score_trials_detailed(t2_vox1e_tr, t2_embs["Full"], t2_embs[d_lbl], ref_thresh=vox1e_full_tau))
                _record_metric("tier2_short_sustained", f"Vox1E_{d_lbl}x{d_lbl}", score_trials_detailed(t2_vox1e_tr, t2_embs_sus[d_lbl], t2_embs_sus[d_lbl], ref_thresh=vox1e_full_tau))
                _record_metric("tier2_short_sustained", f"Vox1E_Fullx{d_lbl}", score_trials_detailed(t2_vox1e_tr, t2_embs_sus["Full"], t2_embs_sus[d_lbl], ref_thresh=vox1e_full_tau))

        # CN-Celeb.E short test durations against full enrollment
        cnc_test_keys = sorted({k2 for _, _, k2 in cnc_tr})
        cnc_test_items = [(k, cnc_map[k]) for k in cnc_test_keys if k in cnc_map]
        for d_lbl, d_sec in t2_short_durs:
            e_cnc_short = extract_embeddings_ddp(model, cnc_test_items, device, rank, world_size, crop_sec=d_sec, crop_mode="onset")
            e_cnc_sus = extract_embeddings_ddp(model, cnc_test_items, device, rank, world_size, crop_sec=d_sec, crop_mode="sustained")
            if rank == 0:
                _record_metric("tier2_short", f"CNC_Fullx{d_lbl}", score_trials_detailed(cnc_tr, e_cnc, e_cnc_short, enroll_groups=cnc_groups, ref_thresh=cnc_full_tau))
                _record_metric("tier2_short_sustained", f"CNC_Fullx{d_lbl}", score_trials_detailed(cnc_tr, e_cnc, e_cnc_sus, enroll_groups=cnc_groups, ref_thresh=cnc_full_tau))

        # 3D-Speaker short test durations against full enrollment
        if t2_td_tr:
            e_td_full = extract_embeddings_ddp(model, sorted(t2_td_map.items()), device, rank, world_size, crop_sec=None)
            td_full_tau = score_trials_detailed(t2_td_tr, e_td_full, e_td_full)["eer_thresh"] if rank == 0 else None
            for d_lbl, d_sec in t2_short_durs:
                e_td_short = extract_embeddings_ddp(model, sorted(t2_td_map.items()), device, rank, world_size, crop_sec=d_sec, crop_mode="onset")
                e_td_sus = extract_embeddings_ddp(model, sorted(t2_td_map.items()), device, rank, world_size, crop_sec=d_sec, crop_mode="sustained")
                if rank == 0:
                    _record_metric("tier2_short", f"3DSpk_Fullx{d_lbl}", score_trials_detailed(t2_td_tr, e_td_full, e_td_short, ref_thresh=td_full_tau))
                    _record_metric("tier2_short_sustained", f"3DSpk_Fullx{d_lbl}", score_trials_detailed(t2_td_tr, e_td_full, e_td_sus, ref_thresh=td_full_tau))

        # Tier 3 Child & Mandarin Short-Speech ({0.25, 0.35, 0.5, 1.0, 2.0, Full}s)
        t3_short_durs = (("0.25s", 0.25), ("0.35s", 0.35), ("0.5s", 0.5), ("1.0s", 1.0), ("2.0s", 2.0))
        for tag, tr_list, path_map in (
            ("BAAI_Child", t3_baai_tr, t3_baai_map),
            ("King_EN_Kid", t3_king_tr, t3_king_map),
            ("SpeechOcean", t3_so_tr, t3_so_map),
        ):
            if not tr_list:
                continue
            em_full = extract_embeddings_ddp(model, sorted(path_map.items()), device, rank, world_size, crop_sec=None)
            t3_full_tau = None
            if rank == 0:
                m_f = score_trials_detailed(tr_list, em_full, em_full)
                _record_metric("tier3_child", f"{tag}_Full", m_f)
                t3_full_tau = m_f["eer_thresh"]
            for d_lbl, d_sec in t3_short_durs:
                em = extract_embeddings_ddp(model, sorted(path_map.items()), device, rank, world_size, crop_sec=d_sec, crop_mode="onset")
                em_sus = extract_embeddings_ddp(model, sorted(path_map.items()), device, rank, world_size, crop_sec=d_sec, crop_mode="sustained")
                if rank == 0:
                    _record_metric("tier3_child", f"{tag}_{d_lbl}", score_trials_detailed(tr_list, em, em, ref_thresh=t3_full_tau))
                    _record_metric("tier3_child_sustained", f"{tag}_{d_lbl}", score_trials_detailed(tr_list, em_sus, em_sus, ref_thresh=t3_full_tau))

        # Tier 4 Production 50kids (enroll Full for_register -> test {0.25, 0.35, 0.5, 1.0, 2.0, Full} not_recommended)
        if t4_50kids_tr:
            e_50_en = extract_embeddings_ddp(
                model, sorted(t4_50kids_enroll_map.items()), device, rank, world_size, crop_sec=None
            )
            e_50_te_full = extract_embeddings_ddp(
                model, sorted(t4_50kids_test_map.items()), device, rank, world_size, crop_sec=None
            )
            t4_full_tau = None
            if rank == 0:
                m_f4 = score_trials_detailed(t4_50kids_tr, e_50_en, e_50_te_full, enroll_groups=t4_50kids_groups)
                _record_metric("tier4_prod", "50kids_FullxFull", m_f4)
                t4_full_tau = m_f4["eer_thresh"]
            for d_lbl, d_sec in t3_short_durs:
                e_50_te = extract_embeddings_ddp(
                    model, sorted(t4_50kids_test_map.items()), device, rank, world_size, crop_sec=d_sec, crop_mode="onset"
                )
                e_50_te_sus = extract_embeddings_ddp(
                    model, sorted(t4_50kids_test_map.items()), device, rank, world_size, crop_sec=d_sec, crop_mode="sustained"
                )
                if rank == 0:
                    _record_metric("tier4_prod", f"50kids_Fullx{d_lbl}", score_trials_detailed(t4_50kids_tr, e_50_en, e_50_te, enroll_groups=t4_50kids_groups, ref_thresh=t4_full_tau))
                    _record_metric("tier4_prod_sustained", f"50kids_Fullx{d_lbl}", score_trials_detailed(t4_50kids_tr, e_50_en, e_50_te_sus, enroll_groups=t4_50kids_groups, ref_thresh=t4_full_tau))

        if rank == 0:
            res["tier4_prod"]["onnx_parity"] = verify_onnx_parity(model, allow_skip=args.allow_skip_onnx)
            res["elapsed_sec"] = round(time.time() - t0, 1)
            all_results[name] = res
            print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            with open(args.out_dir / "e0_four_tier_results.json", "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            ledger_path = args.ledger_path if args.ledger_path is not None else (args.out_dir / "varlen_eval_ledger.jsonl")
            append_eval_ledger(ledger_path, res)

        if world_size > 1:
            dist.barrier()

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_json = args.out_dir / "e0_four_tier_results.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\nSaved 4-tier evaluation summary -> {out_json}", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
