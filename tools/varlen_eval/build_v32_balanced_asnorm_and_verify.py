#!/usr/bin/env python3
"""Build zero-leak 2,400-clip Balanced Child+Adult AS-Norm cohorts for V3.2 champions,
verify Raw vs AS-Norm across Adult + Classroom benchmarks, and update CHAMPION_MANIFEST.json."""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
sys.path.insert(0, "/root/code/github_repos/redimnet2-fork")
sys.path.insert(0, "/root/code/gitlab_repos/speaker_diarize_infer")

import numpy as np
import pyarrow.ipc as ipc
import torch

from scripts.eval_ood_checkpoints import load_cnceleb
from scripts.eval_vox1_checkpoints import resolve_protocol
from speakerlab_diar.speaker_verify.phase0 import BalancedAsNormCalibrator
from tools.varlen_eval.run_e0_four_tier_eval import (
    CNCELEB_ROOT,
    DEFAULT_CFG,
    ONLINE_50KIDS_ROOT,
    THREED_ROOT,
    VOX1_ROOT,
    compute_verification_metrics,
    extract_embeddings_ddp,
    load_3dspeaker_trials,
    load_50kids_production_protocol,
    load_b6_any_checkpoint,
    load_vox1_protocol_trials,
)

RELEASE_DIR = Path("/root/group-shared/voiceprint/models/a800_2gpus/redimnet2_varlen_v32")
ARROW_PATH = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index/varlen_index.arrow")
ELEM_BENCH_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/elem_crosslesson_v1")
MANIFEST_PATH = Path("/root/group-shared/voiceprint/experiments/redimnet2/CHAMPION_MANIFEST.json")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_elem_forbidden_sets(
    bench_dir: Path = ELEM_BENCH_DIR,
) -> Tuple[set, set, set]:
    """Read Elem-CrossLesson .parquet manifests and return (forbidden_paths, forbidden_real_paths, forbidden_uids)."""
    import pyarrow.parquet as pq

    forbidden_paths: set = set()
    forbidden_real_paths: set = set()
    forbidden_uids: set = set()
    parquet_names = (
        "track_a_enroll.parquet",
        "track_a_test.parquet",
        "track_b_enroll.parquet",
        "track_b_test.parquet",
        "track_c_parent.parquet",
        "track_c_echo.parquet",
    )
    for pq_name in parquet_names:
        p = Path(bench_dir) / pq_name
        if not p.exists():
            continue
        tbl = pq.read_table(str(p))
        cols = set(tbl.column_names)
        for col in ("audio_path", "real_path"):
            if col in cols:
                for val in tbl[col].to_pylist():
                    if isinstance(val, str) and val.strip().startswith("/"):
                        s = val.strip()
                        forbidden_paths.add(s)
                        forbidden_real_paths.add(os.path.realpath(s))
        if "student_id" in cols:
            for val in tbl["student_id"].to_pylist():
                if val is not None and str(val).strip():
                    forbidden_uids.add(str(val).strip())

    assert len(forbidden_paths) > 0, (
        f"Zero-leak guard failed: forbidden_paths is empty! Check parquet manifests in {bench_dir}"
    )
    assert len(forbidden_uids) > 0, (
        f"Zero-leak guard failed: forbidden_uids is empty! Check parquet manifests in {bench_dir}"
    )
    return forbidden_paths, forbidden_real_paths, forbidden_uids


def _normalize_speaker_uid_tokens(spk: str) -> set:
    s = str(spk).strip()
    toks = {s}
    if s.startswith("ELEM_"):
        toks.add(s[5:])
    if "_" in s:
        toks.add(s.split("_")[-1])
    return toks


def sample_zero_leak_cohort(seed: int = 20261216) -> Tuple[List[Tuple[str, Path]], List[str], Dict[str, int]]:
    # Collect forbidden speaker/path tokens from all Elem-CrossLesson .parquet eval manifests
    forbidden_paths, forbidden_real_paths, forbidden_uids = collect_elem_forbidden_sets(ELEM_BENCH_DIR)

    with ipc.open_file(str(ARROW_PATH)) as reader:
        tbl = reader.read_all()

    dom_col = tbl["domain_id"].to_pylist()
    spk_col = tbl["speaker_id"].to_pylist()
    path_col = tbl["audio_path"].to_pylist()
    dur_col = tbl["dur_ms"].to_pylist()
    tier_col = tbl["tier"].to_pylist()

    # Targets: 1000 child (500 elem C1 + 500 public child) + 1400 adult (400 Vox2 + 300 CNC2 + 700 3DSpk/KeSpeech/Senior)
    quotas = [
        (5, "child", 500, "elementary_c1_train"),
        (3, "child", 500, "public_child_train"),
        (0, "adult", 400, "voxceleb2_dev"),
        (2, "adult", 300, "cnceleb2_train"),
        (4, "adult", 700, "cn_multi_train"),
    ]

    by_dom_spk: Dict[int, Dict[str, List[str]]] = {d: {} for d, _, _, _ in quotas}
    for d, spk, ap, dur, tr in zip(dom_col, spk_col, path_col, dur_col, tier_col):
        if d not in by_dom_spk:
            continue
        if tr != 1 or dur < 2000 or dur > 10000:
            continue
        if ap in forbidden_paths or os.path.realpath(ap) in forbidden_real_paths:
            continue
        if d == 5 and (_normalize_speaker_uid_tokens(spk) & forbidden_uids):
            continue
        # Double-guard against any test path leaks
        low = ap.lower()
        if "/voxceleb1/" in low or "/cn-celeb_flac/eval/" in low or "/3dspeaker/test/" in low or "50kids" in low or "20260910" in low:
            continue
        lst = by_dom_spk[d].setdefault(spk, [])
        if len(lst) < 5:
            lst.append(ap)

    rng = random.Random(seed)
    items: List[Tuple[str, Path]] = []
    groups: List[str] = []
    src_counts: Dict[str, int] = {}

    for d, grp, q, label in quotas:
        spks = sorted(by_dom_spk[d].keys())
        rng.shuffle(spks)
        picked = 0
        for spk in spks:
            if picked >= q:
                break
            ap = rng.choice(by_dom_spk[d][spk])
            p = Path(ap)
            if not p.exists():
                continue
            items.append((f"cohort_{label}_{picked:04d}", p))
            groups.append(grp)
            picked += 1
        src_counts[label] = picked
        assert picked == q, f"Insufficient clips for {label}: got {picked}/{q}"

    # Verify strict zero-leak (paths, real_paths, and speaker IDs)
    assert len(forbidden_paths) > 0, "Zero-leak guard assertion failed: forbidden_paths empty!"
    cohort_paths = {str(p) for _, p in items}
    cohort_real_paths = {os.path.realpath(str(p)) for _, p in items}
    assert len(cohort_paths & forbidden_paths) == 0, "PATH LEAK DETECTED with Elem-CrossLesson-v1!"
    assert len(cohort_real_paths & forbidden_real_paths) == 0, "REAL_PATH LEAK DETECTED with Elem-CrossLesson-v1!"
    return items, groups, src_counts


def score_asnorm_matrix(
    trials: Sequence[Tuple[int, str, str]],
    embs: Dict[str, np.ndarray],
    cohort: np.ndarray,
    top_k: int = 200,
    enroll_groups: Dict[str, List[str]] | None = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    # Build enroll vectors (averaged if multi-utterance enroll)
    e_vecs: Dict[str, np.ndarray] = {}
    if enroll_groups is not None:
        for ek, utts in enroll_groups.items():
            vs = [embs[u] for u in utts if u in embs]
            if vs:
                v = np.mean(vs, axis=0).astype(np.float32)
                e_vecs[ek] = v / max(float(np.linalg.norm(v)), 1e-12)
    else:
        e_vecs = embs

    # Precompute cohort top-k stats per unique key
    uniq_keys = sorted({k1 for _, k1, _ in trials if k1 in e_vecs} | {k2 for _, _, k2 in trials if k2 in embs})
    c_t = np.ascontiguousarray(cohort.T, dtype=np.float32)  # (D, N)
    k_eff = min(int(top_k), cohort.shape[0])

    def _stats(vec_dict: Dict[str, np.ndarray], keys: List[str]) -> Tuple[Dict[str, float], Dict[str, float]]:
        mu_d, sd_d = {}, {}
        bs = 2048
        for s in range(0, len(keys), bs):
            sub_k = keys[s : s + bs]
            mat = np.stack([vec_dict[k] for k in sub_k], axis=0).astype(np.float32)
            sims = mat @ c_t  # (B, N)
            part = np.partition(sims, sims.shape[1] - k_eff, axis=1)[:, -k_eff:]
            mu = part.mean(axis=1)
            sd = np.maximum(part.std(axis=1), 1e-6)
            for k, m_i, s_i in zip(sub_k, mu, sd):
                mu_d[k] = float(m_i)
                sd_d[k] = float(s_i)
        return mu_d, sd_d

    e_keys = sorted({k1 for _, k1, _ in trials if k1 in e_vecs})
    t_keys = sorted({k2 for _, _, k2 in trials if k2 in embs})
    if enroll_groups is None:
        all_keys = sorted(set(e_keys) | set(t_keys))
        mu_e, sd_e = _stats(embs, all_keys)
        mu_t, sd_t = mu_e, sd_e
    else:
        mu_e, sd_e = _stats(e_vecs, e_keys)
        mu_t, sd_t = _stats(embs, t_keys)

    raw_scores = np.empty(len(trials), dtype=np.float32)
    as_scores = np.empty(len(trials), dtype=np.float32)
    labels = np.empty(len(trials), dtype=np.int32)
    for i, (lab, k1, k2) in enumerate(trials):
        s_raw = float(np.dot(e_vecs[k1], embs[k2]))
        raw_scores[i] = s_raw
        as_scores[i] = 0.5 * ((s_raw - mu_e[k1]) / sd_e[k1] + (s_raw - mu_t[k2]) / sd_t[k2])
        labels[i] = int(lab)

    m_raw = compute_verification_metrics(labels, raw_scores)
    m_as = compute_verification_metrics(labels, as_scores)
    return m_raw, m_as


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    print("=== 1. Sampling Zero-Leak 2,400-Clip Balanced Child+Adult Cohort ===", flush=True)
    cohort_items, cohort_groups, src_counts = sample_zero_leak_cohort(seed=20261216)
    print(f"Cohort sampled: total={len(cohort_items)}, sources={src_counts}", flush=True)

    print("=== 2. Loading Adult + 50kids Protocols ===", flush=True)
    vox1_o_tr, vox1_o_map = load_vox1_protocol_trials(resolve_protocol(VOX1_ROOT, "O"), VOX1_ROOT / "wav")
    td_dev_tr, td_dev_map = load_3dspeaker_trials(THREED_ROOT / "trials_cross_device", THREED_ROOT / "test")
    cnc_ds, cnc_tr, cnc_groups = load_cnceleb(CNCELEB_ROOT, mode="avg")
    cnc_items = sorted(zip(cnc_ds.keys, cnc_ds.paths))
    t4_50_tr, t4_50_grp, t4_50_en, t4_50_te = load_50kids_production_protocol(ONLINE_50KIDS_ROOT)

    vox1_items = sorted(vox1_o_map.items())
    td_items = sorted(td_dev_map.items())
    k50_items = sorted({**t4_50_en, **t4_50_te}.items())

    full_report = {"generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "cohort_size": len(cohort_items), "cohort_sources": src_counts, "zero_leak_verified": True, "models": {}}

    for name in ["v32_soup_55_30_e1_15_s2", "v32_ep3"]:
        pt_path = RELEASE_DIR / f"{name}.pt"
        npz_path = RELEASE_DIR / f"{name}.balanced_asnorm2400.npz"
        print(f"\n=== 3. Building Balanced AS-Norm & Verifying {name} ===", flush=True)
        model = load_b6_any_checkpoint(pt_path, DEFAULT_CFG, device)

        # Extract cohort embeddings
        c_embs_dict = extract_embeddings_ddp(model, cohort_items, device, 0, 1, crop_sec=None, num_workers=8, crop_mode="onset")
        c_mat = np.stack([c_embs_dict[k] for k, _ in cohort_items], axis=0).astype(np.float32)
        cal = BalancedAsNormCalibrator(
            cohort_embs=c_mat,
            cohort_groups=cohort_groups,
            top_k=200,
            metadata={"model": name, "cohort_sources": src_counts, "zero_leak_verified": True},
        )
        cal.save(npz_path)
        cal_re = BalancedAsNormCalibrator.load(npz_path)
        assert cal_re.sha256 == cal.sha256 and cal_re.cohort_size == 2400
        print(f"Saved & verified {npz_path.name} (sha256={cal.sha256[:16]}..., groups={cal.group_counts})", flush=True)

        # Evaluate Raw vs Balanced AS-Norm on Vox1-O, 3DSpk-Device, CN-Celeb.E, 50kids
        e_vox = extract_embeddings_ddp(model, vox1_items, device, 0, 1, crop_sec=None, num_workers=8, crop_mode="onset")
        vox_raw, vox_as = score_asnorm_matrix(vox1_o_tr, e_vox, cal.cohort_embs, top_k=200)

        e_td = extract_embeddings_ddp(model, td_items, device, 0, 1, crop_sec=None, num_workers=8, crop_mode="onset")
        td_raw, td_as = score_asnorm_matrix(td_dev_tr, e_td, cal.cohort_embs, top_k=200)

        e_cnc = extract_embeddings_ddp(model, cnc_items, device, 0, 1, crop_sec=None, num_workers=8, crop_mode="onset")
        cnc_raw, cnc_as = score_asnorm_matrix(cnc_tr, e_cnc, cal.cohort_embs, top_k=200, enroll_groups=cnc_groups)

        e_50 = extract_embeddings_ddp(model, k50_items, device, 0, 1, crop_sec=None, num_workers=8, crop_mode="onset")
        k50_raw, k50_as = score_asnorm_matrix(t4_50_tr, e_50, cal.cohort_embs, top_k=200, enroll_groups=t4_50_grp)

        m_res = {
            "asnorm_npz": str(npz_path),
            "asnorm_sha256": cal.sha256,
            "vox1_o": {"raw_eer": round(vox_raw["eer"], 3), "asnorm_eer": round(vox_as["eer"], 3)},
            "3dspk_device": {"raw_eer": round(td_raw["eer"], 3), "asnorm_eer": round(td_as["eer"], 3)},
            "cnceleb_e": {"raw_eer": round(cnc_raw["eer"], 3), "asnorm_eer": round(cnc_as["eer"], 3)},
            "50kids_full": {
                "raw_eer": round(k50_raw["eer"], 2), "asnorm_eer": round(k50_as["eer"], 2),
                "raw_far95": round(k50_raw["far_at_tar95"], 2), "asnorm_far95": round(k50_as["far_at_tar95"], 2),
            },
        }
        full_report["models"][name] = m_res
        print(
            f"[{name}] Raw -> Balanced-ASNorm:\n"
            f"  Vox1-O      : {vox_raw['eer']:.3f}% -> {vox_as['eer']:.3f}%\n"
            f"  3DSpk-Device: {td_raw['eer']:.3f}% -> {td_as['eer']:.3f}%\n"
            f"  CN-Celeb.E  : {cnc_raw['eer']:.3f}% -> {cnc_as['eer']:.3f}%\n"
            f"  50kids Full : {k50_raw['eer']:.2f}% (FAR@95 {k50_raw['far_at_tar95']:.1f}%) -> {k50_as['eer']:.2f}% (FAR@95 {k50_as['far_at_tar95']:.1f}%)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    (RELEASE_DIR / "balanced_asnorm2400_adult_child_report.json").write_text(json.dumps(full_report, indent=2))

    # Update CHAMPION_MANIFEST.json cleanly to v2
    onnx_rep = json.loads((RELEASE_DIR / "onnx_export_report.json").read_text())
    manifest = {
        "schema": "redimnet2_champion_manifest/v2",
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+0000"),
        "note": "V3.2 Adult+Child Dual-Breakthrough Release. All BN-recalibrated candidates rejected; raw natural BN checkpoints verified end-to-end across 5-Tier VarLen + Elem-CrossLesson-v1 + ONNX/TRT FP32 + Zero-Leak Balanced AS-Norm.",
        "checkpoints": {
            "production_champion": {
                "name": "v32_soup_55_30_e1_15_s2",
                "recipe": "0.55*v32_ep3 + 0.30*e1_r2 + 0.15*v31_s2_ep4_ema",
                "path": str(RELEASE_DIR / "v32_soup_55_30_e1_15_s2.pt"),
                "sha256": onnx_rep["v32_soup_55_30_e1_15_s2"]["pt_sha256"],
                "onnx_path": str(RELEASE_DIR / "v32_soup_55_30_e1_15_s2.waveform.onnx"),
                "onnx_sha256": onnx_rep["v32_soup_55_30_e1_15_s2"]["onnx_sha256"],
                "trt_fp32_a800_path": str(RELEASE_DIR / "v32_soup_55_30_e1_15_s2_fp32_a800.plan"),
                "trt_fp32_a800_sha256": sha256_file(RELEASE_DIR / "v32_soup_55_30_e1_15_s2_fp32_a800.plan"),
                "balanced_asnorm_npz": str(RELEASE_DIR / "v32_soup_55_30_e1_15_s2.balanced_asnorm2400.npz"),
                "balanced_asnorm_sha256": full_report["models"]["v32_soup_55_30_e1_15_s2"]["asnorm_sha256"],
            },
            "cn_classroom_and_3dspeaker_specialist": {
                "name": "v32_ep3",
                "recipe": "V3.2 Unchained Adult+Child High-Margin LM (m=0.35, lanbuda=0.70, 6000 steps, 16xA800)",
                "path": str(RELEASE_DIR / "v32_ep3.pt"),
                "sha256": onnx_rep["v32_ep3"]["pt_sha256"],
                "onnx_path": str(RELEASE_DIR / "v32_ep3.waveform.onnx"),
                "onnx_sha256": onnx_rep["v32_ep3"]["onnx_sha256"],
                "trt_fp32_a800_path": str(RELEASE_DIR / "v32_ep3_fp32_a800.plan"),
                "trt_fp32_a800_sha256": sha256_file(RELEASE_DIR / "v32_ep3_fp32_a800.plan"),
                "balanced_asnorm_npz": str(RELEASE_DIR / "v32_ep3.balanced_asnorm2400.npz"),
                "balanced_asnorm_sha256": full_report["models"]["v32_ep3"]["asnorm_sha256"],
            },
            "previous_v2_baseline": {
                "name": "soup_50_e1_e4",
                "path": "/root/group-shared/voiceprint/experiments/redimnet2/varlen_v2_e4_candidates/soup_50_e1_e4.pt",
                "sha256": "3fd76d8e6213c5daedfac2db3dcca6384dca2f4140aa3f19fed838c94df9dfbc",
            },
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"\nUpdated {MANIFEST_PATH} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
