#!/usr/bin/env python3
"""Build Phase 1 V3 unified variable-length Arrow/Parquet training index (pure CPU).

Combines:
  (a) Cleaned 232-shard base index (VoxCeleb2 / VoxBlink2 / CN-Celeb2) using Phase-0
      uint32 ms timestamps, k=2..10 CJK word islands, --min-utts-per-spk pruning, and
      EXACT PTN-115 class_id preservation (0..119273) so PTN-115 / soup_50 / E1_r2
      classification head weights stay 100% aligned.
  (b) Tier-1 public corpora manifest (tier1_public_manifest.parquet):
      - Contiguous new class_ids starting at 119274 (len(ptn_spk2id))
      - Filters out speakers with < --min-utts-per-spk trainable spoken utterances
      - Tags CN-Celeb1 singing clips as TIER_B / SUB_B2 (identical to CN-Celeb2 singing)
      - Stores num_channels, sample_rate, active_start_ms, active_end_ms, needs_vad_trim,
        and domain_id (0=vox2, 1=vb2, 2=cnc2, 3=public_child, 4=public_cn_multi, 5=elementary_c1)
  (c) Optional --elementary-dir (after human listening approval):
      - Merges ONLY Tier-C1 clips by default (or Tier-C1 + Tier-C2 with --include-c2)
      - Uses unified noncausal VAD spans from stage2_clip_scores.parquet
      - Assigns contiguous class_ids after public speakers with domain_id=5.

Outputs under --out-dir:
  - varlen_index.arrow    (uncompressed Arrow IPC for zero-copy mmap across DDP workers)
  - varlen_index.parquet  (ZSTD compressed archive)
  - spk2idx.json          (exact PTN-115 alignment + new_class_start + spk2class)
  - build_summary.json    (audit counts, domain/corpus breakdown, schema & collision checks)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.varlen_data.build_varlen_index import (
    DEFAULT_PTN115_SPK2ID,
    DEFAULT_SHARDS_DIR,
    SUB_A2,
    SUB_B2,
    SUB_B3,
    SUB_S,
    TIER_A,
    TIER_B,
    TIER_S,
    compute_bucket_mask,
    merge_intervals,
)

DEFAULT_BASE_INDEX_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v2_index")
DEFAULT_TIER1_PUBLIC_PARQUET = Path(
    "/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_public/tier1_public_manifest.parquet"
)
DEFAULT_V3_OUT_DIR = Path("/root/group-shared/voiceprint/artifacts/redimnet2/varlen_v3_index")

DOMAIN_VOX2 = 0
DOMAIN_VB2 = 1
DOMAIN_CNC2 = 2
DOMAIN_PUBLIC_CHILD = 3
DOMAIN_PUBLIC_CN_MULTI = 4
DOMAIN_ELEMENTARY_C1 = 5

DOMAIN_ID_TO_NAME: Dict[int, str] = {
    DOMAIN_VOX2: "vox2",
    DOMAIN_VB2: "vb2",
    DOMAIN_CNC2: "cnc2",
    DOMAIN_PUBLIC_CHILD: "public_child",
    DOMAIN_PUBLIC_CN_MULTI: "public_cn_multi",
    DOMAIN_ELEMENTARY_C1: "elementary_c1",
}

PUBLIC_CHILD_CORPORA: Set[str] = {
    "baai_child_mandarin",
    "child207m_korean",
    "king_asr_en_kid",
    "samromur_children",
}
PUBLIC_CHILD_AGE_GROUPS: Set[str] = {"child_le12", "teen_13_17"}

PUBLIC_DATASET_ID_OFFSET = 10
ELEMENTARY_DATASET_ID = 30

V3_ARROW_SCHEMA = pa.schema([
    ("speaker_id", pa.string()),
    ("dataset_id", pa.uint8()),
    ("domain_id", pa.uint8()),
    ("audio_path", pa.string()),
    ("rec_key", pa.string()),
    ("tier", pa.uint8()),
    ("sub_tier", pa.uint8()),
    ("dur_ms", pa.uint32()),
    ("rms_db", pa.float32()),
    ("snr_db", pa.float32()),
    ("mect_cos", pa.float32()),
    ("clip_sim", pa.float32()),
    ("iso_lang", pa.string()),
    ("vad_starts_ms", pa.list_(pa.uint32())),
    ("vad_ends_ms", pa.list_(pa.uint32())),
    ("word_starts_ms", pa.list_(pa.uint32())),
    ("word_ends_ms", pa.list_(pa.uint32())),
    ("word_flags", pa.list_(pa.uint8())),
    ("bucket_mask", pa.uint16()),
    ("num_channels", pa.uint8()),
    ("sample_rate", pa.uint32()),
    ("active_start_ms", pa.uint32()),
    ("active_end_ms", pa.uint32()),
    ("needs_vad_trim", pa.bool_()),
    ("class_id", pa.int32()),
])


def classify_public_domain_id(corpus: str, age_group: str) -> int:
    """Map Tier-1 public corpus/age_group to domain_id 3 (public_child) or 4 (public_cn_multi)."""
    c = (corpus or "").strip().lower()
    ag = (age_group or "").strip().lower()
    if c in PUBLIC_CHILD_CORPORA or ag in PUBLIC_CHILD_AGE_GROUPS:
        return DOMAIN_PUBLIC_CHILD
    return DOMAIN_PUBLIC_CN_MULTI


def _read_arrow_or_parquet(index_dir: Path) -> pa.Table:
    arrow_p = index_dir / "varlen_index.arrow"
    if arrow_p.exists():
        with pa.memory_map(str(arrow_p), "r") as src:
            return pa_ipc.open_file(src).read_all()
    pq_p = index_dir / "varlen_index.parquet"
    if pq_p.exists():
        return pq.read_table(pq_p)
    raise FileNotFoundError(f"Neither varlen_index.arrow nor varlen_index.parquet found under {index_dir}")


def _cast_list_uint32(arr: pa.ChunkedArray | pa.Array) -> pa.Array:
    target = pa.list_(pa.uint32())
    if arr.type == target:
        return arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr
    return pc.cast(arr, target).combine_chunks()


def _parse_vad_intervals_ms(
    vad_json: Optional[str],
    dur_ms: int,
    merge_gap_s: float = 0.40,
    min_span_s: float = 0.25,
    max_spans: int = 4,
) -> Tuple[List[int], List[int]]:
    """Parse stage2_clip_scores vad_intervals_json into sorted top-4 uint32 ms spans."""
    dur_s = dur_ms / 1000.0
    spans: List[Tuple[float, float]] = []
    if vad_json and vad_json not in ("[]", "null", ""):
        try:
            raw = json.loads(vad_json)
            for it in raw:
                if isinstance(it, (list, tuple)) and len(it) >= 2:
                    s = max(0.0, min(dur_s, float(it[0])))
                    e = max(0.0, min(dur_s, float(it[1])))
                    if e > s:
                        spans.append((s, e))
                elif isinstance(it, dict) and "s" in it and "e" in it:
                    s = max(0.0, min(dur_s, float(it["s"])))
                    e = max(0.0, min(dur_s, float(it["e"])))
                    if e > s:
                        spans.append((s, e))
        except Exception:
            spans = []
    merged = [sp for sp in merge_intervals(spans, gap=merge_gap_s) if (sp[1] - sp[0]) >= min_span_s]
    if not merged:
        if dur_ms >= int(round(min_span_s * 1000)):
            return [0], [min(0xFFFFFFFF, max(0, int(dur_ms)))]
        return [], []
    top = sorted(merged, key=lambda x: -(x[1] - x[0]))[:max_spans]
    top.sort()
    s_ms = [min(0xFFFFFFFF, max(0, int(round(s * 1000)))) for s, _ in top]
    e_ms = [min(0xFFFFFFFF, max(0, int(round(e * 1000)))) for _, e in top]
    return s_ms, e_ms


def _stratified_public_slice(tbl: pa.Table, limit: int) -> pa.Table:
    """Take a speaker-coherent stratified slice across all public corpora for dry-run builds."""
    if limit <= 0 or tbl.num_rows <= limit:
        return tbl
    corpora = tbl["corpus"].to_pylist()
    spks = tbl["speaker_id"].to_pylist()
    by_corpus_spk: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for i, (c, s) in enumerate(zip(corpora, spks)):
        by_corpus_spk[c][s].append(i)

    n_corpora = len(by_corpus_spk)
    per_corpus = max(1, limit // max(n_corpora, 1))
    picked: List[int] = []
    for c in sorted(by_corpus_spk.keys()):
        c_picked: List[int] = []
        # Include speakers with >= 4 clips cleanly until corpus quota is met
        for s in sorted(by_corpus_spk[c].keys()):
            idxs = by_corpus_spk[c][s]
            if len(c_picked) + len(idxs) > per_corpus and len(c_picked) > 0:
                if len(idxs) > per_corpus:
                    # Cap huge single speakers (e.g. child207m ~1000 utts/spk) so multiple speakers fit
                    need = per_corpus - len(c_picked)
                    if need >= 4:
                        c_picked.extend(idxs[:need])
                    break
                continue
            if len(idxs) > per_corpus:
                c_picked.extend(idxs[:per_corpus])
                break
            c_picked.extend(idxs)
            if len(c_picked) >= per_corpus:
                break
        picked.extend(c_picked)
    picked = sorted(set(picked))[:limit]
    return tbl.take(pa.array(picked, type=pa.int64()))


def _load_and_normalize_base_table(
    base_dir: Path,
    ptn_spk2id: Dict[str, int],
    min_utts_per_spk: int = 4,
    base_limit: int = 0,
) -> Tuple[pa.Table, Dict[str, Any]]:
    """Load 232-shard base Arrow index, upcast to uint32, prune thin classes, and align class_id to PTN-115."""
    tbl = _read_arrow_or_parquet(base_dir)
    n_in = tbl.num_rows
    if base_limit > 0 and tbl.num_rows > base_limit:
        # Take a speaker-coherent prefix slice (or stratified across dataset_id 0/1/2)
        ds_col = tbl["dataset_id"].to_numpy(zero_copy_only=False)
        per_ds = max(1, base_limit // 3)
        parts = []
        for ds_id in (0, 1, 2):
            idxs = np.nonzero(ds_col == ds_id)[0][:per_ds]
            if len(idxs) > 0:
                parts.append(idxs)
        if parts:
            take_idx = np.sort(np.concatenate(parts))[:base_limit]
            tbl = tbl.take(pa.array(take_idx, type=pa.int64()))
        else:
            tbl = tbl.slice(0, base_limit)

    spk_list = tbl["speaker_id"].to_pylist()
    sub_list = tbl["sub_tier"].to_numpy(zero_copy_only=False)
    bmask_arr = tbl["bucket_mask"].to_numpy(zero_copy_only=False)
    dur_arr = tbl["dur_ms"].to_numpy(zero_copy_only=False).astype(np.uint32)

    # Filter out rows missing from ptn_spk2id or invalid duration/bucket_mask
    in_ptn = np.array([s in ptn_spk2id for s in spk_list], dtype=bool)
    valid_row = in_ptn & (dur_arr >= 250) & (bmask_arr > 0)

    # Count trainable spoken clips (excluding singing B2=32 and gray B3=33) per speaker
    spk_trainable: Counter = Counter()
    for s, sub, ok in zip(spk_list, sub_list, valid_row):
        if ok and int(sub) not in (SUB_B2, SUB_B3):
            spk_trainable[s] += 1

    keep_spks = {s for s, cnt in spk_trainable.items() if cnt >= min_utts_per_spk}
    dropped_thin_spks = {s for s, cnt in spk_trainable.items() if cnt < min_utts_per_spk}
    keep_mask = np.array([bool(ok) and (s in keep_spks) for s, ok in zip(spk_list, valid_row)], dtype=bool)
    tbl = tbl.filter(pa.array(keep_mask))

    n_kept = tbl.num_rows
    kept_spks = tbl["speaker_id"].to_pylist()
    ptn_cls_ids = np.array([int(ptn_spk2id[s]) for s in kept_spks], dtype=np.int32)
    ds_u8 = pc.cast(tbl["dataset_id"], pa.uint8()).combine_chunks()
    dur_u32 = pc.cast(tbl["dur_ms"], pa.uint32()).combine_chunks()

    # Reassemble exact V3_ARROW_SCHEMA
    v3_base = pa.table(
        {
            "speaker_id": pc.cast(tbl["speaker_id"], pa.string()).combine_chunks(),
            "dataset_id": ds_u8,
            "domain_id": ds_u8,  # 0=vox2, 1=vb2, 2=cnc2
            "audio_path": pc.cast(tbl["audio_path"], pa.string()).combine_chunks(),
            "rec_key": pc.cast(tbl["rec_key"], pa.string()).combine_chunks(),
            "tier": pc.cast(tbl["tier"], pa.uint8()).combine_chunks(),
            "sub_tier": pc.cast(tbl["sub_tier"], pa.uint8()).combine_chunks(),
            "dur_ms": dur_u32,
            "rms_db": pc.cast(tbl["rms_db"], pa.float32()).combine_chunks(),
            "snr_db": pc.cast(tbl["snr_db"], pa.float32()).combine_chunks(),
            "mect_cos": pc.cast(tbl["mect_cos"], pa.float32()).combine_chunks(),
            "clip_sim": pc.cast(tbl["clip_sim"], pa.float32()).combine_chunks(),
            "iso_lang": pc.cast(tbl["iso_lang"], pa.string()).combine_chunks(),
            "vad_starts_ms": _cast_list_uint32(tbl["vad_starts_ms"]),
            "vad_ends_ms": _cast_list_uint32(tbl["vad_ends_ms"]),
            "word_starts_ms": _cast_list_uint32(tbl["word_starts_ms"]),
            "word_ends_ms": _cast_list_uint32(tbl["word_ends_ms"]),
            "word_flags": pc.cast(tbl["word_flags"], pa.list_(pa.uint8())).combine_chunks(),
            "bucket_mask": pc.cast(tbl["bucket_mask"], pa.uint16()).combine_chunks(),
            "num_channels": pa.array(np.ones(n_kept, dtype=np.uint8), type=pa.uint8()),
            "sample_rate": pa.array(np.full(n_kept, 16000, dtype=np.uint32), type=pa.uint32()),
            "active_start_ms": pa.array(np.zeros(n_kept, dtype=np.uint32), type=pa.uint32()),
            "active_end_ms": dur_u32,
            "needs_vad_trim": pa.array(np.zeros(n_kept, dtype=bool), type=pa.bool_()),
            "class_id": pa.array(ptn_cls_ids, type=pa.int32()),
        },
        schema=V3_ARROW_SCHEMA,
    )

    stats = {
        "input_rows": int(n_in),
        "sliced_rows": int(len(spk_list)),
        "kept_rows": int(n_kept),
        "kept_speakers": int(len(set(kept_spks))),
        "dropped_not_in_ptn": int((~in_ptn).sum()),
        "dropped_thin_speakers": int(len(dropped_thin_spks)),
        "min_class_id": int(ptn_cls_ids.min()) if n_kept > 0 else -1,
        "max_class_id": int(ptn_cls_ids.max()) if n_kept > 0 else -1,
    }
    return v3_base, stats


def _load_and_convert_public_table(
    public_parquet: Path,
    start_class_id: int,
    min_utts_per_spk: int = 4,
    public_limit: int = 0,
    forbidden_spks: Optional[Set[str]] = None,
) -> Tuple[pa.Table, Dict[str, int], Dict[str, Any]]:
    """Convert tier1_public_manifest.parquet into V3_ARROW_SCHEMA with contiguous new class_ids."""
    tbl = pq.read_table(public_parquet)
    n_in = tbl.num_rows
    if public_limit > 0 and tbl.num_rows > public_limit:
        tbl = _stratified_public_slice(tbl, public_limit)

    d = tbl.to_pydict()
    n = tbl.num_rows
    path_key = "audio_path" if "audio_path" in d else "path"

    # First pass: validate effective duration >= 250ms, determine tier/sub_tier, count trainable clips/spk
    row_meta: List[Tuple[int, int, int, int, int, int, int]] = []
    # Each entry: (orig_idx, tier, sub_tier, a_s, a_e, bmask, domain_id)
    spk_trainable: Counter = Counter()
    dropped_short = 0
    cnceleb1_singing_tagged = 0

    for i in range(n):
        corpus = str(d["corpus"][i] or "")
        spk = str(d["speaker_id"][i] or "")
        if not spk:
            continue
        if forbidden_spks and spk in forbidden_spks:
            raise ValueError(f"Speaker ID collision between public manifest and base speakers: {spk!r}")

        dur_ms = int(d["dur_ms"][i] or 0)
        needs_trim = bool(d["needs_vad_trim"][i])
        if needs_trim:
            a_s = max(0, min(dur_ms, int(d["active_start_ms"][i] or 0)))
            a_e = max(a_s, min(dur_ms, int(d["active_end_ms"][i] or dur_ms)))
            eff_ms = a_e - a_s
        else:
            a_s = 0
            a_e = dur_ms
            eff_ms = dur_ms

        if eff_ms < 250:
            dropped_short += 1
            continue

        bmask = compute_bucket_mask([(0, eff_ms)], [])
        if bmask == 0:
            dropped_short += 1
            continue

        genre = str((d["genre_or_env"][i] if "genre_or_env" in d else "") or "").strip().lower()
        if corpus == "cnceleb1_dev" and genre == "singing":
            tier = TIER_B
            sub_tier = SUB_B2
            cnceleb1_singing_tagged += 1
        else:
            tier = TIER_S
            sub_tier = SUB_S
            spk_trainable[spk] += 1

        age_group = str((d["age_group"][i] if "age_group" in d else "") or "")
        dom_id = classify_public_domain_id(corpus, age_group)
        row_meta.append((i, tier, sub_tier, a_s, a_e, bmask, dom_id))

    keep_spks = sorted(s for s, cnt in spk_trainable.items() if cnt >= min_utts_per_spk)
    dropped_thin = len([s for s, cnt in spk_trainable.items() if cnt < min_utts_per_spk])
    spk_to_cls = {s: start_class_id + idx for idx, s in enumerate(keep_spks)}
    keep_spk_set = set(spk_to_cls.keys())

    cols: Dict[str, List[Any]] = {f.name: [] for f in V3_ARROW_SCHEMA}
    corpus_kept_rows: Counter = Counter()
    corpus_kept_spks: Dict[str, Set[str]] = defaultdict(set)
    singing_kept = 0
    multich_kept = 0
    non16k_kept = 0
    trimmed_kept = 0

    for i, tier, sub_tier, a_s, a_e, bmask, dom_id in row_meta:
        spk = str(d["speaker_id"][i])
        if spk not in keep_spk_set:
            continue
        corpus = str(d["corpus"][i])
        corpus_id = int(d["corpus_id"][i] or 0)
        dur_ms = min(0xFFFFFFFF, max(0, int(d["dur_ms"][i] or 0)))
        needs_trim = bool(d["needs_vad_trim"][i])
        eff_ms = (a_e - a_s) if needs_trim else dur_ms
        sr = int(d["sample_rate"][i] or 16000)
        n_ch = max(1, min(255, int(d["num_channels"][i] or 1)))

        cols["speaker_id"].append(spk)
        cols["dataset_id"].append(min(255, PUBLIC_DATASET_ID_OFFSET + corpus_id))
        cols["domain_id"].append(dom_id)
        cols["audio_path"].append(str(d[path_key][i]))
        cols["rec_key"].append(str(d["rec_key"][i] or ""))
        cols["tier"].append(tier)
        cols["sub_tier"].append(sub_tier)
        cols["dur_ms"].append(dur_ms)
        cols["rms_db"].append(-24.0)
        cols["snr_db"].append(20.0)
        cols["mect_cos"].append(-1.0)
        cols["clip_sim"].append(-1.0)
        cols["iso_lang"].append(str((d["iso_lang"][i] if "iso_lang" in d else "") or ""))
        # VAD spans are in post-trim coordinates (for needs_vad_trim=True, dataset slices [active_start_ms, active_end_ms] first)
        cols["vad_starts_ms"].append([0])
        cols["vad_ends_ms"].append([min(0xFFFFFFFF, max(0, eff_ms))])
        cols["word_starts_ms"].append([])
        cols["word_ends_ms"].append([])
        cols["word_flags"].append([])
        cols["bucket_mask"].append(bmask)
        cols["num_channels"].append(n_ch)
        cols["sample_rate"].append(sr)
        cols["active_start_ms"].append(min(0xFFFFFFFF, max(0, a_s)))
        cols["active_end_ms"].append(min(0xFFFFFFFF, max(0, a_e)))
        cols["needs_vad_trim"].append(needs_trim)
        cols["class_id"].append(spk_to_cls[spk])

        corpus_kept_rows[corpus] += 1
        corpus_kept_spks[corpus].add(spk)
        if sub_tier == SUB_B2:
            singing_kept += 1
        if n_ch > 1:
            multich_kept += 1
        if sr != 16000:
            non16k_kept += 1
        if needs_trim:
            trimmed_kept += 1

    out_tbl = pa.table(
        {
            "speaker_id": pa.array(cols["speaker_id"], type=pa.string()),
            "dataset_id": pa.array(cols["dataset_id"], type=pa.uint8()),
            "domain_id": pa.array(cols["domain_id"], type=pa.uint8()),
            "audio_path": pa.array(cols["audio_path"], type=pa.string()),
            "rec_key": pa.array(cols["rec_key"], type=pa.string()),
            "tier": pa.array(cols["tier"], type=pa.uint8()),
            "sub_tier": pa.array(cols["sub_tier"], type=pa.uint8()),
            "dur_ms": pa.array(cols["dur_ms"], type=pa.uint32()),
            "rms_db": pa.array(cols["rms_db"], type=pa.float32()),
            "snr_db": pa.array(cols["snr_db"], type=pa.float32()),
            "mect_cos": pa.array(cols["mect_cos"], type=pa.float32()),
            "clip_sim": pa.array(cols["clip_sim"], type=pa.float32()),
            "iso_lang": pa.array(cols["iso_lang"], type=pa.string()),
            "vad_starts_ms": pa.array(cols["vad_starts_ms"], type=pa.list_(pa.uint32())),
            "vad_ends_ms": pa.array(cols["vad_ends_ms"], type=pa.list_(pa.uint32())),
            "word_starts_ms": pa.array(cols["word_starts_ms"], type=pa.list_(pa.uint32())),
            "word_ends_ms": pa.array(cols["word_ends_ms"], type=pa.list_(pa.uint32())),
            "word_flags": pa.array(cols["word_flags"], type=pa.list_(pa.uint8())),
            "bucket_mask": pa.array(cols["bucket_mask"], type=pa.uint16()),
            "num_channels": pa.array(cols["num_channels"], type=pa.uint8()),
            "sample_rate": pa.array(cols["sample_rate"], type=pa.uint32()),
            "active_start_ms": pa.array(cols["active_start_ms"], type=pa.uint32()),
            "active_end_ms": pa.array(cols["active_end_ms"], type=pa.uint32()),
            "needs_vad_trim": pa.array(cols["needs_vad_trim"], type=pa.bool_()),
            "class_id": pa.array(cols["class_id"], type=pa.int32()),
        },
        schema=V3_ARROW_SCHEMA,
    )

    stats = {
        "input_rows": int(n_in),
        "sliced_rows": int(n),
        "kept_rows": int(out_tbl.num_rows),
        "kept_speakers": int(len(spk_to_cls)),
        "dropped_short_lt_250ms": int(dropped_short),
        "dropped_thin_speakers": int(dropped_thin),
        "cnceleb1_singing_tagged_total": int(cnceleb1_singing_tagged),
        "cnceleb1_singing_kept": int(singing_kept),
        "multichannel_kept": int(multich_kept),
        "non_16khz_kept": int(non16k_kept),
        "needs_vad_trim_kept": int(trimmed_kept),
        "class_id_range": [start_class_id, start_class_id + len(spk_to_cls) - 1] if spk_to_cls else [],
        "per_corpus_rows": dict(sorted(corpus_kept_rows.items())),
        "per_corpus_speakers": {k: len(v) for k, v in sorted(corpus_kept_spks.items())},
    }
    return out_tbl, spk_to_cls, stats


def _load_and_convert_elementary_table(
    elementary_dir: Path,
    start_class_id: int,
    min_utts_per_spk: int = 4,
    include_c2: bool = False,
    scores_filename: str = "stage2_clip_scores.parquet",
    forbidden_spks: Optional[Set[str]] = None,
) -> Tuple[pa.Table, Dict[str, int], Dict[str, Any]]:
    """Convert elementary classroom stage2_clip_scores.parquet (Tier-C1, optional Tier-C2) to V3_ARROW_SCHEMA."""
    scores_path = elementary_dir / scores_filename if elementary_dir.is_dir() else elementary_dir
    if not scores_path.exists():
        raise FileNotFoundError(f"Elementary stage2 scores parquet not found: {scores_path}")

    tbl = pq.read_table(scores_path)
    d = tbl.to_pydict()
    n = tbl.num_rows
    allowed_tiers = {"Tier-C1", "Tier-C2"} if include_c2 else {"Tier-C1"}

    row_meta: List[Tuple[int, str, int, int, int, List[int], List[int], int]] = []
    # (orig_idx, prefixed_spk, tier_u8, sub_u8, dur_ms, vad_s_ms, vad_e_ms, bmask)
    spk_cnt: Counter = Counter()
    tier_in_counts: Counter = Counter()
    dropped_invalid = 0

    for i in range(n):
        raw_tier = str(d["tier"][i] or "")
        tier_in_counts[raw_tier] += 1
        if raw_tier not in allowed_tiers:
            continue
        if "valid_emb" in d and d["valid_emb"][i] is False:
            dropped_invalid += 1
            continue
        raw_sid = str(d["student_id"][i] or "").strip()
        if not raw_sid:
            dropped_invalid += 1
            continue
        spk = f"ELEM_{raw_sid}"
        if forbidden_spks and spk in forbidden_spks:
            raise ValueError(f"Speaker ID collision for elementary student: {spk!r}")

        dur_s = float((d["audio_duration_sec"][i] if "audio_duration_sec" in d else 0.0) or 0.0)
        dur_ms = min(0xFFFFFFFF, max(0, int(round(dur_s * 1000.0))))
        if dur_ms < 250:
            dropped_invalid += 1
            continue

        vad_s_ms, vad_e_ms = _parse_vad_intervals_ms(
            (d["vad_intervals_json"][i] if "vad_intervals_json" in d else None),
            dur_ms=dur_ms,
        )
        if not vad_s_ms:
            dropped_invalid += 1
            continue
        bmask = compute_bucket_mask(list(zip(vad_s_ms, vad_e_ms)), [])
        if bmask == 0:
            dropped_invalid += 1
            continue

        if raw_tier == "Tier-C1":
            tier_u8, sub_u8 = TIER_S, SUB_S
        else:
            tier_u8, sub_u8 = TIER_A, SUB_A2

        spk_cnt[spk] += 1
        row_meta.append((i, spk, tier_u8, sub_u8, dur_ms, vad_s_ms, vad_e_ms, bmask))

    keep_spks = sorted(s for s, cnt in spk_cnt.items() if cnt >= min_utts_per_spk)
    dropped_thin = len([s for s, cnt in spk_cnt.items() if cnt < min_utts_per_spk])
    spk_to_cls = {s: start_class_id + idx for idx, s in enumerate(keep_spks)}
    keep_spk_set = set(spk_to_cls.keys())

    cols: Dict[str, List[Any]] = {f.name: [] for f in V3_ARROW_SCHEMA}
    c1_kept = 0
    c2_kept = 0

    for i, spk, tier_u8, sub_u8, dur_ms, vad_s_ms, vad_e_ms, bmask in row_meta:
        if spk not in keep_spk_set:
            continue
        rk = str((d["student_lesson_key"][i] if "student_lesson_key" in d else "") or (d["lesson_id"][i] if "lesson_id" in d else "") or "")
        track = str((d["track"][i] if "track" in d else "yw") or "yw").lower()
        iso_lang = "en" if track == "yy" else "zh"
        sr = int((d["samplerate"][i] if "samplerate" in d else 16000) or 16000)

        def _safe_float(col_name: str, default: float) -> float:
            if col_name not in d:
                return default
            v = d[col_name][i]
            if v is None:
                return default
            fv = float(v)
            return fv if math.isfinite(fv) else default

        cols["speaker_id"].append(spk)
        cols["dataset_id"].append(ELEMENTARY_DATASET_ID)
        cols["domain_id"].append(DOMAIN_ELEMENTARY_C1)
        cols["audio_path"].append(str(d["audio_path"][i]))
        cols["rec_key"].append(rk)
        cols["tier"].append(tier_u8)
        cols["sub_tier"].append(sub_u8)
        cols["dur_ms"].append(dur_ms)
        cols["rms_db"].append(_safe_float("whole_rms_db", -24.0))
        cols["snr_db"].append(20.0)
        cols["mect_cos"].append(_safe_float("cos_mect_centroid", -1.0))
        cols["clip_sim"].append(_safe_float("cos_soup50_centroid", -1.0))
        cols["iso_lang"].append(iso_lang)
        cols["vad_starts_ms"].append(vad_s_ms)
        cols["vad_ends_ms"].append(vad_e_ms)
        cols["word_starts_ms"].append([])
        cols["word_ends_ms"].append([])
        cols["word_flags"].append([])
        cols["bucket_mask"].append(bmask)
        cols["num_channels"].append(1)
        cols["sample_rate"].append(sr)
        cols["active_start_ms"].append(0)
        cols["active_end_ms"].append(dur_ms)
        cols["needs_vad_trim"].append(False)
        cols["class_id"].append(spk_to_cls[spk])

        if tier_u8 == TIER_S:
            c1_kept += 1
        else:
            c2_kept += 1

    out_tbl = pa.table(
        {
            "speaker_id": pa.array(cols["speaker_id"], type=pa.string()),
            "dataset_id": pa.array(cols["dataset_id"], type=pa.uint8()),
            "domain_id": pa.array(cols["domain_id"], type=pa.uint8()),
            "audio_path": pa.array(cols["audio_path"], type=pa.string()),
            "rec_key": pa.array(cols["rec_key"], type=pa.string()),
            "tier": pa.array(cols["tier"], type=pa.uint8()),
            "sub_tier": pa.array(cols["sub_tier"], type=pa.uint8()),
            "dur_ms": pa.array(cols["dur_ms"], type=pa.uint32()),
            "rms_db": pa.array(cols["rms_db"], type=pa.float32()),
            "snr_db": pa.array(cols["snr_db"], type=pa.float32()),
            "mect_cos": pa.array(cols["mect_cos"], type=pa.float32()),
            "clip_sim": pa.array(cols["clip_sim"], type=pa.float32()),
            "iso_lang": pa.array(cols["iso_lang"], type=pa.string()),
            "vad_starts_ms": pa.array(cols["vad_starts_ms"], type=pa.list_(pa.uint32())),
            "vad_ends_ms": pa.array(cols["vad_ends_ms"], type=pa.list_(pa.uint32())),
            "word_starts_ms": pa.array(cols["word_starts_ms"], type=pa.list_(pa.uint32())),
            "word_ends_ms": pa.array(cols["word_ends_ms"], type=pa.list_(pa.uint32())),
            "word_flags": pa.array(cols["word_flags"], type=pa.list_(pa.uint8())),
            "bucket_mask": pa.array(cols["bucket_mask"], type=pa.uint16()),
            "num_channels": pa.array(cols["num_channels"], type=pa.uint8()),
            "sample_rate": pa.array(cols["sample_rate"], type=pa.uint32()),
            "active_start_ms": pa.array(cols["active_start_ms"], type=pa.uint32()),
            "active_end_ms": pa.array(cols["active_end_ms"], type=pa.uint32()),
            "needs_vad_trim": pa.array(cols["needs_vad_trim"], type=pa.bool_()),
            "class_id": pa.array(cols["class_id"], type=pa.int32()),
        },
        schema=V3_ARROW_SCHEMA,
    )

    stats = {
        "scores_path": str(scores_path),
        "include_c2": bool(include_c2),
        "input_rows": int(n),
        "input_tier_counts": dict(sorted(tier_in_counts.items())),
        "kept_rows": int(out_tbl.num_rows),
        "kept_c1_rows": int(c1_kept),
        "kept_c2_rows": int(c2_kept),
        "kept_speakers": int(len(spk_to_cls)),
        "dropped_invalid_or_short": int(dropped_invalid),
        "dropped_thin_speakers": int(dropped_thin),
        "class_id_range": [start_class_id, start_class_id + len(spk_to_cls) - 1] if spk_to_cls else [],
    }
    return out_tbl, spk_to_cls, stats


def build_v3_unified_index(
    out_dir: Path,
    ptn_spk2id_path: Path,
    base_index_dir: Optional[Path] = DEFAULT_BASE_INDEX_DIR,
    rebuild_shards_dir: Optional[Path] = None,
    tier1_public_parquet: Optional[Path] = DEFAULT_TIER1_PUBLIC_PARQUET,
    elementary_dir: Optional[Path] = None,
    include_c2: bool = False,
    elementary_scores_filename: str = "stage2_clip_scores.parquet",
    min_utts_per_spk: int = 4,
    base_limit: int = 0,
    public_limit: int = 0,
    workers: int = 24,
) -> Dict[str, Any]:
    """Programmatic entry point to build and validate the unified V3 Arrow/Parquet index."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(ptn_spk2id_path, "r", encoding="utf-8") as f:
        ptn_spk2id: Dict[str, int] = {str(k): int(v) for k, v in json.load(f).items()}
    num_ptn_classes = len(ptn_spk2id)
    assert num_ptn_classes > 0, "Empty ptn_spk2id.json"
    ptn_vals = set(ptn_spk2id.values())
    assert min(ptn_vals) == 0 and max(ptn_vals) == num_ptn_classes - 1 and len(ptn_vals) == num_ptn_classes, (
        f"PTN spk2id must be contiguous 0..{num_ptn_classes - 1}"
    )

    # Optional rebuild of 232-shard base via Phase-0 fixed build_varlen_index.py
    effective_base_dir = base_index_dir
    if rebuild_shards_dir is not None:
        staging_base = out_dir / "_base_rebuilt"
        cmd = [
            sys.executable,
            str(_REPO / "tools" / "varlen_data" / "build_varlen_index.py"),
            "--shards-dir", str(rebuild_shards_dir),
            "--ptn-spk2id", str(ptn_spk2id_path),
            "--out-dir", str(staging_base),
            "--min-utts-per-spk", str(min_utts_per_spk),
            "--workers", str(workers),
        ]
        print(f"[1/4] Rebuilding 232-shard base index into {staging_base} ...", flush=True)
        subprocess.run(cmd, check=True)
        effective_base_dir = staging_base

    if effective_base_dir is None:
        raise ValueError("Either base_index_dir or rebuild_shards_dir must be provided")

    print(f"[1/4] Loading & aligning base index from {effective_base_dir} ...", flush=True)
    base_tbl, base_stats = _load_and_normalize_base_table(
        effective_base_dir,
        ptn_spk2id=ptn_spk2id,
        min_utts_per_spk=min_utts_per_spk,
        base_limit=base_limit,
    )
    base_spk_set = set(base_tbl["speaker_id"].to_pylist())
    base_spk_to_cls = {s: int(ptn_spk2id[s]) for s in sorted(base_spk_set)}

    tables: List[pa.Table] = [base_tbl]
    all_spk_to_cls: Dict[str, int] = dict(base_spk_to_cls)
    new_class_start = num_ptn_classes
    next_cls_id = new_class_start
    new_class_speakers: List[str] = []

    public_stats: Dict[str, Any] = {"enabled": False}
    if tier1_public_parquet is not None:
        print(f"[2/4] Loading Tier-1 public manifest from {tier1_public_parquet} ...", flush=True)
        pub_tbl, pub_spk_to_cls, public_stats = _load_and_convert_public_table(
            tier1_public_parquet,
            start_class_id=next_cls_id,
            min_utts_per_spk=min_utts_per_spk,
            public_limit=public_limit,
            forbidden_spks=set(ptn_spk2id.keys()),
        )
        public_stats["enabled"] = True
        tables.append(pub_tbl)
        all_spk_to_cls.update(pub_spk_to_cls)
        ordered_pub = sorted(pub_spk_to_cls.items(), key=lambda kv: kv[1])
        new_class_speakers.extend(s for s, _ in ordered_pub)
        next_cls_id += len(pub_spk_to_cls)

    elem_stats: Dict[str, Any] = {"enabled": False}
    if elementary_dir is not None:
        print(f"[3/4] Loading elementary classroom scores from {elementary_dir} (include_c2={include_c2}) ...", flush=True)
        elem_tbl, elem_spk_to_cls, elem_stats = _load_and_convert_elementary_table(
            elementary_dir,
            start_class_id=next_cls_id,
            min_utts_per_spk=min_utts_per_spk,
            include_c2=include_c2,
            scores_filename=elementary_scores_filename,
            forbidden_spks=set(ptn_spk2id.keys()) | set(all_spk_to_cls.keys()),
        )
        elem_stats["enabled"] = True
        tables.append(elem_tbl)
        all_spk_to_cls.update(elem_spk_to_cls)
        ordered_elem = sorted(elem_spk_to_cls.items(), key=lambda kv: kv[1])
        new_class_speakers.extend(s for s, _ in ordered_elem)
        next_cls_id += len(elem_spk_to_cls)

    merged = pa.concat_tables(tables)
    del tables

    # Strict invariants verification before writing to disk
    cls_np = merged["class_id"].to_numpy(zero_copy_only=False)
    dom_np = merged["domain_id"].to_numpy(zero_copy_only=False)
    bmask_np = merged["bucket_mask"].to_numpy(zero_copy_only=False)
    num_total_classes = next_cls_id
    num_new_classes = num_total_classes - new_class_start

    assert merged.schema.equals(V3_ARROW_SCHEMA), f"Schema mismatch: {merged.schema}"
    assert int((bmask_np == 0).sum()) == 0, "Found rows with bucket_mask == 0"
    assert len(set(all_spk_to_cls.values())) == len(all_spk_to_cls), "Duplicate class_id detected in spk2class"
    if len(cls_np) > 0:
        assert int(cls_np.min()) >= 0 and int(cls_np.max()) < num_total_classes
        base_dom_mask = dom_np <= DOMAIN_CNC2
        new_dom_mask = dom_np >= DOMAIN_PUBLIC_CHILD
        if base_dom_mask.any():
            assert int(cls_np[base_dom_mask].max()) < new_class_start, "Base class_id overflowed PTN-115 range"
        if new_dom_mask.any():
            assert int(cls_np[new_dom_mask].min()) >= new_class_start, "New class_id collided with PTN-115 range"
            uniq_new = np.unique(cls_np[new_dom_mask])
            assert len(uniq_new) == num_new_classes
            assert int(uniq_new[0]) == new_class_start and int(uniq_new[-1]) == num_total_classes - 1

    # Domain breakdown
    domain_row_counts: Dict[str, int] = {}
    domain_spk_counts: Dict[str, int] = {}
    for dom_id, name in DOMAIN_ID_TO_NAME.items():
        m = (dom_np == dom_id)
        cnt = int(m.sum())
        domain_row_counts[f"{dom_id}_{name}"] = cnt
        domain_spk_counts[f"{dom_id}_{name}"] = int(len(np.unique(cls_np[m]))) if cnt > 0 else 0

    pq_out = out_dir / "varlen_index.parquet"
    ipc_out = out_dir / "varlen_index.arrow"
    spk_out = out_dir / "spk2idx.json"
    sum_out = out_dir / "build_summary.json"

    print(
        f"[4/4] Writing {merged.num_rows:,} rows / {num_total_classes:,} total class slots "
        f"(base=0..{new_class_start - 1}, new={num_new_classes:,}) to {out_dir} ...",
        flush=True,
    )
    pq.write_table(merged, pq_out, compression="zstd", compression_level=3)
    with pa.OSFile(str(ipc_out), "wb") as sink:
        with pa_ipc.new_file(sink, merged.schema) as writer:
            writer.write_table(merged)

    # class_to_ptn115_idx: identity 0..num_ptn_classes-1 for base slots, -1 for new classes
    class_to_ptn115_idx = list(range(num_ptn_classes)) + [-1] * num_new_classes
    spk_meta = {
        "schema_version": "v3",
        "num_classes": int(num_total_classes),
        "num_ptn_classes": int(num_ptn_classes),
        "new_class_start": int(new_class_start),
        "num_new_classes": int(num_new_classes),
        "active_base_speakers": int(len(base_spk_to_cls)),
        "active_total_speakers": int(len(all_spk_to_cls)),
        "spk2class": all_spk_to_cls,
        "new_class_speakers": new_class_speakers,
        "class_to_ptn115_idx": class_to_ptn115_idx,
    }
    with open(spk_out, "w", encoding="utf-8") as f:
        json.dump(spk_meta, f)

    summary = {
        "schema_version": "v3",
        "elapsed_sec": round(time.time() - t0, 2),
        "min_utts_per_spk": int(min_utts_per_spk),
        "total_rows": int(merged.num_rows),
        "num_total_class_slots": int(num_total_classes),
        "num_ptn_base_slots": int(num_ptn_classes),
        "new_class_start": int(new_class_start),
        "num_new_classes": int(num_new_classes),
        "active_total_speakers": int(len(all_spk_to_cls)),
        "domain_row_counts": domain_row_counts,
        "domain_speaker_counts": domain_spk_counts,
        "base": base_stats,
        "public_tier1": public_stats,
        "elementary": elem_stats,
        "files": {
            "parquet_bytes": pq_out.stat().st_size,
            "arrow_ipc_bytes": ipc_out.stat().st_size,
        },
    }
    with open(sum_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Phase 1 V3 unified Arrow/Parquet training index (CPU)")
    ap.add_argument("--base-index-dir", type=Path, default=DEFAULT_BASE_INDEX_DIR)
    ap.add_argument(
        "--rebuild-shards-dir",
        type=Path,
        default=None,
        help="Optional 232-shard dir to rebuild base cleanly with Phase-0 build_varlen_index.py first",
    )
    ap.add_argument("--ptn-spk2id", type=Path, default=DEFAULT_PTN115_SPK2ID)
    ap.add_argument("--tier1-public-parquet", type=Path, default=DEFAULT_TIER1_PUBLIC_PARQUET)
    ap.add_argument(
        "--elementary-dir",
        type=Path,
        default=None,
        help="Optional elementary classroom directory containing stage2_clip_scores.parquet (after listening approval)",
    )
    ap.add_argument("--include-c2", action="store_true", help="Include Tier-C2 in addition to Tier-C1 for ablation")
    ap.add_argument("--elementary-scores-filename", type=str, default="stage2_clip_scores.parquet")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_V3_OUT_DIR)
    ap.add_argument("--min-utts-per-spk", type=int, default=4)
    ap.add_argument("--base-limit", type=int, default=0, help="Dry-run row limit on base index (0=all)")
    ap.add_argument("--public-limit", type=int, default=0, help="Dry-run row limit on tier1 public manifest (0=all)")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    build_v3_unified_index(
        out_dir=args.out_dir,
        ptn_spk2id_path=args.ptn_spk2id,
        base_index_dir=args.base_index_dir,
        rebuild_shards_dir=args.rebuild_shards_dir,
        tier1_public_parquet=args.tier1_public_parquet,
        elementary_dir=args.elementary_dir,
        include_c2=args.include_c2,
        elementary_scores_filename=args.elementary_scores_filename,
        min_utts_per_spk=args.min_utts_per_spk,
        base_limit=args.base_limit,
        public_limit=args.public_limit,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
