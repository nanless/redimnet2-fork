import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools.varlen_data.build_varlen_index import (
    SUB_A3, SUB_B1, SUB_D1, SUB_D4, SUB_S,
    TIER_A, TIER_B, TIER_DROP, TIER_S,
    classify_row,
    compute_bucket_mask,
    extract_gap_aware_word_islands,
)


def test_classify_020_two_tone_rescued_into_tier_a():
    # #020: n3==1, !mis, short 0.30s stub non_target, strong whole-clip SV -> TIER-A (A3)
    tier, sub = classify_row(
        audio_ok=True, channel="spoken", dur_s=6.0, active_voice_ratio=0.9,
        is_choir=False, clip_sim=0.583, clip_mis=False, mect_cos=0.614,
        w2vb_sim=None, sv_tiger_rescued=False, overlap_ratio=0.0,
        n3_num_speakers=1, raw_nt_spans=[(4.2, 4.5)], nt_spans_1s=[],
    )
    assert (tier, sub) == (TIER_A, SUB_A3)


def test_classify_085_missed_mismatch_dropped():
    tier, sub = classify_row(
        audio_ok=True, channel="spoken", dur_s=5.0, active_voice_ratio=0.8,
        is_choir=False, clip_sim=0.22, clip_mis=False, mect_cos=0.091,
        w2vb_sim=None, sv_tiger_rescued=False, overlap_ratio=0.0,
        n3_num_speakers=1, raw_nt_spans=[], nt_spans_1s=[],
    )
    assert (tier, sub) == (TIER_DROP, SUB_D4)


def test_classify_105_null_sv_single_recording_kept_in_b1():
    tier, sub = classify_row(
        audio_ok=True, channel="spoken", dur_s=4.0, active_voice_ratio=0.85,
        is_choir=False, clip_sim=None, clip_mis=False, mect_cos=None,
        w2vb_sim=None, sv_tiger_rescued=False, overlap_ratio=0.0,
        n3_num_speakers=1, raw_nt_spans=[], nt_spans_1s=[],
    )
    assert (tier, sub) == (TIER_B, SUB_B1)


def test_zh_requires_k_min_2_and_gap_aware_padding_zero_leak():
    # Tight adjacent Chinese chars (0ms gap) -> k=1 rejected, k>=2 kept with 0ms extension + fade flags
    words = [
        {"w": "你", "s": 0.500, "e": 0.780, "ds_ms": 12.0, "de_ms": 14.0, "pr": 0.90},
        {"w": "好", "s": 0.780, "e": 1.060, "ds_ms": 10.0, "de_ms": 15.0, "pr": 0.92},
        {"w": "吗", "s": 1.060, "e": 1.320, "ds_ms": 11.0, "de_ms": 12.0, "pr": 0.88},
    ]
    islands = extract_gap_aware_word_islands(
        json.dumps(words), iso_lang="zh", median_disag_ms=20.0, dur_s=2.0,
        safe_spans=[(0.0, 2.0)], nvv_spans=[], max_islands=8,
    )
    assert len(islands) > 0
    # Check first 2-char island [0.500, 1.060]: left has 500ms gap -> +15ms pad (485ms); right touches next char (0ms gap) -> 0ms pad (1060ms) + right tight flag (bit 1)
    assert any(s == 485 and e == 1060 and (fl & 2) == 2 and (fl & 1) == 0 for s, e, fl in islands), islands


def test_en_drops_fillers_and_guards_nvv():
    words = [
        {"w": "um", "s": 0.200, "e": 0.550, "ds_ms": 10.0, "de_ms": 10.0, "pr": 0.95},
        {"w": "today", "s": 0.700, "e": 1.050, "ds_ms": 12.0, "de_ms": 14.0, "pr": 0.96},
    ]
    # NVV starts at 1.058s (8ms after "today") -> right pad capped at 8ms (not 15ms!)
    islands = extract_gap_aware_word_islands(
        json.dumps(words), iso_lang="en", median_disag_ms=18.0, dur_s=2.0,
        safe_spans=[(0.0, 2.0)], nvv_spans=[(1.058, 1.300)], max_islands=8,
    )
    # "um" alone (200..550) must NOT appear; "today" (685..1058) MUST appear
    assert not any(s <= 210 and e <= 570 for s, e, _ in islands), islands
    assert any(s == 685 and e == 1058 for s, e, _ in islands), islands
    bmask = compute_bucket_mask([(0, 2000)], islands)
    assert (bmask & (1 << 0)) and (bmask & (1 << 3))
