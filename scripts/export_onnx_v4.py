#!/usr/bin/env python3
"""Export ReDimNet2 (Legacy B6 / B6-vNext / B6-Large) to ONNX opset 17 with native LayerNorm.

Verifies dynamic waveform length parity across {0.25, 0.35, 0.5, 1.0, 3.0, 8.0, 16.0}s
against PyTorch (asserting min_cos >= 0.99999 by default).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from redimnet2.layers.layernorm import set_native_layernorm_
from redimnet2.redimnet2 import ReDimNet2Wrap
from redimnet2.v4_configs import _extract_backbone_state_dict, b6_legacy_config


def export_waveform_onnx(
    model: ReDimNet2Wrap,
    out_path: Path,
    opset: int = 17,
    native_layernorm: bool = True,
    verify_durations: Sequence[float] = (0.25, 0.35, 0.5, 1.0, 3.0, 8.0, 16.0),
    min_cos_threshold: float = 0.99999,
) -> Dict[str, Any]:
    import onnx
    import onnxruntime as ort

    cpu_m = copy.deepcopy(model).cpu().eval()
    n_ln_patched = set_native_layernorm_(cpu_m, enabled=bool(native_layernorm))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 16000, dtype=torch.float32)
    torch.onnx.export(
        cpu_m,
        (dummy,),
        str(out_path),
        input_names=["waveform"],
        output_names=["embedding"],
        dynamic_axes={"waveform": {0: "B", 1: "T"}, "embedding": {0: "B"}},
        opset_version=int(opset),
    )

    proto = onnx.load(str(out_path))
    onnx.checker.check_model(proto)
    op_counts: Dict[str, int] = {}
    for node in proto.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    torch.manual_seed(0)
    per_dur: Dict[str, float] = {}
    for sec in verify_durations:
        x = torch.randn(1, int(round(float(sec) * 16000)), dtype=torch.float32)
        with torch.no_grad():
            e_pt = F.normalize(cpu_m(x).float(), dim=-1).numpy()[0]
        e_ox = sess.run(None, {"waveform": x.numpy()})[0][0]
        e_ox = e_ox / max(float(np.linalg.norm(e_ox)), 1e-8)
        per_dur[f"{sec}s"] = round(float(np.dot(e_pt, e_ox)), 8)

    min_cos = min(per_dur.values()) if per_dur else 1.0
    if min_cos < float(min_cos_threshold):
        raise RuntimeError(
            f"ONNX parity failed: min_cos={min_cos:.8f} < {min_cos_threshold:.8f} ({per_dur})"
        )
    return {
        "onnx_path": str(out_path),
        "opset": int(opset),
        "native_layernorm": bool(native_layernorm),
        "native_layernorm_modules": int(n_ln_patched),
        "onnx_layernorm_nodes": int(op_counts.get("LayerNormalization", 0)),
        "min_cos": float(min_cos),
        "per_duration_cos": per_dur,
    }


def load_model_for_export(ckpt_path: Path, config_yaml: Path | None = None) -> ReDimNet2Wrap:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_config" in ckpt:
        cfg = dict(ckpt["model_config"])
    elif config_yaml is not None:
        with open(config_yaml, "r", encoding="utf-8") as f:
            cfg = dict(yaml.safe_load(f)["model_args"])
    else:
        cfg = b6_legacy_config()
    sd = _extract_backbone_state_dict(ckpt)
    model = ReDimNet2Wrap(**cfg)
    res = model.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config-yaml", type=Path, default=None)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-native-layernorm", dest="native_layernorm", action="store_false", default=True)
    ap.add_argument("--min-cos", type=float, default=0.99999)
    args = ap.parse_args()

    model = load_model_for_export(args.ckpt, config_yaml=args.config_yaml)
    report = export_waveform_onnx(
        model,
        out_path=args.out,
        opset=args.opset,
        native_layernorm=args.native_layernorm,
        min_cos_threshold=args.min_cos,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
