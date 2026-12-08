#!/usr/bin/env python3
# Copyright 2026 Sylvain Deauré (WhenceLab)
# SPDX-License-Identifier: Apache-2.0
"""Per-entry comparison of the processed scores across devices and precisions.

Runs the 17 processor vectors through the DeepMind reference (adapter_deepmind)
on one device, in float32 (as in the file) and in float64 (control), and
compares every finite entry, binned by the expected log-probability:

  high       above -20
  low        -20 down to -87.34 (smallest normal float32, ln 2^-126)
  subnormal  below -87.34 (float32 subnormal range, down to ln 2^-149 = -103.28)

Comparisons written to the JSON output:
  file_vs_run32   the vector file (CPU float32 build) against this run in float32
  run64_vs_run32  this run in float64 against this run in float32
  plus the raw float64 scores, so that a float64 run on one device can be
  compared with a float64 run on another (compare_runs below).

Usage:
  PYTHONPATH=<synthid-text>/src WM_DEVICE=cuda python device_gap.py --out gap_cuda.json
  python device_gap.py --compare gap_cpu.json gap_cuda.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LOW_NORMAL = math.log(2.0 ** -126)  # -87.34
BINS = (("high", -20.0, math.inf), ("low", LOW_NORMAL, -20.0), ("subnormal", -math.inf, LOW_NORMAL))
FLOOR = -1e11  # the processor writes -1e12 for zero probability


def _f(x):
    return -math.inf if x == "-inf" else float(x)


def compare(ref_rows, got_rows):
    """ref_rows, got_rows: lists of 1-D arrays (one per (step, row)), float64.
    Bins on ref. Returns per-bin max gap and counts, floor mismatches, argmax."""
    out = {b[0]: {"entries": 0, "max_gap": 0.0, "gt_1e-4": 0} for b in BINS}
    floor_mismatch = 0
    argmax_same = 0
    for e, g in zip(ref_rows, got_rows):
        fin = np.isfinite(e)
        ef, gf = e <= FLOOR, g <= FLOOR
        floor_mismatch += int((fin & (ef != gf)).sum())
        ok = fin & ~ef & ~gf
        with np.errstate(invalid="ignore"):
            gap = np.abs(e - g)
        for name, lo, hi in BINS:
            m = ok & (e > lo) & (e <= hi)
            if m.any():
                b = out[name]
                b["entries"] += int(m.sum())
                b["max_gap"] = max(b["max_gap"], float(gap[m].max()))
                b["gt_1e-4"] += int((gap[m] > 1e-4).sum())
        argmax_same += int(np.argmax(e) == np.argmax(g))
    return {"bins": out, "floor_mismatch": floor_mismatch,
            "argmax_same": argmax_same, "pairs": len(ref_rows)}


def run(vectors_path):
    import torch
    import adapter_deepmind as ad
    import validate_parity as vp

    res = {"device": str(ad.DEVICE), "torch": torch.__version__, "numpy": np.__version__,
           "gpu": torch.cuda.get_device_name(0) if ad.DEVICE.type == "cuda" else None,
           "per_vector": {}, "rows64": {}}
    ref_all, r32_all, r64_all = [], [], []
    for line in open(vectors_path):
        v = json.loads(line)
        if v["kind"] != "processor":
            continue
        cfg, vocab = v["config"], v["vocab_size"]
        steps32, steps64 = [], []
        for st in v["steps"]:
            d = {"advance": st["advance"], "next_tokens": st["next_tokens"]}
            if not st["advance"]:
                x = np.stack([vp.step_logits(s, vocab, k) for s, k in zip(st["logits_seeds"], cfg["top_k"])])
                d32, d64 = dict(d, logits=x), dict(d, logits=x.astype(np.float64))
            else:
                d32, d64 = d, d
            steps32.append(d32)
            steps64.append(d64)
        o32 = ad.processor_run(v["prompt_ids"], cfg, steps32)
        o64 = ad.processor_run(v["prompt_ids"], cfg, steps64)
        ref, r32, r64 = [], [], []
        for e, a, b in zip(v["expected"]["values"]["scores"], o32, o64):
            if e is None:
                continue
            if a.dtype != np.float32 or b.dtype != np.float64:
                raise SystemExit(f"unexpected dtypes {a.dtype} {b.dtype}")
            for r in range(len(e)):
                ref.append(np.array([_f(x) for x in e[r]]))
                r32.append(a[r].astype(np.float64))
                r64.append(b[r])
        res["per_vector"][v["vector_id"]] = {"depth": cfg["depth"], "vocab": vocab,
                                            "file_vs_run32": compare(ref, r32),
                                            "run64_vs_run32": compare(r64, r32)}
        res["rows64"][v["vector_id"]] = [x.tolist() for x in r64]
        ref_all += ref; r32_all += r32; r64_all += r64
    res["total"] = {"file_vs_run32": compare(ref_all, r32_all),
                    "run64_vs_run32": compare(r64_all, r32_all)}
    return res


def compare_runs(a_path, b_path):
    a, b = json.load(open(a_path)), json.load(open(b_path))
    ra, rb = [], []
    for vid in a["rows64"]:
        ra += [np.array(x, dtype=np.float64) for x in a["rows64"][vid]]
        rb += [np.array(x, dtype=np.float64) for x in b["rows64"][vid]]
    return {"a": a["device"], "b": b["device"], "float64_a_vs_b": compare(ra, rb)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default=str(HERE / "vectors" / "synthid_dm_parity_v0.jsonl"))
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        print(json.dumps(compare_runs(*a.compare), indent=1))
        return
    res = run(a.vectors)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)
    print(json.dumps({k: res[k] for k in ("device", "gpu", "torch", "numpy", "total")}, indent=1))


if __name__ == "__main__":
    main()
