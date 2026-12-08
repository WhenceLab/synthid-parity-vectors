#!/usr/bin/env python3
# Copyright 2026 Sylvain Deauré (WhenceLab)
# SPDX-License-Identifier: Apache-2.0
"""Validate an implementation of SynthID-Text (DeepMind key/depth interface)
against the parity vectors built from google-deepmind/synthid-text 07c83fea.

  python validate_parity.py --adapter adapter_deepmind.py [--portable] [--verbose] [--json out.json]

Needs numpy; the adapter brings its own dependencies. Exit status 0 when
nothing fails, including when every vector is skipped: read the pass count.
A tolerance of 0 means exact; processed scores use |gap| <= absolute +
relative * |expected| on finite entries (a NaN fails), -inf positions exact.
--portable judges processed scores with the cross-device criterion instead
(README, "Scores on another device").
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_VECTORS = HERE / "vectors" / "synthid_dm_parity_v0.jsonl"
sys.path.insert(0, str(HERE))


def synthetic_logits(seed: int, size: int) -> np.ndarray:
    """The logits recipe written in each processor vector."""
    return np.random.default_rng(seed).standard_normal(size).astype(np.float32)


def step_logits(seed, vocab, top_k):
    x = synthetic_logits(seed, vocab)
    if top_k is not None:
        kth = np.sort(x)[-top_k]
        x = np.where(x >= kth, x, np.float32(-np.inf)).astype(np.float32)
    return x


def load_adapter(path):
    p = pathlib.Path(path)
    spec = importlib.util.spec_from_file_location(p.stem, p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[p.stem] = m
    spec.loader.exec_module(m)
    return m


def to_np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def bits_rows(g):
    a = to_np(g).astype(np.int64)
    if a.ndim != 2:
        return None
    return ["".join(str(int(v)) for v in row) for row in a]


def cmp_exact(exp, got):
    if exp == got:
        return True, ""
    if isinstance(exp, list) and isinstance(got, list):
        if len(exp) != len(got):
            return False, f"length {len(got)} instead of {len(exp)}"
        bad = [i for i, (a, b) in enumerate(zip(exp, got)) if a != b]
        return False, f"{len(bad)} element(s) differ, first at index {bad[0]}"
    return False, f"expected {exp!r}, got {got!r}"


def _cmp_row(e, g, tol):
    e = np.array([-np.inf if v == "-inf" else v for v in e], dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if g.shape != e.shape:
        return False, f"shape {g.shape} instead of {e.shape}", 0.0
    if not np.array_equal(np.isneginf(e), np.isneginf(g)):
        return False, "-inf positions differ", 0.0
    fin = ~np.isneginf(e)
    if not fin.any():
        return True, "", 0.0
    gap = np.abs(e[fin] - g[fin])
    # written as "not <=" so that a NaN score fails
    if not (gap <= tol["absolute"] + tol["relative"] * np.abs(e[fin])).all():
        return False, f"gap above tolerance (max gap {gap.max():.3g})", float(gap.max())
    return True, "", float(gap.max())


# --portable: criterion for another device or torch build (see README,
# "Scores on another device"). Entries with an expected log-probability above
# PORTABLE_FLOOR must be within PORTABLE_GAP; entries at or below it must stay
# at or below PORTABLE_CEILING; the top token must be the same, -inf positions
# exact, no NaN. Both thresholds are empirical (README).
PORTABLE_FLOOR = -20.0
PORTABLE_GAP = 5e-3
PORTABLE_CEILING = -10.0


def _cmp_row_portable(e, g):
    e = np.array([-np.inf if v == "-inf" else v for v in e], dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if g.shape != e.shape:
        return False, f"shape {g.shape} instead of {e.shape}", 0.0
    if not np.array_equal(np.isneginf(e), np.isneginf(g)):
        return False, "-inf positions differ", 0.0
    if np.isnan(g).any():
        return False, "NaN in scores", 0.0
    if np.argmax(e) != np.argmax(g):
        return False, "top token differs", 0.0
    low = np.isfinite(e) & (e <= PORTABLE_FLOOR)
    if (g[low] > PORTABLE_CEILING).any():
        return False, f"an entry expected at or below {PORTABLE_FLOOR} is above {PORTABLE_CEILING}", 0.0
    m = e > PORTABLE_FLOOR
    if not m.any():
        return True, "", 0.0
    gap = np.abs(e[m] - g[m])
    if not (gap <= PORTABLE_GAP).all():
        return False, f"gap above {PORTABLE_GAP} on an entry above {PORTABLE_FLOOR} (max gap {gap.max():.3g})", float(gap.max())
    return True, "", float(gap.max())


def cmp_scores(exp_steps, got_steps, tol, portable=False):
    """exp_steps: per step, None (advance) or a list of rows."""
    if len(got_steps) != len(exp_steps):
        return False, f"{len(got_steps)} steps instead of {len(exp_steps)}"
    worst = 0.0
    for s, (e, g) in enumerate(zip(exp_steps, got_steps)):
        if e is None:
            continue
        g = to_np(g)
        if g.ndim != 2 or g.shape[0] != len(e):
            return False, f"step {s}: shape {g.shape}, expected {len(e)} rows"
        for r in range(len(e)):
            ok, d, w = _cmp_row_portable(e[r], g[r]) if portable else _cmp_row(e[r], g[r], tol)
            worst = max(worst, w)
            if not ok:
                return False, f"step {s} row {r}: {d}"
    return True, f"max gap {worst:.3g}"


def check_vector(ad, v, portable=False):
    """Yield (field, status, detail)."""
    kind, exp = v["kind"], v["expected"]["values"]
    tol = v["expected"]["tolerance"]
    fn = getattr(ad, {"threefry2x32": "threefry2x32", "context_key": "context_key",
                      "g_values": "g_values", "g_values_and_mask": "g_values_and_mask",
                      "processor": "processor_run"}[kind], None)
    if fn is None:
        yield "*", "skip", f"adapter has no entry point for {kind}"
        return
    try:
        if kind == "threefry2x32":
            got = [int(x) for x in fn(v["inputs"]["key"], v["inputs"]["counter"])]
            yield ("out", *_st(cmp_exact(exp["out"], got)))
        elif kind == "context_key":
            got = fn(v["inputs"]["key"], v["inputs"]["context_ids"])
            for f in ("base_key", "context_key", "packed_int64"):
                g = got.get(f)
                g = [int(x) for x in g] if isinstance(g, (list, tuple)) else g
                yield (f, *_st(cmp_exact(exp[f], g)))
        elif kind in ("g_values", "g_values_and_mask"):
            if kind == "g_values":
                g, m = fn(v["ids"], v["config"]), None
            else:
                g, m = fn(v["ids"], v["config"])
            a = to_np(g)
            yield ("shape", *_st(cmp_exact(exp["shape"], list(a.shape))))
            rows = bits_rows(a) if a.size else []
            yield ("bits", *_st(cmp_exact(exp["bits"], rows)))
            sha = hashlib.sha256("\n".join(rows or []).encode()).hexdigest()
            yield ("sha256_bits", *_st(cmp_exact(exp["sha256_bits"], sha)))
            if m is not None:
                mm = to_np(m).astype(bool)
                yield ("mask", *_st(cmp_exact(exp["mask"], [int(x) for x in mm])))
                depth = a.shape[-1] if a.ndim == 2 else 0
                ones = int((a * mm[:, None]).sum()) if a.size else 0
                trials = int(mm.sum()) * depth
                yield ("num_ones", *_st(cmp_exact(exp["num_ones"], ones)))
                yield ("num_trials", *_st(cmp_exact(exp["num_trials"], trials)))
        elif kind == "processor":
            cfg, vocab = v["config"], v["vocab_size"]
            steps, bad_input = [], 0
            for st in v["steps"]:
                d = {"advance": st["advance"], "next_tokens": st["next_tokens"]}
                if not st["advance"]:
                    x = np.stack([step_logits(sd, vocab, k)
                                  for sd, k in zip(st["logits_seeds"], cfg["top_k"])])
                    if hashlib.sha256(x.astype("<f4").tobytes()).hexdigest() != st["logits_sha256"]:
                        bad_input += 1
                    d["logits"] = x
                steps.append(d)
            # input check: the validator rebuilt the frozen logits bit for bit
            yield ("logits_sha256", "pass" if not bad_input else "fail",
                   f"{bad_input} step(s) with logits differing from the recipe" if bad_input else "")
            outs = fn(v["prompt_ids"], cfg, steps)
            ok, d = cmp_scores(exp["scores"], list(outs), tol["scores"], portable)
            yield ("scores", "pass" if ok else "fail", d)
    except NotImplementedError:
        yield "*", "skip", "not implemented by the adapter"
    except Exception as e:  # an adapter crash is a failure of that vector
        yield "*", "fail", f"{type(e).__name__}: {e}"


def _st(r):
    ok, d = r
    return ("pass" if ok else "fail", d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--vectors", default=str(DEFAULT_VECTORS))
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--portable", action="store_true",
                    help="judge processed scores with the cross-device criterion instead of the file tolerance")
    a = ap.parse_args()
    ad = load_adapter(a.adapter)
    vectors = [json.loads(l) for l in open(a.vectors) if l.strip()]
    rows, per_kind = [], {}
    for v in vectors:
        for field, st, d in check_vector(ad, v, a.portable):
            rows.append({"vector_id": v["vector_id"], "kind": v["kind"],
                         "field": field, "status": st, "detail": d})
            k = per_kind.setdefault(v["kind"], {"pass": 0, "fail": 0, "skip": 0})
            k[st] += 1
            if a.verbose or st == "fail":
                if st != "pass" or a.verbose:
                    print(f"{st.upper():4s} {v['vector_id']} {field} {d}")
    tot = {s: sum(k[s] for k in per_kind.values()) for s in ("pass", "fail", "skip")}
    print(f"\n{len(vectors)} vectors, checks: {tot['pass']} pass, {tot['fail']} fail, {tot['skip']} skip")
    for kind, k in per_kind.items():
        print(f"  {kind:18s} {k['pass']:4d} pass {k['fail']:4d} fail {k['skip']:4d} skip")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"adapter": a.adapter, "vectors": a.vectors, "portable": a.portable, "totals": tot,
                       "per_kind": per_kind, "checks": rows}, f, indent=1)
    sys.exit(1 if tot["fail"] else 0)


if __name__ == "__main__":
    main()
