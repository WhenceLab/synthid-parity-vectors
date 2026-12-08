#!/usr/bin/env python3
# Copyright 2026 Sylvain Deauré (WhenceLab)
# SPDX-License-Identifier: Apache-2.0
"""Why do processed scores differ between devices? Per-token check on CPU.

The DeepMind update multiplies each candidate's probability, layer after
layer, by a factor that depends on G, the probability mass of the tokens
whose g-value is 1 at that layer. For a token with g = 0 the factor is
(1 - G) ** (num_leaves - 1). When G is very close to 1, 1 - G is a
difference of two nearly equal numbers and keeps almost no correct digits:
its value is decided by rounding, so by the order in which G was summed.
Separately, probabilities below 2**-126 are float32 subnormals and keep only
a few significant bits.

This script records the inputs of every update (candidate scores and
g-values) while the reference runs the 17 processor vectors on CPU, then
recomputes each update in numpy:
  exact  float64, G summed with math.fsum (correctly rounded)
  f32_a  float32, G summed left to right
  f32_b  float32, G summed right to left
skipping the rows whose update the processor discards because the context
was already seen. It tags each candidate token:
  cancel     some layer had g = 0 and 1 - G_exact < 1e-4 (num_leaves 2) or
             the equivalent factor below 1e-4 (num_leaves 3)
  subnormal  its float32 probability fell below 2**-126 at some layer
  clean      neither
A difference between f32_a and f32_b is what a device with another summation
order produces. The output says in which tag the differences fall.

Usage: PYTHONPATH=<synthid-text>/src python cancellation_check.py [--out x.json]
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

TINY = 2.0 ** -126
records = []


def _install_recorder():
    from synthid_text import logits_processing as lp
    orig_u, orig_d = lp.update_scores, lp.update_scores_distortionary

    orig_rc = lp.SynthIDLogitsProcessor._record_context

    def rec_u(scores, g_values):
        records.append([scores.detach().cpu().numpy().copy(), g_values.detach().cpu().numpy().copy(), 2, None])
        return orig_u(scores, g_values)

    def rec_d(scores, g_values, num_leaves):
        records.append([scores.detach().cpu().numpy().copy(), g_values.detach().cpu().numpy().copy(), num_leaves, None])
        return orig_d(scores, g_values, num_leaves)

    def rec_rc(self, context_key):
        # The processor discards the update of a row whose context was already
        # seen (watermark_candidates, step 3). Keep that flag with the update
        # it belongs to; calls from advance() find the flag already set.
        rep = orig_rc(self, context_key)
        if records and records[-1][3] is None:
            records[-1][3] = rep.detach().cpu().numpy().reshape(-1).astype(bool)
        return rep

    lp.update_scores, lp.update_scores_distortionary = rec_u, rec_d
    lp.SynthIDLogitsProcessor._record_context = rec_rc


def _softmax(x, dt):
    x = x.astype(dt)
    m = np.max(np.where(np.isfinite(x), x, -np.inf))
    e = np.exp(x - m)
    return e / e.sum(dtype=dt)


def _update(scores, g, n, mode):
    """One batch row. mode: exact | fwd | rev. Returns log-probs, tags."""
    dt = np.float64 if mode == "exact" else np.float32
    p = _softmax(scores, dt)
    depth = g.shape[1]
    cancel = np.zeros(p.shape, bool)
    sub = np.zeros(p.shape, bool)
    for i in range(depth):
        gi = g[:, i].astype(dt)
        terms = gi * p
        if mode == "exact":
            G = dt(math.fsum(terms.astype(np.float64)))
        else:
            # np.cumsum adds strictly left to right in the given dtype
            G = np.cumsum(terms if mode == "fwd" else terms[::-1], dtype=dt)[-1]
        if n == 2:
            coeff = dt(1) + gi - G
            not_in = dt(1) - G
        else:
            not_in = (dt(1) - G) ** (n - 1)
            Gc = min(G, dt(1))
            coeff_in = -np.expm1(n * np.log1p(-Gc)) / Gc if Gc > 0 else dt(n)
            coeff = np.where((gi == 1) & (p > 0), coeff_in, not_in)
        if mode == "exact":
            cancel |= (gi == 0) & (abs(float(not_in)) < 1e-4)
        p = (p * coeff).astype(dt)
        if mode != "exact":
            sub |= (p > 0) & (p < TINY)
    with np.errstate(divide="ignore"):
        lp = np.log(p.astype(np.float64))
    lp = np.where(np.isfinite(lp), lp, -1e12)
    return lp, cancel, sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default=str(HERE / "vectors" / "synthid_dm_parity_v0.jsonl"))
    ap.add_argument("--out")
    a = ap.parse_args()
    _install_recorder()
    import adapter_deepmind as ad
    import validate_parity as vp

    for line in open(a.vectors):
        v = json.loads(line)
        if v["kind"] != "processor":
            continue
        cfg, vocab = v["config"], v["vocab_size"]
        steps = []
        for st in v["steps"]:
            d = {"advance": st["advance"], "next_tokens": st["next_tokens"]}
            if not st["advance"]:
                d["logits"] = np.stack([vp.step_logits(s, vocab, k) for s, k in zip(st["logits_seeds"], cfg["top_k"])])
            steps.append(d)
        ad.processor_run(v["prompt_ids"], cfg, steps)

    tags = {t: {"tokens": 0, "diff_gt_1e-4": 0, "max_diff": 0.0, "floor_mismatch": 0, "max_exact_logprob": -math.inf} for t in ("cancel", "subnormal", "clean")}
    used_rows = discarded_rows = 0
    for scores, g, n, repeated in records:
        for r in range(scores.shape[0]):
            if repeated is not None and repeated[r]:
                discarded_rows += 1
                continue
            used_rows += 1
            s = scores[r]
            fin = np.isfinite(s)
            if not fin.any():
                continue
            gr = g[r]
            ex, cancel, _ = _update(s[fin], gr[fin], n, "exact")
            fa, _, sub_a = _update(s[fin], gr[fin], n, "fwd")
            fb, _, sub_b = _update(s[fin], gr[fin], n, "rev")
            floor_mm = (fa <= -1e11) != (fb <= -1e11)
            both = (fa > -1e11) & (fb > -1e11)
            diff = np.where(both, np.abs(fa - fb), 0.0)
            sub = (sub_a | sub_b) & ~cancel
            clean = ~cancel & ~sub
            for name, m in (("cancel", cancel), ("subnormal", sub), ("clean", clean)):
                t = tags[name]
                t["tokens"] += int(m.sum())
                t["diff_gt_1e-4"] += int((m & (diff > 1e-4)).sum())
                t["floor_mismatch"] += int((m & floor_mm).sum())
                if m.any():
                    t["max_diff"] = max(t["max_diff"], float(diff[m].max()))
                    t["max_exact_logprob"] = max(t["max_exact_logprob"], float(ex[m].max()))
    import numpy, torch
    res = {"torch": torch.__version__, "numpy": numpy.__version__, "updates": len(records),
           "rows_used": used_rows, "rows_discarded_repeated_context": discarded_rows, "tags": tags}
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
