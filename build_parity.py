#!/usr/bin/env python3
# Copyright 2026 Sylvain Deauré (WhenceLab)
# SPDX-License-Identifier: Apache-2.0
"""Build the SynthID-Text parity vectors from the DeepMind implementation.

Reference: google-deepmind/synthid-text, commit 07c83fea (Apache-2.0), its
src/ directory put on PYTHONPATH, nothing installed. Only
hashing_function.py and logits_processing.py are imported.

Every g-value, mask, key and score below is an output of that code, computed
on the device given by --device (cpu for the published file). sum, mean,
num_ones, num_trials, masked_mean and sha256_bits are derived from those
outputs by this script. Inputs are frozen: integer
seeds for numpy's default_rng, listed in each vector.

Run (CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=<synthid-text checkout>/src \
    python build_parity.py > vectors/synthid_dm_parity_v0.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys

import numpy as np
import torch

from synthid_text import hashing_function as hf
from synthid_text import logits_processing as lp

SCHEMA = "wm-synthid-dm-parity-v0"
FAMILY = "synthid-dm"
REF = "google-deepmind/synthid-text 07c83fea815b78d9454f9df18fdef8d940803e7c"
U32 = 0xFFFFFFFF

# Threefry-2x32 known answers copied from the archive's own test file
# (hashing_function_test.py): Random123 KATs and JAX-generated outputs. The
# builder refuses to run if the DeepMind code does not reproduce them here.
ANCHORS = [
    ((0x00000000, 0x00000000), (0x00000000, 0x00000000), (0x6B200159, 0x99BA4EFE)),
    ((0xFFFFFFFF, 0xFFFFFFFF), (0xFFFFFFFF, 0xFFFFFFFF), (0x1CB996FC, 0xBB002BE7)),
    ((0x13198A2E, 0x03707344), (0x243F6A88, 0x85A308D3), (0xC4923A9C, 0x483DF7A0)),
    ((0x00000000, 0x00000000), (1, 0), (0x508EFB2C, 0xC0DE3F32)),
    ((0x9E3779B9, 0xF1234567), (256000, 1), (0xB5AEF048, 0x4C6DCA5D)),
    ((0xFFFFFFFF, 0x00000001), (50000, 0), (0xC2F16654, 0x854FC64D)),
]

KEYS = [0, 654, (1 << 32) + 12345, (1 << 63) - 1]
DEPTHS = [1, 30, 64, 65, 100]
VOCABS = [1000, 32000, 256000]


def synthetic_logits(seed: int, size: int) -> np.ndarray:
    """Same recipe as conformance/wm_conformance.py."""
    return np.random.default_rng(seed).standard_normal(size).astype(np.float32)


def step_logits(seed: int, vocab: int, top_k) -> np.ndarray:
    """Frozen logits of one row; top-k keeps the k largest, the rest is -inf."""
    x = synthetic_logits(seed, vocab)
    if top_k is not None:
        kth = np.sort(x)[-top_k]
        x = np.where(x >= kth, x, np.float32(-np.inf)).astype(np.float32)
    return x


def ids_from_seed(seed: int, n: int, vocab: int) -> list[int]:
    return [int(x) for x in np.random.default_rng(seed).integers(0, vocab, n)]


def bits_rows(g: torch.Tensor) -> list[str]:
    """(n, depth) float {0,1} -> list of '0'/'1' strings, layer 0 first."""
    a = g.detach().cpu().numpy().astype(np.int64)
    return ["".join(str(int(v)) for v in row) for row in a]


def sha_bits(rows: list[str]) -> str:
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def fmt_scores(x: torch.Tensor) -> list:
    out = []
    for v in x.detach().cpu().numpy().astype(np.float32).tolist():
        out.append("-inf" if v == -math.inf else float(str(np.float32(v))))
    return out


class Builder:
    def __init__(self, device: str):
        self.dev = torch.device(device)
        self.n = 0
        self.vectors = []

    def emit(self, kind, level, inputs, values, tolerance, vocab_size=None):
        self.n += 1
        v = {"schema_version": SCHEMA, "kit_version": "parity-v0",
             "vector_id": f"dm-{kind}-{self.n:04d}", "level": level,
             "family": FAMILY, "kind": kind, "rng_class": "universal"}
        if vocab_size is not None:
            v["vocab_size"] = vocab_size
        v.update(inputs)
        v["expected"] = {"values": values, "tolerance": tolerance}
        v["provenance"] = f"{REF}, computed on {self.dev.type}"
        self.vectors.append(v)

    # -- primitives --------------------------------------------------------
    def threefry(self):
        t = lambda x: torch.tensor(x, dtype=torch.int64, device=self.dev)
        for key, ctr, exp in ANCHORS:
            o1, o2 = hf.threefry2x32(t(key[0]), t(key[1]), t(ctr[0]), t(ctr[1]))
            got = (int(o1), int(o2))
            if got != exp:
                sys.exit(f"anchor mismatch {key} {ctr}: {got} != {exp}")
        cases = [(k, c) for k, c, _ in ANCHORS]
        rng = np.random.default_rng(910001)
        for _ in range(6):
            w = [int(x) for x in rng.integers(0, 1 << 32, 4, dtype=np.uint64)]
            cases.append(((w[0], w[1]), (w[2], w[3])))
        for key, ctr in cases:
            o1, o2 = hf.threefry2x32(t(key[0]), t(key[1]), t(ctr[0]), t(ctr[1]))
            self.emit("threefry2x32", "P0",
                      {"inputs": {"key": list(key), "counter": list(ctr)}},
                      {"out": [int(o1), int(o2)]}, {"out": 0})

    def context_keys(self):
        seed = 920000
        for key in KEYS:
            for clen, vocab in ((1, 1000), (4, 32000), (7, 256000)):
                seed += 1
                ctx = ids_from_seed(seed, clen, vocab)
                base = hf.threefry_seed(torch.tensor(key, dtype=torch.int64, device=self.dev))
                ck = hf.recursively_fold_in(base, torch.tensor(ctx, dtype=torch.int64, device=self.dev))
                packed = int(hf.pack_key_to_int64(ck))
                self.emit("context_key", "P0",
                          {"inputs": {"key": key, "context_ids": ctx, "ids_seed": seed}},
                          {"base_key": [int(base[0]), int(base[1])],
                           "context_key": [int(ck[0]), int(ck[1])],
                           "packed_int64": packed},
                          {"base_key": 0, "context_key": 0, "packed_int64": 0},
                          vocab_size=vocab)

    # -- g-values ----------------------------------------------------------
    def _proc(self, key, depth, ngram_len, **kw):
        return lp.SynthIDLogitsProcessor(ngram_len=ngram_len, key=key, depth=depth,
                                         device=self.dev, **kw)

    def g_values(self):
        seed = 930000
        i = 0
        for key in KEYS:
            for depth in DEPTHS:
                for ngram_len in (2, 5):
                    seed += 1
                    vocab = VOCABS[i % 3]
                    i += 1
                    n = 24 + (i % 3) * 8
                    ids = ids_from_seed(seed, n, vocab)
                    self._gv(key, depth, ngram_len, vocab, ids, seed)
        # edge lengths: shorter than ngram_len (empty), exactly ngram_len
        self._gv(654, 30, 5, 1000, ids_from_seed(939001, 3, 1000), 939001)
        self._gv(654, 30, 5, 1000, ids_from_seed(939002, 5, 1000), 939002)

    def _gv(self, key, depth, ngram_len, vocab, ids, seed):
        p = self._proc(key, depth, ngram_len)
        g = p.compute_g_values(torch.tensor([ids], dtype=torch.int64, device=self.dev))[0]
        rows = bits_rows(g)
        tot = float(g.sum())
        mean = float(g.mean()) if g.numel() else None
        self.emit("g_values", "C1",
                  {"ids": ids, "ids_seed": seed,
                   "config": {"key": key, "depth": depth, "ngram_len": ngram_len}},
                  {"shape": list(g.shape), "bits": rows, "sha256_bits": sha_bits(rows),
                   "sum": tot, "mean": mean},
                  {"shape": 0, "bits": 0, "sha256_bits": 0, "sum": 0, "mean": 1e-12},
                  vocab_size=vocab)

    def g_values_and_mask(self):
        cases = []
        # repeated contexts: a short motif repeated
        motif = ids_from_seed(940001, 6, 1000)
        cases.append((654, 30, 5, 1000, motif * 5, 999999, 1024))
        cases.append((654, 30, 2, 1000, motif * 5, 999999, 1024))
        # small history: repeats older than the window count again
        cases.append((654, 30, 3, 1000, motif * 4, 999999, 4))
        # EOS in the middle, single id and list of ids
        s = ids_from_seed(940002, 40, 32000)
        s[17] = 2
        cases.append(((1 << 32) + 12345, 30, 5, 32000, s, 2, 1024))
        s2 = ids_from_seed(940003, 40, 256000)
        s2[25] = 1
        cases.append(((1 << 63) - 1, 65, 4, 256000, s2, [1, 106], 1024))
        cases.append((0, 100, 5, 256000, ids_from_seed(940004, 48, 256000), 1, 1024))
        for key, depth, ngram_len, vocab, ids, eos, hist in cases:
            p = self._proc(key, depth, ngram_len, context_history_size=hist)
            t = torch.tensor([ids], dtype=torch.int64, device=self.dev)
            g, m = p.compute_g_values_and_mask(t, eos_token_id=eos)
            g, m = g[0], m[0]
            rows = bits_rows(g)
            num_ones = int((g * m.unsqueeze(-1)).sum())
            num_trials = int(m.sum()) * depth
            self.emit("g_values_and_mask", "C1",
                      {"ids": ids,
                       "config": {"key": key, "depth": depth, "ngram_len": ngram_len,
                                  "context_history_size": hist, "eos_token_id": eos}},
                      {"shape": list(g.shape), "bits": rows, "sha256_bits": sha_bits(rows),
                       "mask": [int(x) for x in m.cpu().tolist()],
                       "num_ones": num_ones, "num_trials": num_trials,
                       "masked_mean": (num_ones / num_trials) if num_trials else None},
                      {"shape": 0, "bits": 0, "sha256_bits": 0, "mask": 0,
                       "num_ones": 0, "num_trials": 0, "masked_mean": 1e-12},
                      vocab_size=vocab)

    # -- logits processor --------------------------------------------------
    def processor(self):
        """Stateful runs. Every vector is batched (rows >= 1); each row has its
        own prompt, logit seeds, top-k and next tokens. A step either calls the
        processor (scores in, scores out) or, when "advance" is true, calls
        SynthIDLogitsProcessor.advance(input_ids) (no scores; used by the
        DeepMind speculative decoding for tokens produced under another key)."""
        R = lambda **k: k
        cases = [
            # single row
            R(key=654, depth=30, ngram_len=5, nl=2, top_k=[None], vocab=64, n=10, skip=True, rep=[False]),
            R(key=654, depth=30, ngram_len=5, nl=2, top_k=[10], vocab=200, n=10, skip=True, rep=[False]),
            R(key=654, depth=30, ngram_len=2, nl=2, top_k=[None], vocab=64, n=8, skip=True, rep=[True]),
            R(key=654, depth=30, ngram_len=3, nl=3, top_k=[None], vocab=64, n=8, skip=True, rep=[False]),
            R(key=654, depth=1, ngram_len=4, nl=2, top_k=[None], vocab=64, n=8, skip=True, rep=[False]),
            R(key=654, depth=65, ngram_len=4, nl=2, top_k=[16], vocab=200, n=8, skip=True, rep=[False]),
            R(key=0, depth=30, ngram_len=4, nl=2, top_k=[None], vocab=64, n=8, skip=False, rep=[False]),
            R(key=(1 << 32) + 12345, depth=30, ngram_len=4, nl=3, top_k=[12], vocab=200, n=8, skip=True, rep=[True]),
            R(key=(1 << 63) - 1, depth=100, ngram_len=3, nl=2, top_k=[None], vocab=64, n=8, skip=True, rep=[False]),
            R(key=654, depth=30, ngram_len=4, nl=2, top_k=[None], vocab=64, n=8, skip=True, rep=[True]),
            # skip_first_ngram_calls=False with a non-zero key
            R(key=654, depth=30, ngram_len=5, nl=2, top_k=[None], vocab=64, n=8, skip=False, rep=[False]),
            R(key=(1 << 32) + 12345, depth=65, ngram_len=3, nl=3, top_k=[20], vocab=200, n=8, skip=False, rep=[True]),
            # batch of 2: different top-k and different histories per row
            R(key=654, depth=30, ngram_len=3, nl=2, top_k=[10, None], vocab=200, n=10, skip=True, rep=[True, False]),
            R(key=(1 << 63) - 1, depth=65, ngram_len=4, nl=3, top_k=[5, 40], vocab=200, n=10, skip=True, rep=[False, True]),
            R(key=987654321, depth=30, ngram_len=2, nl=2, top_k=[None, 8], vocab=64, n=8, skip=False, rep=[True, False]),
            # large vocabulary, full-vocabulary candidates
            R(key=654, depth=30, ngram_len=2, nl=2, top_k=[None], vocab=32000, n=4, skip=True, rep=[False]),
            # advance() interleaved with watermarked calls
            R(key=654, depth=30, ngram_len=3, nl=2, top_k=[None], vocab=64, n=10, skip=True, rep=[False],
              advance=[False, False, True, False, True, True, False, False, True, False]),
        ]
        base_seed = 950000
        for c, k in enumerate(cases):
            seed0 = base_seed + 100 * c
            B, vocab, n, ngram_len = len(k["top_k"]), k["vocab"], k["n"], k["ngram_len"]
            adv = k.get("advance", [False] * n)
            prompts, gens = [], []
            for r in range(B):
                prompts.append(ids_from_seed(seed0 + 1000 * r, 6, vocab))
                if k["rep"][r]:
                    period = ids_from_seed(seed0 + 1000 * r + 1, ngram_len, vocab)
                    gens.append((period * n)[:n])
                else:
                    gens.append(ids_from_seed(seed0 + 1000 * r + 1, n, vocab))
            p = self._proc(k["key"], k["depth"], ngram_len, num_leaves=k["nl"],
                           skip_first_ngram_calls=k["skip"])
            cur = [list(x) for x in prompts]
            steps, outs = [], []
            for s in range(n):
                ids_t = torch.tensor(cur, dtype=torch.int64, device=self.dev)
                nxt = [gens[r][s] for r in range(B)]
                if adv[s]:
                    p.advance(ids_t)
                    steps.append({"advance": True, "next_tokens": nxt})
                    outs.append(None)
                else:
                    seeds = [seed0 + 10 + 1000 * r + s for r in range(B)]
                    x = np.stack([step_logits(seeds[r], vocab, k["top_k"][r]) for r in range(B)])
                    out = p(ids_t, torch.tensor(x, device=self.dev))
                    steps.append({"advance": False, "logits_seeds": seeds, "next_tokens": nxt,
                                  "logits_sha256": hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()})
                    outs.append([fmt_scores(out[r]) for r in range(B)])
                for r in range(B):
                    cur[r].append(nxt[r])
            self.emit("processor", "C1",
                      {"rows": B, "prompt_ids": prompts,
                       "config": {"key": k["key"], "depth": k["depth"], "ngram_len": ngram_len,
                                  "num_leaves": k["nl"], "skip_first_ngram_calls": k["skip"],
                                  "context_history_size": 1024, "top_k": k["top_k"]},
                       "logits": {"recipe": "per row: numpy.random.default_rng(seed).standard_normal(vocab_size)"
                                            ".astype(float32); if top_k: entries below the k-th largest set to -inf",
                                  "dtype": "float32",
                                  "sha256": "of the (rows, vocab_size) little-endian float32 array of the step"},
                       "steps": steps},
                      {"scores": outs},
                      {"scores": {"absolute": 1e-4, "relative": 1e-5}},
                      vocab_size=vocab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    b = Builder(a.device)
    b.threefry()
    b.context_keys()
    b.g_values()
    b.g_values_and_mask()
    b.processor()
    for v in b.vectors:
        sys.stdout.write(json.dumps(v, separators=(",", ":")) + "\n")
    print(f"{len(b.vectors)} vectors, torch {torch.__version__}, device {a.device}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
