#!/usr/bin/env python3
# Copyright 2026 Sylvain Deauré (WhenceLab)
# SPDX-License-Identifier: Apache-2.0
"""Reference adapter: google-deepmind/synthid-text itself (commit 07c83fea).

Put the archive's src/ on PYTHONPATH (nothing to install beyond torch and
transformers). WM_DEVICE=cuda runs the same code on a GPU, which is how the
CPU-vs-GPU comparison is made: validate this adapter on cuda against the
vectors built on cpu.

This file is also the worked example for a port: each entry point below is
what a port (for instance SynthIDTextWatermarkLogitsProcessor rewritten on the
key/depth interface) has to expose. Every entry point is optional; a missing
one is reported as skipped.
"""
from __future__ import annotations

import os

import torch

from synthid_text import hashing_function as hf
from synthid_text import logits_processing as lp

DEVICE = torch.device(os.environ.get("WM_DEVICE", "cpu"))


def _t(x):
    return torch.tensor(x, dtype=torch.int64, device=DEVICE)


def threefry2x32(key, counter):
    """key, counter: two uint32 words each -> two uint32 words."""
    o1, o2 = hf.threefry2x32(_t(key[0]), _t(key[1]), _t(counter[0]), _t(counter[1]))
    return [int(o1), int(o2)]


def context_key(key, context_ids):
    """Master key and context ids -> dict(base_key, context_key, packed_int64)."""
    base = hf.threefry_seed(_t(key))
    ck = hf.recursively_fold_in(base, _t(context_ids))
    return {"base_key": [int(base[0]), int(base[1])],
            "context_key": [int(ck[0]), int(ck[1])],
            "packed_int64": int(hf.pack_key_to_int64(ck))}


def _proc(config, **kw):
    return lp.SynthIDLogitsProcessor(ngram_len=config["ngram_len"], key=config["key"],
                                     depth=config["depth"], device=DEVICE, **kw)


def g_values(ids, config):
    """-> tensor/array (n_ngrams, depth) of 0/1."""
    return _proc(config).compute_g_values(_t([ids]))[0].cpu()


def g_values_and_mask(ids, config):
    """-> (g-values (n, depth), mask (n,) of bool)."""
    p = _proc(config, context_history_size=config["context_history_size"])
    g, m = p.compute_g_values_and_mask(_t([ids]), eos_token_id=config["eos_token_id"])
    return g[0].cpu(), m[0].cpu()


def processor_run(prompt_ids, config, steps):
    """Fresh processor, one call per step; input_ids grows by one token per row
    and per step.

    prompt_ids: list of rows (same length). steps: list of dicts with
      "advance": bool, "next_tokens": one per row, and for calls "logits":
      float32 numpy array (rows, vocab_size), -inf allowed.
    Returns one entry per step: the processed scores (rows, vocab_size) for a
    call, None for an advance step.
    """
    p = _proc(config, num_leaves=config["num_leaves"],
              skip_first_ngram_calls=config["skip_first_ngram_calls"],
              context_history_size=config["context_history_size"])
    cur, outs = [list(r) for r in prompt_ids], []
    for st in steps:
        ids = _t(cur)
        if st["advance"]:
            p.advance(ids)
            outs.append(None)
        else:
            outs.append(p(ids, torch.tensor(st["logits"], device=DEVICE)).cpu().numpy())
        for r, tok in enumerate(st["next_tokens"]):
            cur[r].append(tok)
    return outs
