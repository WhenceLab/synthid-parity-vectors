#!/usr/bin/env python3
# Copyright 2026 Sylvain Deauré (WhenceLab)
# SPDX-License-Identifier: Apache-2.0
"""Template for a port of SynthID-Text on the DeepMind key/depth interface.

Copy this file, fill in the entry points you implement, delete the others
(a missing entry point is reported as skipped, not failed), then run:

  python validate_parity.py --adapter path/to/my_adapter.py

Expected inputs and outputs are the same as in adapter_deepmind.py, which
wraps the reference code and passes every vector. Typical mapping for a port
inside transformers (names are illustrative, not an existing API):

  proc = SynthIDTextWatermarkLogitsProcessor(key=config["key"],
                                             depth=config["depth"],
                                             ngram_len=config["ngram_len"],
                                             device="cpu")
  g = proc.compute_g_values(torch.tensor([ids]))[0]
"""
from __future__ import annotations


def threefry2x32(key, counter):
    """key, counter: [uint32, uint32] -> [uint32, uint32]."""
    raise NotImplementedError


def context_key(key, context_ids):
    """-> {"base_key": [w1, w2], "context_key": [w1, w2], "packed_int64": int}."""
    raise NotImplementedError


def g_values(ids, config):
    """config: key, depth, ngram_len -> array (len(ids) - ngram_len + 1, depth) of 0/1."""
    raise NotImplementedError


def g_values_and_mask(ids, config):
    """config: + context_history_size, eos_token_id -> (g (n, depth), mask (n,))."""
    raise NotImplementedError


def processor_run(prompt_ids, config, steps):
    """config: + num_leaves, skip_first_ngram_calls, context_history_size.
    One fresh processor for the whole run. prompt_ids is a list of rows. Each
    step has "advance" (bool), "next_tokens" (one per row) and, for a call,
    "logits" (float32 array (rows, vocab_size), -inf allowed). A call returns
    the processed scores (rows, vocab_size); an advance step updates the
    state without watermarking (DeepMind: SynthIDLogitsProcessor.advance) and
    returns None. After each step, next_tokens are appended to the rows."""
    raise NotImplementedError
