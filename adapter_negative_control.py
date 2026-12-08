#!/usr/bin/env python3
# Copyright 2026 Sylvain Deauré (WhenceLab)
# SPDX-License-Identifier: Apache-2.0
"""Negative control: the DeepMind reference with the master key shifted by one.

Run against the vectors it must fail every key-dependent check (context keys,
g-values, num_ones, processor outputs) and pass the key-independent ones
(threefry2x32, shapes, empty outputs, masks and num_trials, since which
contexts repeat does not depend on the key). Measured on 2026-12-07: 91 pass,
153 fail. It shows that the validator does detect a wrong key.
"""
from __future__ import annotations

import adapter_deepmind as _ref

threefry2x32 = _ref.threefry2x32


def _shift(config):
    c = dict(config)
    c["key"] = (int(c["key"]) + 1) % (1 << 63)
    return c


def context_key(key, context_ids):
    return _ref.context_key((int(key) + 1) % (1 << 63), context_ids)


def g_values(ids, config):
    return _ref.g_values(ids, _shift(config))


def g_values_and_mask(ids, config):
    return _ref.g_values_and_mask(ids, _shift(config))


def processor_run(prompt_ids, config, steps):
    return _ref.processor_run(prompt_ids, _shift(config), steps)
