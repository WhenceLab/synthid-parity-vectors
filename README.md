# SynthID-Text parity vectors (DeepMind `synthid-text`, key/depth interface)

Frozen inputs, and the outputs of the DeepMind reference implementation on
them. A port of SynthID-Text to the `key`/`depth` interface can use them to
show that it produces the same g-values, masks and processed scores. The port
in view is the rewrite of `SynthIDTextWatermarkLogitsProcessor` in
`transformers` discussed in
[huggingface/transformers#49498](https://github.com/huggingface/transformers/issues/49498).

The vectors do not apply to the current `transformers` interface (a list of
keys, a linear congruential hash, a 65 536-entry `torch.randint` table): its
outputs have no mapping to these.

This repository is not affiliated with Google DeepMind or Hugging Face.
SynthID is a Google trademark.

## What the vectors catch

Each case below targets a mistake a port can make without any visible
error on short examples.

- **Large keys.** The master key is a 64-bit integer. The grid has keys
  above 2^32, where the high word of the key is non-zero, and the largest
  value 2^63 − 1. A port that truncates the key to 32 bits fails the keys
  above 2^32; one that passes it through a float64 fails 2^63 − 1.
- **Depth past 64.** Each layer of the tournament takes one bit from the
  Threefry output. Depth 64 uses bit 63, the sign bit of an int64; depth 65
  and 100 need a second Threefry block. Both are in the grid.
- **The Threefry function itself.** It is checked against six known answers
  taken from DeepMind's own test file before anything else is built.
- **Context keys.** The key of each n-gram context is checked on its own,
  for contexts of 1, 4 and 7 tokens, so a port can find which step goes
  wrong.
- **Sequence edges.** N-gram lengths 2 to 5, a sequence shorter than the
  n-gram (no output) and one of exactly its length.
- **Repeated contexts.** Detection counts a context once within a history
  window. The masks cover repeats, a window smaller than the repeat period,
  an end-of-sequence token in the middle, and a list of end-of-sequence ids.
- **Generation state.** The processor keeps state between calls. The runs
  cover the first `ngram_len − 1` calls, which leave the scores unchanged,
  the option that watermarks them anyway, repeated contexts, two rows in one
  batch with separate histories, and `advance`, which updates the history
  without watermarking.
- **The two update formulas.** `num_leaves` 2 and 3 take different code
  paths.
- **Masked entries.** Entries removed by top-k (`-inf`) must stay `-inf`.
- **A full vocabulary.** One run has every token of a 32 000-token
  vocabulary as a candidate.

Checks on the test itself:

- **Inputs are exact.** Logits are rebuilt from seeds and checked against a
  digest before the port is called, so a failure is never a difference in
  the inputs.
- **A wrong key is caught.** The validator runs 244 checks on the 89
  vectors (several per vector). The same reference code with the key
  shifted by one fails every key-dependent check, 153 of the 244.
- **Several machines.** The reference was run on two CPU builds of torch and
  three graphics cards. "Scores on another device" below says which outputs
  match exactly everywhere and how to judge the others.

## Reference

| | |
| --- | --- |
| Code | google-deepmind/synthid-text, commit `07c83fea815b78d9454f9df18fdef8d940803e7c`, package version 0.3.0. Source archive: `https://github.com/google-deepmind/synthid-text/archive/07c83fea815b78d9454f9df18fdef8d940803e7c.tar.gz`, sha256 `d6e4407dda94202209fe7fd4ba868718b510fe39d11b0004a92a02690e1475e4` |
| Files used | `src/synthid_text/hashing_function.py`, sha256 `8be617a6e1a302eda10135aa09312db8d3fb80ab1b3bf71c70538f1ded204b04`; `src/synthid_text/logits_processing.py`, sha256 `fcf4d2c3902dbf52e646c189bc508fa1ed5b7cf4e55c595cf5fbd9972036226b` |
| Environment of the build | the archive's `src/` on `PYTHONPATH`, nothing else installed from it; Python 3.11.13, torch 2.7.1+cu128 run on CPU, transformers 5.15.1 (imported by `logits_processing.py` for a base class only), numpy 2.2.6 |
| Licence of the reference | Apache License 2.0 (source headers "Copyright 2026 Google LLC") |

The vectors are pinned to that commit. On 2026-12-07 the upstream head was
`6452fbb837` (2026-11-18), three commits later, and those commits touch only
two `*_test.py` files.

Before building, the builder checks that the DeepMind code reproduces six
Threefry-2x32 known answers copied from the archive's own
`hashing_function_test.py` (three Random123 KAT vectors, three outputs that
the test file says were generated with JAX); it stops otherwise. Two builds
gave the same file.

## Contents

`vectors/synthid_dm_parity_v0.jsonl`: 89 vectors, one JSON object per line,
sha256 `8d91779175eb5c99147023388ad47a167d64b0267d80f6260456c99515e91334`.

| kind | n | inputs | checked outputs (tolerance) |
| --- | --- | --- | --- |
| `threefry2x32` | 12 | key and counter, two uint32 words each | output words (exact) |
| `context_key` | 12 | master `key`, context ids (1, 4 or 7 tokens) | base key, folded context key, packed int64 (exact) |
| `g_values` | 42 | `key`, `depth`, `ngram_len`, ids | shape, bits per n-gram as a `'0'/'1'` string, sha256 of the bits (exact) |
| `g_values_and_mask` | 6 | as above, plus `context_history_size` and `eos_token_id` (int or list) | g bits, scoring mask, `num_ones`, `num_trials` (exact) |
| `processor` | 17 | a stateful run of 4 to 10 steps, described below | processed scores at every call, per row (tolerance below) |

Each `processor` vector holds `prompt_ids` (one list per row), `config`
(`key`, `depth`, `ngram_len`, `num_leaves`, `skip_first_ngram_calls`,
`context_history_size`, and `top_k` per row, or null) and `steps`. Each step
gives `advance` (true for a step that only updates the state),
`next_tokens` (one per row, appended after the step), `logits_seeds` (one per
row) and `logits_sha256`. The logits of a step are rebuilt from the seeds:
`numpy.random.default_rng(seed).standard_normal(vocab_size).astype(float32)`
per row, entries below the k-th largest set to `-inf` when the row has a
`top_k`. The validator checks `logits_sha256` before calling the adapter.
NumPy does not promise that this stream stays the same across versions; a
failing `logits_sha256` check points at your NumPy, not at your port.

The `g_values` vectors also carry `sum` and `mean` of the g-values, and the
`g_values_and_mask` vectors carry `masked_mean`. They are written with a
tolerance but the validator does not check them: informative only.

`level`, `family`, `rng_class` and `kit_version` are bookkeeping fields.
`rng_class` is `universal` on every vector: no input depends on a device's
random number generator.

Grid: keys 0, 654, 2^32 + 12345 (high word non-zero) and 2^63 − 1 for the
keys and g-values, plus 987 654 321 in one processor run; depth 1, 30, 64,
65 and 100 (65 and 100 need a second Threefry block, and depth 64 and above
use bit 63 of a 64-bit word, which is the sign bit of an int64); `ngram_len`
2 to 5; vocabularies of 64 to 256 000 tokens; a sequence shorter than
`ngram_len` (empty output) and one exactly `ngram_len` long. The masks cover
repeated contexts, a history window smaller than the repeat period, an EOS
token in the middle and a list of EOS ids.

The 17 processor runs cover:
- the first `ngram_len − 1` calls (scores unchanged) and, in 4 runs,
  `skip_first_ngram_calls=False` (3 of them with a non-zero key);
- repeated contexts, `-inf` entries from top-k, `num_leaves` 2 and 3;
- 3 runs with a batch of 2 rows, each row with its own top-k (or none) and
  its own history (one row repeats its contexts, the other does not);
- 1 run over a 32 000-token vocabulary with every token a candidate;
- 1 run (`dm-processor-0089`) that interleaves 6 watermarked calls with 4
  calls to `SynthIDLogitsProcessor.advance(input_ids)`, which updates the
  context history without watermarking (the DeepMind speculative decoding
  uses it).

Bits, masks, keys and scores are outputs of the DeepMind code. `sum`, `mean`,
`num_ones`, `num_trials`, `masked_mean` and `sha256_bits` are computed from
those outputs by `build_parity.py` (masked sums, as `FrequentistDetector`
does).

Tolerance on processed scores: |gap| <= 1e-4 + 1e-5 × |expected| on finite
entries, and `-inf` positions exact. This tolerance is a convention.
The processor returns updated log-probabilities and sets zero-probability
entries to -1e12; finite scores go down to that floor in 8 runs, and the
largest absolute value above the floor is about 103, hence the relative term.
On CPU with torch 2.7.1 the reference adapter matches the file within
4e-6 (the file keeps the shortest decimal that rounds back to the float32
value, 8 or 9 significant digits).

Detector: at this commit the detectors are `FrequentistDetector.p_value`
(needs scipy) and a Bayesian detector (JAX, flax); neither is covered, and no
p-value is published. `num_ones` and `num_trials`, which determine the
frequentist detector's binomial p-value, are.

## Running

Requirements: Python 3 and numpy for the validator. The reference adapter
also needs torch and transformers, and the DeepMind source:

```
curl -L -o synthid-text.tar.gz https://github.com/google-deepmind/synthid-text/archive/07c83fea815b78d9454f9df18fdef8d940803e7c.tar.gz
echo "d6e4407dda94202209fe7fd4ba868718b510fe39d11b0004a92a02690e1475e4  synthid-text.tar.gz" | sha256sum -c
tar xzf synthid-text.tar.gz
PYTHONPATH=synthid-text-07c83fea815b78d9454f9df18fdef8d940803e7c/src python validate_parity.py --adapter adapter_deepmind.py
```

Run from the repository root. Options: `--verbose` prints every check,
`--json out.json` writes the results, `--portable` judges the processed
scores with the cross-device criterion described in "Scores on another
device". The exit status is 1 when a check fails and 0 otherwise,
including when every vector is skipped, so read the pass count.

| adapter | what it is | result on the 89 vectors |
| --- | --- | --- |
| `adapter_deepmind.py` | the reference code itself | 244 checks pass, 0 fail |
| `adapter_negative_control.py` | the reference with `key + 1` | 91 pass, 153 fail: every key-dependent check fails; Threefry, shapes, empty outputs, masks, trial counts and the 17 logits digests pass |
| `adapter_port_template.py` | empty template for a port | 89 vectors skipped; the 17 logits digests pass, since they are checked before the adapter is called (only when the adapter defines `processor_run`) |

### For a port

Copy `adapter_port_template.py`, fill in the entry points the port has,
delete the others (a missing entry point is reported as skipped), and run
`python validate_parity.py --adapter my_adapter.py`. No `PYTHONPATH` is
needed unless the adapter imports something.

| entry point | vectors | contract |
| --- | --- | --- |
| `threefry2x32(key, counter)` | 12 | two `[uint32, uint32]` in, `[uint32, uint32]` out |
| `context_key(key, context_ids)` | 12 | returns `base_key`, `context_key` (word pairs) and `packed_int64` |
| `g_values(ids, config)` | 42 | `ids` is one row; returns 0/1 of shape `(max(0, len(ids) − ngram_len + 1), depth)` |
| `g_values_and_mask(ids, config)` | 6 | also returns the mask, length `max(0, len(ids) − ngram_len + 1)`; `eos_token_id` is an int or a list |
| `processor_run(prompt_ids, config, steps)` | 17 | one fresh stateful processor for the whole run; `steps[i]["logits"]` is given already rebuilt, top-k already applied (do not apply it again); return the scores of each call, `None` for an advance step |

The g-values and masks are integers and are compared exactly. A port that has no Threefry or context-key function
skips those 24 vectors; one without an `advance` method can raise
`NotImplementedError` in `processor_run` when a step has `"advance": true`
(only `dm-processor-0089`), and that run is reported as skipped. The
template's docstrings give the full contract.

To rebuild the vectors (CPU only):

```
CUDA_VISIBLE_DEVICES= PYTHONPATH=<synthid-text checkout>/src python build_parity.py > vectors/synthid_dm_parity_v0.jsonl
```

## Scores on another device

The integer outputs (Threefry words, context keys, g-values, masks, counts)
are the same on every setup measured. The processed scores differ slightly
from one setup to another, for the reason given after the table.

| setup | torch, numpy | default check | `--portable` |
| --- | --- | --- | --- |
| CPU, two machines (the vectors were built on one) | 2.7.1+cu128, 2.2.6 | 244 pass | 244 pass |
| CPU, a third machine | 2.12.0a0+rocm7.12.0a20260307 (pre-release), 2.5.2 | 239 pass, 5 fail | 244 pass |
| NVIDIA RTX 3090 | 2.7.1+cu128, 2.2.6 | 233 pass, 11 fail | 244 pass |
| NVIDIA RTX 5090 | 2.7.1+cu128, 2.2.6 | 233 pass, 11 fail | 244 pass |
| AMD Radeon 8060S | 2.12.0a0+rocm7.12.0a20260307 (pre-release), 2.5.2 | 233 pass, 11 fail | 244 pass |

The 244 checks are 210 on integer outputs, 17 on the logits digests and 17
on processed scores. Every failure above is a processed-score check; the
integer checks pass on all six setups. Measured on 2026-12-07 with
`adapter_deepmind.py`, `WM_DEVICE=cuda` on the graphics cards. The negative
control fails 153 checks with and without `--portable`.

Compared with the file, the largest gap is 0.0025 on entries whose expected
log-probability is above -20, on the three graphics cards. Below -20 it
reaches 2.2 (Radeon), and 32 to 41 entries are at the -1e12 floor on one
side only.

**Why the scores move.** At each layer the update multiplies the probability
of every token whose g-value is 0 by 1 − G (by (1 − G)² when `num_leaves`
is 3), where G is the probability mass of the tokens whose g-value is 1.
When G is very close to 1, 1 − G is the difference of two nearly equal
numbers, and its few remaining digits come from rounding.

`cancellation_check.py` measures this on CPU (torch 2.7.1, numpy 2.2.6). It
records the input of every update that the processor keeps (an update for a
repeated context is discarded and not counted), tags the tokens for which
that factor fell below 1e-4 at some layer where their g-value was 0
(computed in float64 with a correctly rounded sum), then recomputes every
update twice in float32, summing G left to right and then right to left:

- 1 245 of 101 497 candidate tokens are tagged. Between the two orders they
  differ by up to 0.81, and they hold all 36 entries that reach the -1e12
  floor in one order and not in the other.
- On the other tokens, the change of order alone moves the score by at most
  0.0027.

So a different summation order is enough to produce gaps of the size seen
between devices. That devices differ by their summation order is an
inference; other differences, in `softmax` or `exp`, are not ruled out.

In float64, CPU and graphics cards agree within 7e-7 on entries above -20.
Below -20 they still differ, by more than 1e-4 on 7 entries (up to 0.29),
and 26 to 33 entries are at the floor on one side only. `device_gap.py`
gives the per-setup figures; `device_gap.py --compare` compares the float64
outputs of two setups.

The tagged tokens are improbable: their highest log-probability is -14.9,
a probability below 1 in 2 million. The highest-scoring token was the same
on every setup in all 166 (step, row) pairs, 104 of which carry a
watermarking update (in the others the scores pass through unchanged).

**Judging a port on another device.** The default check uses the tolerance
written in the file, which holds only when the arithmetic is the same as
the build's. `--portable` keeps the integer checks exact and, for processed
scores, requires on every row:

- the same top token, `-inf` at the same positions, and no NaN;
- a gap of at most 0.005 on entries whose expected log-probability is above
  -20 (tagged tokens up to -14.9 are among them);
- entries expected at or below -20 to stay at or below -10.

Both thresholds are empirical: the largest gap measured above -20 is 0.0025
on the graphics cards, and 0.0027 from a change of summation order alone on
untagged tokens, so the margin is under a factor of 2.

## Not covered

- The p-value of the frequentist detector, and the Bayesian detector.

## Files

`build_parity.py` (builder), `validate_parity.py` (validator, numpy only),
the three adapters above, `device_gap.py` and `cancellation_check.py` (the
measurements in "Scores on another device"), `vectors/`, `LICENSE`, `LICENSE-VECTORS`, `NOTICE`,
`CITATION.cff`.

## Licence

Code: Apache License 2.0 (`LICENSE`). Vectors: CC BY 4.0
(`LICENSE-VECTORS`). This repository contains no DeepMind source code, only
six Threefry known-answer constants from its test file; see `NOTICE`.

## About

These vectors come from WhenceLab, an independent project by Sylvain
Deauré on the provenance of AI-generated text. It measures text watermarks
(KGW, SynthID-Text, EXP/Gumbel) on open-weight models with its own keys:
how much text a detector needs, how the scores behave from one machine to
another, and how the marks survive edits. A test kit for the watermarking
code currently in `transformers` and a dataset of watermarked texts will be
published under the same GitHub organization,
[github.com/WhenceLab](https://github.com/WhenceLab).

## Citing and contact

Archived on Zenodo: [doi:10.5281/zenodo.24967780](https://doi.org/10.5281/zenodo.24967780)
(all versions; the Zenodo page lists the DOI of each release). See also `CITATION.cff`. A new version of the vectors gets a new file name and a
new `kit_version`. To report a discrepancy, open an issue in this repository.
