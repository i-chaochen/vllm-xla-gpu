# SPDX-License-Identifier: Apache-2.0
"""Sampling, which runs on device but is asserted on the host."""

from __future__ import annotations

import numpy as np
import pytest

from vllm_xla_gpu.plugin import sampling

jax = pytest.importorskip("jax", reason="sampling runs in JAX")
jnp = pytest.importorskip("jax.numpy")


class Params:
    """Enough of vLLM's `SamplingParams` for `from_params`."""

    def __init__(self, temperature=0.0, top_p=1.0, top_k=0):
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k


def test_a_zero_temperature_batch_is_recognised_as_greedy():
    """Worth a test rather than a comment: `all_greedy` selects a materially
    cheaper traced program, so getting it wrong is a silent slowdown."""
    spec = sampling.from_params([Params(), Params()], vocab_size=32)

    assert spec.all_greedy


def test_one_stochastic_request_makes_the_whole_batch_stochastic():
    spec = sampling.from_params([Params(), Params(temperature=0.8)], vocab_size=32)

    assert not spec.all_greedy


def test_a_missing_sampling_params_reads_as_greedy():
    """A pooling request carries none, and it will not be sampled from anyway."""
    spec = sampling.from_params([None], vocab_size=32)

    assert spec.all_greedy
    assert spec.top_k[0] == 32


def test_top_k_of_zero_means_the_whole_vocabulary():
    """vLLM spells 'no truncation' as 0 in some paths and -1 in others."""
    spec = sampling.from_params([Params(top_k=0), Params(top_k=-1)], vocab_size=17)

    assert list(spec.top_k) == [17, 17]


def test_greedy_sampling_picks_the_largest_logit():
    logits = jnp.asarray([[0.0, 5.0, 1.0], [7.0, 0.0, 2.0]])
    tokens = sampling.sample(jax.random.key(0), logits, None, all_greedy=True)

    assert list(np.asarray(tokens)) == [1, 0]


def test_a_zero_temperature_row_stays_greedy_in_a_mixed_batch():
    """The mixed path divides by temperature, and a zero there would produce
    infinities. The row must come back exactly greedy, not merely close."""
    logits = jnp.asarray([[0.0, 5.0, 1.0], [0.0, 1.0, 2.0]])
    spec = sampling.from_params([Params(), Params(temperature=1.0)], vocab_size=3)
    arrays = (
        jnp.asarray(spec.temperature),
        jnp.asarray(spec.top_p),
        jnp.asarray(spec.top_k),
    )

    tokens = np.asarray(sampling.sample(jax.random.key(0), logits, arrays, False))

    assert tokens[0] == 1


def test_top_k_of_one_forces_the_argmax_however_hot_the_temperature():
    """A high temperature would otherwise spread the draw across the vocabulary,
    so this isolates the mask rather than the sampler."""
    logits = jnp.asarray([[0.0, 5.0, 4.9, 4.8]])
    spec = sampling.from_params([Params(temperature=100.0, top_k=1)], vocab_size=4)
    arrays = (
        jnp.asarray(spec.temperature),
        jnp.asarray(spec.top_p),
        jnp.asarray(spec.top_k),
    )

    drawn = {
        int(sampling.sample(jax.random.key(seed), logits, arrays, False)[0])
        for seed in range(16)
    }

    assert drawn == {1}


def test_a_tiny_top_p_still_leaves_one_token_to_draw():
    """The top token alone can already exceed top_p. Masking everything would
    leave a row of -inf and a NaN draw, so column zero is pinned."""
    logits = jnp.asarray([[0.0, 10.0, 0.0, 0.0]])
    spec = sampling.from_params([Params(temperature=1.0, top_p=1e-6)], vocab_size=4)
    arrays = (
        jnp.asarray(spec.temperature),
        jnp.asarray(spec.top_p),
        jnp.asarray(spec.top_k),
    )

    drawn = {
        int(sampling.sample(jax.random.key(seed), logits, arrays, False)[0])
        for seed in range(8)
    }

    assert drawn == {1}


def _reference_keep(logits, top_p, top_k, vocab):
    """Which tokens survive, written the obvious way: one row at a time, with
    the mask built in sorted order and scattered back.

    This is vLLM's torch sampler spelled out. Top-k thresholds on the k-th
    largest logit, so ties at it all survive. Top-p masks by *position* in the
    sorted row, so ties at its cutoff survive only while the prefix has room --
    and the order among equals is the vocabulary's, which is what `_keep`
    promises and what vLLM's Triton sampler does.

    Deliberately the slow formulation: its job is to be transparently correct,
    so that `_keep` has something independent to agree with rather than only
    agreeing with itself.

    The nucleus is accumulated in float32, as the sampler accumulates it. In
    float64 the two disagree wherever the cutoff lands on a representable
    boundary -- ten equally likely candidates at `top_p=0.3` put the exclusive
    mass at exactly 0.3, which float32 rounds onto the threshold and float64
    just above it. Production is float32, so float32 is the answer to check.
    """
    logits = np.asarray(logits, dtype=np.float32)
    keep = np.ones(logits.shape, dtype=bool)
    for row_index, row in enumerate(logits):
        k = int(top_k[row_index])
        if k < vocab:
            keep[row_index] &= row >= np.sort(row)[::-1][k - 1]

        p = float(top_p[row_index])
        if p < 1.0:
            alive = np.where(keep[row_index], row, -np.inf)
            order = np.argsort(-alive, kind="stable")
            ordered = alive[order]
            shifted = np.exp(ordered - ordered.max())
            probability = shifted / shifted.sum()
            take = np.cumsum(probability) - probability < p
            take[0] = True
            mask = np.zeros(vocab, dtype=bool)
            mask[order] = take
            keep[row_index] &= mask
    return keep


def _survivors(logits, spec, width=None):
    """The mask `sample` would apply, read back off `_keep`."""
    return np.asarray(sampling._keep(
        jnp.asarray(logits),
        jnp.asarray(spec.top_p),
        jnp.asarray(spec.top_k),
        apply_k=spec.needs_top_k,
        apply_p=spec.needs_top_p,
        width=spec.filter_width if width is None else width,
        vocab=spec.vocab_size,
    ))


@pytest.mark.parametrize("top_p, top_k", [
    (1.0, 8), (0.87, 0), (0.87, 8), (0.34, 64), (0.993, 1), (1.0, 0),
])
@pytest.mark.parametrize("spread", [1.0, 0.1, 0.0])
def test_the_filters_keep_the_same_tokens_as_masking_in_sorted_order(top_p, top_k, spread):
    """The one ordering has to admit exactly what the three did.

    `spread` rounds the logits progressively harder, so the last case is
    integer-valued over 128 columns and every row is mostly ties. That is the
    case the threshold form used to get wrong, so it is the case worth
    parametrising rather than a continuous draw where no two logits are equal.
    """
    vocab = 128
    rows = 4
    draw = np.random.default_rng(0).normal(size=(rows, vocab))
    logits = np.asarray(np.round(draw, 1) if spread == 0.1 else
                        np.round(draw) if spread == 0.0 else draw, dtype=np.float32)
    spec = sampling.from_params(
        [Params(temperature=1.0, top_p=top_p, top_k=top_k)] * rows, vocab_size=vocab)

    assert np.array_equal(
        _survivors(logits, spec),
        _reference_keep(logits, spec.top_p, spec.top_k, vocab),
    )


def test_top_k_keeps_every_logit_equal_to_its_threshold():
    """vLLM thresholds on the k-th largest rather than counting off k tokens,
    so a tie at the threshold keeps more than k. Pinned because the rewrite
    could plausibly have counted instead."""
    vocab = 8
    logits = np.asarray([[5.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    spec = sampling.from_params(
        [Params(temperature=1.0, top_k=2)], vocab_size=vocab)

    assert list(_survivors(logits, spec)[0]) == [True] + [True] * 3 + [False] * 4


def test_top_p_takes_ties_at_its_cutoff_in_vocabulary_order():
    """Where top-k keeps every tie, top-p takes only as many as its prefix has
    room for -- the distinction this sampler had before the rewrite, and the
    one vLLM's torch path draws. Four equal logits, a nucleus with room for
    two: the two lowest vocabulary indices."""
    vocab = 4
    logits = np.asarray([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    spec = sampling.from_params(
        [Params(temperature=1.0, top_p=0.5)], vocab_size=vocab)

    assert list(_survivors(logits, spec)[0]) == [True, True, False, False]


def test_a_top_k_tie_wider_than_the_narrowed_window_forces_the_full_vocabulary():
    """The regression this guards: top-k keeps every logit equal to its
    threshold, so its candidate set is *not* bounded by k. Ordering only
    max(k) columns dropped the overflow from top-p's softmax denominator,
    inflating what was left and cutting the nucleus short -- here to a single
    token where the whole distribution admits two.

    Width also followed the batch's largest k, so the row's own result moved
    with whoever shared its step.
    """
    vocab = 32
    logits = np.asarray(
        [[np.log(2.0)] + [0.0] * 20 + [-10.0] * 11], dtype=np.float32)
    spec = sampling.from_params(
        [Params(temperature=1.0, top_p=0.1, top_k=2)], vocab_size=vocab)

    assert spec.filter_width == vocab
    assert list(np.flatnonzero(_survivors(logits, spec)[0])) == [0, 1]
    assert np.array_equal(
        _survivors(logits, spec),
        _reference_keep(logits, spec.top_p, spec.top_k, vocab),
    )


def test_narrowing_the_ordering_under_top_p_is_refused_outright():
    """`filter_width` never asks for it, so this is the backstop: a caller
    passing a width by hand gets an error rather than a different
    distribution."""
    spec = sampling.from_params(
        [Params(temperature=1.0, top_p=0.9, top_k=8)], vocab_size=64)

    with pytest.raises(ValueError, match="whole candidate set"):
        _survivors(np.zeros((1, 64), dtype=np.float32), spec, width=16)


def test_any_top_p_in_the_batch_forces_the_full_vocabulary():
    vocab = 256
    spec = sampling.from_params(
        [Params(temperature=1.0, top_k=50),
         Params(temperature=1.0, top_p=0.9, top_k=50)], vocab_size=vocab)

    assert spec.needs_top_k and spec.needs_top_p
    assert spec.filter_width == vocab


def test_a_row_without_a_k_bound_does_not_stop_the_others_narrowing():
    """Top-k alone is a threshold at the row's own k-th largest, which any
    width >= k reads correctly. So the unbounded row simply gets no bound, and
    one row's k cannot move another row's result."""
    vocab = 256
    spec = sampling.from_params(
        [Params(temperature=1.0, top_k=50), Params(temperature=1.0, top_k=0)],
        vocab_size=vocab)

    assert spec.filter_width == 64


def test_filter_width_is_bucketed_so_a_drifting_k_does_not_recompile():
    vocab = 4096
    widths = {
        k: sampling.from_params(
            [Params(temperature=1.0, top_k=k)], vocab_size=vocab).filter_width
        for k in (1, 16, 17, 40, 50, 64, 65)
    }

    assert widths == {1: 16, 16: 16, 17: 32, 40: 64, 50: 64, 64: 64, 65: 128}


def test_a_batch_that_truncates_nothing_needs_neither_filter():
    """`vllm bench latency` asks for exactly this, which is why three
    vocabulary orderings per step went unnoticed for so long."""
    spec = sampling.from_params(
        [Params(temperature=1.0), Params(temperature=1.0)], vocab_size=128256)

    assert not spec.needs_top_k
    assert not spec.needs_top_p


def test_a_greedy_row_does_not_switch_the_filters_on():
    """vLLM sends `SamplingParams` defaults with a greedy request, and a client
    that sets top_k alongside temperature=0 gets them honoured. The row's token
    is its argmax either way, so letting it vote would buy the whole batch an
    ordering nothing can observe."""
    vocab = 128256
    spec = sampling.from_params(
        [Params(top_p=0.9, top_k=50), Params(temperature=1.0)], vocab_size=vocab)

    assert not spec.all_greedy
    assert not spec.needs_top_k
    assert not spec.needs_top_p
    assert spec.filter_width == vocab


def test_a_greedy_row_does_not_widen_the_ordering_either():
    """Same reasoning for the width: the greedy row's k=4000 would otherwise
    order 4096 columns on the stochastic row's behalf."""
    vocab = 128256
    spec = sampling.from_params(
        [Params(top_k=4000), Params(temperature=1.0, top_k=50)], vocab_size=vocab)

    assert spec.filter_width == 64


def test_narrowing_does_not_change_the_token_drawn():
    """The filters feed a draw, and the draw is what callers see."""
    vocab = 512
    logits = jnp.asarray(
        np.random.default_rng(2).normal(size=(2, vocab)), dtype=jnp.float32)
    spec = sampling.from_params(
        [Params(temperature=1.0, top_k=50)] * 2, vocab_size=vocab)
    arrays = (jnp.asarray(spec.temperature), jnp.asarray(spec.top_p),
              jnp.asarray(spec.top_k))

    def draw(width):
        return [
            list(np.asarray(sampling.sample(
                jax.random.key(seed), logits, arrays, False,
                needs_top_k=True, needs_top_p=False, filter_width=width)))
            for seed in range(8)
        ]

    assert spec.filter_width == 64
    assert draw(spec.filter_width) == draw(vocab)


def test_the_filters_cannot_compile_more_than_eighteen_variants():
    """The static arguments partition the trace at compile time, so each
    distinct tuple is a compiled variant -- multiplied by the batch shapes
    `StepShapePlanner` already buckets. That cost lands on tail latency rather
    than on throughput, so it wants a bound rather than a comment.

    Bucketing the width is what bounds it: unbucketed it would be one variant
    per `k` a client ever sends. Top-p collapses the width to the vocabulary,
    so the thirteen narrow buckets are reachable only by a batch that filters
    on k alone.
    """
    vocab = 128256
    edges = [1, vocab - 1, vocab] + [k for exponent in range(4, 18)
                          for k in ((1 << exponent) - 1, 1 << exponent)
                          if k < vocab]
    keys = set()
    for temperature in (0.0, 1.0):
        for top_p in (1.0, 0.9):
            for k in edges:
                spec = sampling.from_params(
                    [Params(temperature=temperature, top_p=top_p, top_k=k)],
                    vocab_size=vocab)
                keys.add((spec.all_greedy, spec.needs_top_k, spec.needs_top_p,
                          spec.filter_width))

    assert len(keys) == 18
    narrow = sorted(width for _, needs_k, needs_p, width in keys
                    if needs_k and not needs_p)
    assert narrow == [1 << exponent for exponent in range(4, 17)] + [vocab]
