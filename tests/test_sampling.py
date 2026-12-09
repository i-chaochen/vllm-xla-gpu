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
    """Which tokens survive, written the obvious way: build the mask in sorted
    order and scatter it back.

    This is the shape the filters had before they were rewritten as a per-row
    threshold, and it is deliberately the slow formulation -- its job is to be
    transparently correct, so that `_thresholds` has something independent to
    agree with rather than only agreeing with itself.
    """
    logits = np.asarray(logits, dtype=np.float64)
    keep = np.ones(logits.shape, dtype=bool)
    for row_index, row in enumerate(logits):
        k = int(top_k[row_index])
        if k < vocab:
            kept = np.argsort(-row, kind="stable")[:k]
            mask = np.zeros(vocab, dtype=bool)
            mask[kept] = True
            keep[row_index] &= mask

        p = float(top_p[row_index])
        if p < 1.0:
            order = np.argsort(-row, kind="stable")
            ordered = np.where(keep[row_index][order], row[order], -np.inf)
            shifted = np.exp(ordered - ordered.max())
            probability = shifted / shifted.sum()
            take = np.cumsum(probability) - probability < p
            take[0] = True
            mask = np.zeros(vocab, dtype=bool)
            mask[order] = take
            keep[row_index] &= mask
    return keep


def _survivors(logits, spec, width=None):
    """The mask `sample` would apply, read back off `_thresholds`."""
    threshold = sampling._thresholds(
        jnp.asarray(logits),
        jnp.asarray(spec.top_p),
        jnp.asarray(spec.top_k),
        apply_k=spec.needs_top_k,
        apply_p=spec.needs_top_p,
        width=spec.filter_width if width is None else width,
        vocab=spec.vocab_size,
    )
    return np.asarray(logits) >= np.asarray(threshold)


@pytest.mark.parametrize("top_p, top_k", [
    (1.0, 8), (0.9, 0), (0.9, 8), (0.3, 64), (0.99, 1), (1.0, 0),
])
def test_the_threshold_form_keeps_the_same_tokens_as_masking_in_sorted_order(top_p, top_k):
    """The rewrite rests on `keep` being a prefix of the descending row, which
    makes the kept set a value threshold and the inverse permutation
    unnecessary. If that reasoning is wrong anywhere, it is wrong here.

    Logits are drawn from a continuous distribution so no two tie: the two
    formulations genuinely do differ on exact ties, and that difference is
    documented rather than asserted away.
    """
    vocab = 128
    logits = np.asarray(
        np.random.default_rng(0).normal(size=(4, vocab)), dtype=np.float32)
    spec = sampling.from_params(
        [Params(temperature=1.0, top_p=top_p, top_k=top_k)] * 4, vocab_size=vocab)

    assert np.array_equal(
        _survivors(logits, spec),
        _reference_keep(logits, spec.top_p, spec.top_k, vocab),
    )


def test_ordering_only_the_top_k_columns_keeps_the_same_tokens():
    """Top-k never looks past column k, so the vocabulary need not be ordered.
    The narrow path is the one serving traffic will take, and it has to admit
    exactly what the full ordering would."""
    vocab = 512
    logits = np.asarray(
        np.random.default_rng(1).normal(size=(3, vocab)), dtype=np.float32)
    spec = sampling.from_params(
        [Params(temperature=1.0, top_p=0.9, top_k=50)] * 3, vocab_size=vocab)

    assert spec.filter_width == 64
    assert np.array_equal(
        _survivors(logits, spec),
        _survivors(logits, spec, width=vocab),
    )


def test_a_row_that_does_not_truncate_by_k_forces_the_full_vocabulary():
    """Narrowing is only sound when every row's nucleus is already bounded by
    its k. One unbounded row and the slice would silently redefine top-p for
    that row, which is a wrong answer rather than a slow one."""
    vocab = 256
    spec = sampling.from_params(
        [Params(temperature=1.0, top_p=0.9, top_k=50),
         Params(temperature=1.0, top_p=0.9, top_k=0)], vocab_size=vocab)

    assert spec.needs_top_k and spec.needs_top_p
    assert spec.filter_width == vocab


def test_the_same_row_without_top_p_still_narrows():
    """Without top-p there is nothing to normalise, so the unbounded row simply
    gets a -inf threshold and the bounded one still narrows."""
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


def test_narrowing_does_not_change_the_token_drawn():
    """The filters feed a draw, and the draw is what callers see."""
    vocab = 512
    logits = jnp.asarray(
        np.random.default_rng(2).normal(size=(2, vocab)), dtype=jnp.float32)
    spec = sampling.from_params(
        [Params(temperature=1.0, top_p=0.9, top_k=50)] * 2, vocab_size=vocab)
    arrays = (jnp.asarray(spec.temperature), jnp.asarray(spec.top_p),
              jnp.asarray(spec.top_k))

    def draw(width):
        return [
            list(np.asarray(sampling.sample(
                jax.random.key(seed), logits, arrays, False,
                needs_top_k=True, needs_top_p=True, filter_width=width)))
            for seed in range(8)
        ]

    assert draw(spec.filter_width) == draw(vocab)
