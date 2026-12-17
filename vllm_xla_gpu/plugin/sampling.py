# SPDX-License-Identifier: Apache-2.0
"""Token sampling, in JAX.

vLLM's own sampler is torch, and torch here is a CPU-only build, so pulling
logits back to the host to sample would add a device-to-host round trip to every
decode step -- the one place in the loop where latency is entirely visible.

The transforms are applied per row with everything vectorised, so a batch mixing
greedy and stochastic requests takes one traced path rather than branching.
`temperature <= 0` selects greedy for that row, which is how vLLM spells it too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Below this a temperature is treated as a request for greedy decoding. Matches
# vLLM's own epsilon so a request that is greedy there is greedy here.
_EPS = 1e-5


@dataclass(frozen=True)
class SamplingSpec:
    """Per-request sampling parameters, as batched host arrays.

    One row per request, in page-table row order, so a row of this lines up with
    the same row of the logits.
    """

    temperature: np.ndarray
    top_p: np.ndarray
    top_k: np.ndarray
    vocab_size: int = 0

    @property
    def _stochastic(self) -> np.ndarray:
        """Which rows the filters can reach.

        A greedy row's token is its argmax whatever the filters leave behind,
        so its `top_p` and `top_k` get no vote in the decisions below. vLLM
        sends them anyway -- `SamplingParams` carries its defaults even when
        temperature is zero -- and letting them count would turn the filters on
        for a batch that cannot observe them.

        The row is still filtered, and with a width chosen for other rows its
        mask can come out wrong. `sample` discards it: a row at or below `_EPS`
        takes the argmax branch. It cannot come out *empty*, which would be a
        NaN draw rather than a discarded one, because a threshold read off the
        row's own ordering always leaves the token it was read from.
        """
        return self.temperature > _EPS

    @property
    def all_greedy(self) -> bool:
        """True when no row needs the stochastic path.

        Worth testing on the host: it selects a materially cheaper traced
        program, and the common serving case of an all-greedy batch would
        otherwise pay for sorting the vocabulary.
        """
        return not bool(np.any(self._stochastic))

    @property
    def needs_top_k(self) -> bool:
        """True when some stochastic row actually truncates the vocabulary.

        `from_params` spells "no truncation" as `top_k == vocab_size`, so a
        batch that asks for no truncation can skip the top-k bound entirely.
        """
        return bool(self.vocab_size and np.any(
            (self.top_k < self.vocab_size) & self._stochastic))

    @property
    def needs_top_p(self) -> bool:
        """True when some stochastic row actually truncates the tail.

        `top_p >= 1.0` keeps everything, so the ordering is pure cost for a
        batch that does not ask for it -- and `vllm bench latency` defaults to
        exactly that case, which is how this went unnoticed.
        """
        return bool(np.any((self.top_p < 1.0) & self._stochastic))

    @property
    def filter_width(self) -> int:
        """How many columns of each row's descending logits the filters need.

        Top-k is a per-row threshold at the k-th largest logit, and never looks
        past column `k`. So a top-k batch need not order the whole vocabulary:
        a `lax.top_k` of this width will do, and at a serving-typical k=50 that
        is 64 columns rather than 128k. The threshold it reads is the row's
        true k-th largest for any width >= k, so narrowing cannot make one
        row's result depend on another row's k.

        Top-p forces the full vocabulary back. Its nucleus normalises over the
        candidate set top-k leaves, and that set is *not* bounded by k: top-k
        keeps every logit equal to its threshold, so a tie there can push the
        candidates past any narrower window. Dropping the overflow from the
        softmax denominator inflates the remaining probabilities and cuts the
        nucleus short -- at `top_k=2, top_p=0.1` over `[log 2] + [0.0] * 20`,
        the top token's share goes from 2/22 to 2/17 and the nucleus from two
        tokens to one. Since the width follows the batch's largest k, that
        would also make a request's output depend on which requests share its
        step.

        Rounded up to a power of two so a batch whose k drifts between steps
        reuses a trace instead of recompiling the sampler.
        """
        vocab = int(self.vocab_size)
        if not self.needs_top_k or self.needs_top_p:
            return vocab
        bounded = (self.top_k < vocab) & self._stochastic
        largest = int(self.top_k[bounded].max())
        return min(1 << max(4, (largest - 1).bit_length()), vocab)


def from_params(params_by_request, vocab_size: int) -> SamplingSpec:
    """Build a spec from vLLM `SamplingParams`, one per request in batch order.

    A missing `SamplingParams` -- which is what a pooling request carries -- is
    read as greedy rather than rejected, since it will not be sampled from.
    """
    temperature, top_p, top_k = [], [], []
    for params in params_by_request:
        if params is None:
            temperature.append(0.0)
            top_p.append(1.0)
            top_k.append(vocab_size)
            continue
        temperature.append(float(getattr(params, "temperature", 0.0) or 0.0))
        top_p.append(float(getattr(params, "top_p", 1.0) or 1.0))
        # vLLM spells "no truncation" as 0 or -1 depending on the code path;
        # both mean the whole vocabulary.
        k = int(getattr(params, "top_k", 0) or 0)
        top_k.append(vocab_size if k <= 0 else min(k, vocab_size))

    return SamplingSpec(
        temperature=np.asarray(temperature, dtype=np.float32),
        top_p=np.asarray(top_p, dtype=np.float32),
        top_k=np.asarray(top_k, dtype=np.int32),
        vocab_size=vocab_size,
    )


def _descending(logits, width: int):
    """Each row's `width` largest logits, largest first.

    `lax.top_k` when the slice is narrower than the vocabulary, a sort when it
    is not. The sort is of values alone: `argsort` would carry an index column
    through the same comparisons for no gain here, because what the filters
    need from the ordering is a cutoff value and a count, not a permutation.
    """
    import jax.lax
    import jax.numpy as jnp

    if width >= logits.shape[-1]:
        return jnp.sort(logits, axis=-1)[:, ::-1]
    return jax.lax.top_k(logits, width)[0]


def _keep(logits, top_p, top_k, *, apply_k: bool, apply_p: bool,
          width: int, vocab: int):
    """Which tokens each row keeps, as a `[rows, vocab]` mask.

    Both filters read one ordering, which is what this is for: an earlier
    implementation ordered `[rows, vocab]` three times, twice of them to build
    a permutation and then invert it.

    Top-k is a value threshold at the k-th largest logit, so every logit equal
    to it survives and a row can retain more than k candidates. That is vLLM's
    torch sampler's behaviour too.

    Top-p is a *prefix* of the descending row, since cumulative mass only
    grows. Reading off the prefix's last value and reusing it as a threshold
    would be cheaper, but it would admit every tie at the cutoff rather than
    only as many as the nucleus has room for -- a different distribution, and
    not the one this sampler had before. So the prefix *length* comes back
    instead: everything above the cutoff value, plus as many logits equal to it
    as the length still allows, lowest vocabulary index first. vLLM's Triton
    sampler breaks the tie the same way; its torch sampler leaves it to
    whatever order `sort` happened to return.

    A row that asks for no truncation keeps everything.

    Only `width` columns are ordered, which `SamplingSpec.filter_width` sizes.
    Top-p needs all of them: see that property for why its candidate set is not
    bounded by k.
    """
    import jax.nn
    import jax.numpy as jnp

    if apply_p and width < vocab:
        raise ValueError(
            f"top-p normalises over the whole candidate set, which top-k ties "
            f"can push past a narrowed ordering; got width {width} of {vocab}")

    ordered = _descending(logits, width)
    keep = jnp.ones(logits.shape, dtype=bool)

    if apply_k:
        index = jnp.clip(top_k, 1, width) - 1
        bound = jnp.take_along_axis(ordered, index[:, None], axis=-1)
        bound = jnp.where((top_k < vocab)[:, None], bound, -jnp.inf)
        keep = logits >= bound
        # Top-p runs on the distribution top-k leaves behind, so drop the tail
        # here as well rather than normalising over tokens k already rejected.
        ordered = jnp.where(ordered < bound, -jnp.inf, ordered)

    if apply_p:
        probability = jax.nn.softmax(ordered, axis=-1)
        # Keep everything whose *exclusive* cumulative mass is still below the
        # threshold, which is the same as keeping the first token to cross it.
        # Pinning column zero guarantees a survivor even when the top token
        # alone already exceeds top_p.
        prefix = jnp.cumsum(probability, axis=-1) - probability < top_p[:, None]
        prefix = prefix.at[:, 0].set(True)
        length = jnp.sum(prefix, axis=-1, keepdims=True)
        cutoff = jnp.take_along_axis(ordered, length - 1, axis=-1)
        # Everything above the cutoff is in; the cutoff's own ties fill what is
        # left of the prefix, in vocabulary order. `rank` is a token's position
        # among its equals, so the comparison takes the lowest indices first.
        above = jnp.sum(logits > cutoff, axis=-1, keepdims=True)
        rank = jnp.cumsum(logits == cutoff, axis=-1, dtype=jnp.int32)
        tied = (logits == cutoff) & (rank <= length - above)
        nucleus = (logits > cutoff) | tied | (top_p >= 1.0)[:, None]
        keep = jnp.logical_and(keep, nucleus)

    return keep


def sample(rng, logits, spec_arrays, all_greedy: bool,
           needs_top_k: bool = True, needs_top_p: bool = True,
           filter_width: int = 0):
    """Sample one token per row of `logits`.

    Args:
      rng: a JAX PRNG key, split by the caller so each step differs.
      logits: `[num_rows, vocab]`.
      spec_arrays: `(temperature, top_p, top_k)` as device arrays.
      all_greedy: host-side, so the stochastic path can be traced away entirely.
      needs_top_k, needs_top_p: host-side, same reasoning one level down. The
        filters cost an ordering of `[rows, vocab]`, and they were being paid
        even when both were identities -- `top_p = 1.0` masks nothing and
        `top_k = vocab_size` makes the threshold the row minimum.
      filter_width: `SamplingSpec.filter_width`; how much of each row has to be
        ordered. Zero means the whole vocabulary. Static, since it is a shape.

    Returns:
      int32 `[num_rows]`.

    Raises:
      ValueError: if `filter_width` narrows the ordering while top-p is on,
        which `_keep` cannot answer correctly.
    """
    import jax.numpy as jnp
    import jax.random

    logits = logits.astype(jnp.float32)
    greedy = jnp.argmax(logits, axis=-1).astype(jnp.int32)
    if all_greedy:
        return greedy

    temperature, top_p, top_k = spec_arrays
    # Guard the divide before the select rather than after: a zero temperature
    # would produce inf, and the NaNs that follow from it in the categorical
    # draw are not confined to the rows the select later discards.
    safe = jnp.where(temperature > _EPS, temperature, 1.0)
    scaled = logits / safe[:, None]
    if needs_top_k or needs_top_p:
        # One ordering serves both filters.
        scaled = jnp.where(
            _keep(
                scaled, top_p, top_k,
                apply_k=needs_top_k, apply_p=needs_top_p,
                width=filter_width or logits.shape[-1],
                vocab=logits.shape[-1],
            ),
            scaled,
            -jnp.inf,
        )

    drawn = jax.random.categorical(rng, scaled, axis=-1).astype(jnp.int32)
    return jnp.where(temperature > _EPS, drawn, greedy)
