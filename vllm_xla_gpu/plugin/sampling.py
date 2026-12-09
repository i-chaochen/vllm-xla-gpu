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
    def all_greedy(self) -> bool:
        """True when no row needs the stochastic path.

        Worth testing on the host: it selects a materially cheaper traced
        program, and the common serving case of an all-greedy batch would
        otherwise pay for sorting the vocabulary.
        """
        return bool(np.all(self.temperature <= _EPS))

    @property
    def needs_top_k(self) -> bool:
        """True when some row actually truncates the vocabulary.

        `from_params` spells "no truncation" as `top_k == vocab_size`, so a
        batch that asks for no truncation can skip the top-k bound entirely.
        """
        return bool(self.vocab_size and np.any(self.top_k < self.vocab_size))

    @property
    def needs_top_p(self) -> bool:
        """True when some row actually truncates the tail.

        `top_p >= 1.0` keeps everything, so the ordering is pure cost for a
        batch that does not ask for it -- and `vllm bench latency` defaults to
        exactly that case, which is how this went unnoticed.
        """
        return bool(np.any(self.top_p < 1.0))

    @property
    def filter_width(self) -> int:
        """How many columns of each row's descending logits the filters need.

        Both filters reduce to a per-row threshold (see `_thresholds`), and
        top-k never looks past column `k`. So when the batch truncates, the
        whole vocabulary need not be ordered -- a `lax.top_k` of this width
        will do, and at a serving-typical k=50 that is 64 columns rather than
        128k.

        Two cases force the full vocabulary back:

        * no row truncates by k, so there is no bound to exploit;
        * top-p is also applied while some row does *not* truncate by k. That
          row's nucleus is defined over the whole distribution, and computing
          it over a truncated slice would silently change which tokens it
          admits. Narrowing is only safe when every row has a k that already
          bounds its nucleus.

        Rounded up to a power of two so a batch whose k drifts between steps
        reuses a trace instead of recompiling the sampler.
        """
        vocab = int(self.vocab_size)
        truncating = self.top_k < vocab
        if not self.needs_top_k:
            return vocab
        if self.needs_top_p and not bool(np.all(truncating)):
            return vocab
        largest = int(self.top_k[truncating].max())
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
    need from the ordering is a *value* threshold, not a permutation.
    """
    import jax.lax
    import jax.numpy as jnp

    if width >= logits.shape[-1]:
        return jnp.sort(logits, axis=-1)[:, ::-1]
    return jax.lax.top_k(logits, width)[0]


def _thresholds(logits, top_p, top_k, *, apply_k: bool, apply_p: bool,
                width: int, vocab: int):
    """The lowest logit each row keeps, as `[rows, 1]`.

    Both filters are expressible this way, which is what lets them share one
    ordering. Top-k obviously so. Top-p because `keep` below is necessarily a
    *prefix* of the descending row -- cumulative mass only grows -- so the set
    it admits is exactly the logits at or above the last kept one. Writing it
    as a threshold rather than a mask is what removes the inverse permutation
    an earlier implementation needed to undo its own sort, taking the filters
    from three orderings of `[rows, vocab]` to one.

    A row that asks for no truncation gets `-inf`, which keeps everything.

    Ties at the threshold are kept, so a row whose k-th and (k+1)-th logits are
    bit-identical can retain more than k candidates. vLLM's torch sampler
    breaks such ties by vocabulary position instead. The divergence needs
    exactly equal logits to show up at all, and leaving a coin-flip to the
    sampler rather than to tensor layout is the more defensible of the two.
    """
    import jax.nn
    import jax.numpy as jnp

    ordered = _descending(logits, width)
    threshold = jnp.full((logits.shape[0], 1), -jnp.inf, dtype=ordered.dtype)

    if apply_k:
        index = jnp.clip(top_k, 1, width) - 1
        bound = jnp.take_along_axis(ordered, index[:, None], axis=-1)
        bound = jnp.where((top_k < vocab)[:, None], bound, -jnp.inf)
        threshold = jnp.maximum(threshold, bound)
        # Top-p runs on the distribution top-k leaves behind, so drop the tail
        # here as well rather than normalising over tokens k already rejected.
        ordered = jnp.where(ordered < bound, -jnp.inf, ordered)

    if apply_p:
        probability = jax.nn.softmax(ordered, axis=-1)
        # Keep everything whose *exclusive* cumulative mass is still below the
        # threshold, which is the same as keeping the first token to cross it.
        # Pinning column zero guarantees a survivor even when the top token
        # alone already exceeds top_p.
        keep = jnp.cumsum(probability, axis=-1) - probability < top_p[:, None]
        keep = keep.at[:, 0].set(True)
        index = jnp.sum(keep, axis=-1) - 1
        bound = jnp.take_along_axis(ordered, index[:, None], axis=-1)
        bound = jnp.where((top_p < 1.0)[:, None], bound, -jnp.inf)
        threshold = jnp.maximum(threshold, bound)

    return threshold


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
        # One ordering serves both filters, and one comparison applies them.
        scaled = jnp.where(
            scaled < _thresholds(
                scaled, top_p, top_k,
                apply_k=needs_top_k, apply_p=needs_top_p,
                width=filter_width or logits.shape[-1],
                vocab=logits.shape[-1],
            ),
            -jnp.inf,
            scaled,
        )

    drawn = jax.random.categorical(rng, scaled, axis=-1).astype(jnp.int32)
    return jnp.where(temperature > _EPS, drawn, greedy)
