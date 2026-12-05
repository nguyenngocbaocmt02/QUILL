# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
from kvpress import BasePress
from kvpress.utils import get_prerope_query_states

from quill.scorer import QuillScorer


@dataclass
class QuillPress(BasePress):
    """
    QUILL streaming KV cache eviction.

    The prompt is prefilled in chunks. Every `compress_every` new tokens, each layer scores
    its cache with QUILL and evicts down to a fixed budget of `(1 - compression_ratio)`
    times the prompt length, so memory stays bounded during both prefill and generation.
    With `compress_every=None` the whole prompt is prefilled and compressed once, as in the
    KVPress benchmark.

    Parameters
    ----------
    compression_ratio : float
        Fraction of the prompt removed. 0.75 keeps 25% of the prompt tokens.
    allocation : str, default="adaptive"
        "adaptive": heads share the layer budget. Scores are made comparable across heads by
        the frozen spread S_h, every head keeps at least `alpha_safeguard` of its share, and
        the rest goes to the highest scores of the layer. Evicted tokens are released from a
        paged cache (requires flash-attn). "uniform": every head keeps the same number of tokens.
    compile : bool, default=False
        Compute features and leverage in bf16 with torch.compile. The Gram matrix and the
        linear system stay in fp32.
    compress_every : int or None, default=2048
        Number of new tokens between two evictions. None compresses once, after the prompt.
    alpha_safeguard : float, default=0.2
        Minimum fraction of its uniform share that each head keeps ("adaptive" only).
    block_size : int, default=256
        Paged cache block size ("adaptive" only).
    seed : int, default=0
        Seed of the random features.
    scorer : QuillScorer
        Hyperparameters of the score.
    """

    compression_ratio: float = 0.0
    allocation: str = "adaptive"
    compile: bool = False
    compress_every: Optional[int] = 2048
    alpha_safeguard: float = 0.2
    block_size: int = 256
    seed: int = 0
    scorer: QuillScorer = field(default_factory=QuillScorer)
    target_size: Optional[int] = field(default=None, init=False)
    paused: bool = field(default=False, init=False)

    def __post_init__(self):
        if self.allocation not in ("adaptive", "uniform"):
            raise ValueError(f"allocation must be 'adaptive' or 'uniform', got {self.allocation!r}")
        if not 0 <= self.compression_ratio < 1:
            raise ValueError("compression_ratio must be in [0, 1)")
        if self.compress_every is not None and self.compress_every <= 0:
            raise ValueError("compress_every must be positive or None")
        self.scorer.compile = self.compile
        self._pool = None
        self.reset(0)

    def reset(self, context_length: int):
        """Start a new prompt of `context_length` tokens."""
        self.target_size = max(1, int(context_length * (1 - self.compression_ratio)))
        self._context_length = context_length
        self._new_tokens = {}
        self._spread = {}
        self.paused = False

    @property
    def chunk_size(self) -> int:
        """Prefill chunk length: `compress_every`, or the whole prompt for one-shot compression."""
        return self.compress_every or max(self._context_length, 1)

    # Paged cache used by the adaptive allocation. The pool is sized from the first prompt
    # and reused, after a reset, by the following ones.

    def paged_cache(self, model):
        from quill.paged import BlockPool, PagedCache

        if self._pool is None:
            context_estimate = math.ceil(self.target_size / (1 - self.compression_ratio))
            config = model.config
            self._pool = BlockPool(
                num_layers=config.num_hidden_layers,
                num_heads=config.num_key_value_heads,
                head_dim=getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads,
                max_blocks_per_head=min(264, max(8, math.ceil(context_estimate / self.block_size) + 4)),
                block_size=self.block_size,
                num_blocks_ratio=min(1.0, 1.0 - self.compression_ratio + 0.10),
                device=model.device,
                dtype=model.dtype,
            )
        self._pool.reset()
        return PagedCache(self._pool)

    # Eviction

    def forward_hook(self, module, input, kwargs, output):
        if self.paused or self.compression_ratio == 0:
            return output
        layer_idx = module.layer_idx
        hidden_states = kwargs["hidden_states"]
        self._new_tokens[layer_idx] = self._new_tokens.get(layer_idx, 0) + hidden_states.shape[1]
        if self._new_tokens[layer_idx] < self.chunk_size:
            return output
        self._new_tokens[layer_idx] = 0
        cache = kwargs["past_key_values"]
        queries = get_prerope_query_states(module, hidden_states).float()
        next_position = int(kwargs["position_ids"][..., -1].max()) + 1
        if self.allocation == "uniform":
            self._evict_uniform(module, cache, queries, next_position)
        else:
            self._evict_adaptive(module, cache, queries, next_position)
        return output

    def _head_scores(self, module, keys, values, queries, next_position, key):
        """Scores of keys/values (b, h, t, d) whose query heads are `queries` (b, h_q, t, d)."""
        rotation = self.scorer.average_rotation(module.rotary_emb, next_position, keys.shape[-1], keys.device)
        covariance = self.scorer.query_covariance(queries, rotation, keys.shape[1])
        if key not in self._spread:
            self._spread[key] = self.scorer.spread(covariance, keys)
        return self.scorer.score(keys, values, covariance, self._spread[key], module.layer_idx, key[-1])

    def _evict_uniform(self, module, cache, queries, next_position):
        layer = cache.layers[module.layer_idx]
        keys, values = layer.keys, layer.values
        if keys.shape[2] <= self.target_size:
            return
        scores = self._head_scores(module, keys, values, queries, next_position, (module.layer_idx, self.seed))
        indices = scores.topk(self.target_size, dim=-1).indices.unsqueeze(-1).expand(-1, -1, -1, keys.shape[-1])
        layer.keys = keys.gather(2, indices).contiguous()
        layer.values = values.gather(2, indices).contiguous()

    def _evict_adaptive(self, module, cache, queries, next_position):
        pool = cache.pool
        layer_idx = module.layer_idx
        lengths = pool.cache_seqlens[layer_idx, 0].tolist()
        if max(lengths) <= self.target_size:
            return
        keys, values = pool.gather(layer_idx)
        n_heads = keys.shape[1]
        groups = queries.shape[1] // n_heads

        scores = torch.full((1, n_heads, keys.shape[2]), float("-inf"), device=keys.device)
        for h, length in enumerate(lengths):
            if length == 0:
                continue
            seed = self.seed + 104729 * h
            head_scores = self._head_scores(
                module,
                keys[:, h : h + 1, :length],
                values[:, h : h + 1, :length],
                queries[:, h * groups : (h + 1) * groups],
                next_position,
                (layer_idx, seed),
            )
            scores[:, h, :length] = head_scores[:, 0].float()

        log_spread = torch.stack(
            [self._spread[(layer_idx, self.seed + 104729 * h)].reshape(-1)[0].float() for h in range(n_heads)]
        ).log()
        scores = scores * (log_spread - log_spread.mean()).exp().view(1, -1, 1)

        n_safe = int(self.target_size * self.alpha_safeguard)
        for h, length in enumerate(lengths):
            if min(n_safe, length) > 0:
                top = scores[:, h].topk(min(n_safe, length), dim=-1).indices
                scores[:, h].scatter_(-1, top, torch.finfo(scores.dtype).max)
        n_kept = min(n_heads * self.target_size, sum(lengths))
        keep = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
        keep[scores.reshape(-1).topk(n_kept).indices] = True
        keep = keep.view(n_heads, -1)

        pool.replace(
            layer_idx,
            [keys[0, h, :length][keep[h, :length]] for h, length in enumerate(lengths)],
            [values[0, h, :length][keep[h, :length]] for h, length in enumerate(lengths)],
        )
