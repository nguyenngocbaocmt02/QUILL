# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager

import torch
from einops import rearrange
from flash_attn.flash_attn_interface import flash_attn_with_kvcache
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


class BlockPool:
    """
    Paged KV storage with an independent block table per (layer, head).

    Each head owns a variable number of fixed-size blocks, so heads can keep different
    numbers of tokens and evicted tokens are physically released. The pool keeps one
    extra zero block at index `num_blocks` that empty table slots point to.
    """

    growth_margin = 0.125
    min_growth_blocks = 64

    def __init__(self, num_layers, num_heads, head_dim, max_blocks_per_head, block_size, num_blocks_ratio, device, dtype):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.max_blocks_per_head = max_blocks_per_head
        self.device = device
        self.num_blocks = int(num_layers * num_heads * max_blocks_per_head * num_blocks_ratio)
        self.key = torch.zeros((self.num_blocks + 1) * block_size, head_dim, dtype=dtype, device=device)
        self.value = torch.zeros_like(self.key)
        self.block_table = torch.full(
            (num_layers, 1, num_heads, max_blocks_per_head), self.num_blocks, dtype=torch.int32, device=device
        )
        self.cache_seqlens = torch.zeros((num_layers, 1, num_heads), dtype=torch.int32, device=device)
        self.reset()

    def reset(self):
        self.block_table.fill_(self.num_blocks)
        self.cache_seqlens.zero_()
        self.free_blocks = torch.arange(self.num_blocks - 1, -1, -1, dtype=torch.int32, device=self.device)
        self.num_free = self.num_blocks

    def _grow_pool(self, additional):
        old_size = self.num_blocks * self.block_size
        self.num_blocks += additional
        for name in ("key", "value"):
            old = getattr(self, name)
            new = torch.zeros((self.num_blocks + 1) * self.block_size, self.head_dim, dtype=old.dtype, device=self.device)
            new[:old_size] = old[:old_size]
            setattr(self, name, new)
        added = torch.arange(self.num_blocks - 1, self.num_blocks - additional - 1, -1, dtype=torch.int32, device=self.device)
        self.free_blocks = torch.cat([added, self.free_blocks])
        self.block_table[self.block_table == self.num_blocks - additional] = self.num_blocks
        self.num_free += additional

    def _grow_table(self, width):
        padding = torch.full(
            (*self.block_table.shape[:3], width - self.max_blocks_per_head),
            self.num_blocks,
            dtype=torch.int32,
            device=self.device,
        )
        self.block_table = torch.cat([self.block_table, padding], dim=-1)
        self.max_blocks_per_head = width

    def take(self, n):
        if n > self.num_free:
            self._grow_pool(n - self.num_free + max(self.min_growth_blocks, int(self.num_blocks * self.growth_margin)))
        blocks = self.free_blocks[self.num_free - n : self.num_free]
        self.num_free -= n
        return blocks

    def release(self, blocks):
        self.free_blocks[self.num_free : self.num_free + blocks.shape[0]] = blocks
        self.num_free += blocks.shape[0]

    def append(self, keys, values, layer_idx):
        """Append (1, h, t, d) keys and values at the end of every head of a layer."""
        _, n_heads, q_len, _ = keys.shape
        size = self.block_size
        table = self.block_table[layer_idx]
        start = self.cache_seqlens[layer_idx].to(torch.int64)
        end = start + q_len
        old_blocks = (start + size - 1) // size
        new_blocks = (end + size - 1) // size
        if (new_blocks > self.max_blocks_per_head).any():
            self._grow_table(int(new_blocks.max()))
            table = self.block_table[layer_idx]

        counts = (new_blocks - old_blocks).reshape(-1)
        total = int(counts.sum())
        if total > 0:
            free = self.take(total).to(torch.int64)
            owner = torch.repeat_interleave(torch.arange(counts.numel(), device=self.device), counts)
            offset = torch.arange(total, device=self.device) - (torch.cumsum(counts, 0) - counts)[owner]
            slot = old_blocks.reshape(-1)[owner] + offset
            table[owner // n_heads, owner % n_heads, slot] = free.to(torch.int32)
        self.cache_seqlens[layer_idx] = end.to(torch.int32)

        logical = start[..., None] + torch.arange(q_len, device=self.device)
        block_ids = torch.gather(table.to(torch.int64), -1, logical // size)
        index = (block_ids * size + logical % size).reshape(-1)
        self.key[index] = rearrange(keys, "b h s d -> (b h s) d")
        self.value[index] = rearrange(values, "b h s d -> (b h s) d")

    def gather(self, layer_idx):
        """Keys and values of a layer as (1, h, max_len, d), zero beyond each head's length."""
        lengths = self.cache_seqlens[layer_idx]
        max_len = int(lengths.max())
        positions = torch.arange(max_len, device=self.device)
        block_ids = torch.gather(
            self.block_table[layer_idx].long(), -1, (positions // self.block_size).expand(1, self.num_heads, -1)
        )
        index = (block_ids * self.block_size + positions % self.block_size).reshape(-1)
        valid = (positions < lengths[..., None])[..., None]
        shape = (1, self.num_heads, max_len, self.head_dim)
        keys = self.key[index].view(shape) * valid.to(self.key.dtype)
        values = self.value[index].view(shape) * valid.to(self.value.dtype)
        return keys, values

    def replace(self, layer_idx, keys_per_head, values_per_head):
        """Replace the content of a layer by new per-head sequences of any length."""
        size = self.block_size
        lengths = self.cache_seqlens[layer_idx, 0]
        used = (lengths.long() + size - 1) // size
        old = [self.block_table[layer_idx, 0, h, : int(used[h])].long() for h in range(self.num_heads) if used[h] > 0]
        if old:
            self.release(torch.cat(old).to(torch.int32))
        self.block_table[layer_idx, 0].fill_(self.num_blocks)
        self.cache_seqlens[layer_idx, 0].zero_()

        for h in range(self.num_heads):
            n = keys_per_head[h].shape[0]
            if n == 0:
                continue
            n_blocks = (n + size - 1) // size
            if n_blocks > self.max_blocks_per_head:
                self._grow_table(n_blocks + 4)
            free = self.take(n_blocks).long()
            self.block_table[layer_idx, 0, h, :n_blocks] = free.to(torch.int32)
            self.cache_seqlens[layer_idx, 0, h] = n
            positions = torch.arange(n, device=self.device)
            index = free[positions // size] * size + positions % size
            self.key[index] = keys_per_head[h]
            self.value[index] = values_per_head[h]

    def snapshot(self):
        return {
            "num_blocks": self.num_blocks,
            "block_table": self.block_table.clone(),
            "cache_seqlens": self.cache_seqlens.clone(),
            "free_blocks": self.free_blocks.clone(),
            "num_free": self.num_free,
        }

    def restore(self, snapshot):
        """Return to a snapshot taken while no eviction happened since; the pool may have grown."""
        sentinel, old_sentinel = self.num_blocks, snapshot["num_blocks"]
        width = snapshot["block_table"].shape[-1]
        self.block_table.fill_(sentinel)
        self.block_table[..., :width].copy_(snapshot["block_table"])
        if old_sentinel != sentinel:
            self.block_table[self.block_table == old_sentinel] = sentinel
        self.cache_seqlens.copy_(snapshot["cache_seqlens"])
        if old_sentinel == sentinel:
            self.free_blocks.copy_(snapshot["free_blocks"])
            self.num_free = snapshot["num_free"]
        else:
            in_use = torch.zeros(sentinel, dtype=torch.bool, device=self.device)
            used = self.block_table[self.block_table != sentinel]
            in_use[used.long()] = True
            free = torch.nonzero(~in_use).flatten().flip(0).to(torch.int32)
            if self.free_blocks.numel() < sentinel:
                self.free_blocks = torch.zeros(sentinel, dtype=torch.int32, device=self.device)
            self.free_blocks[: free.numel()] = free
            self.num_free = free.numel()


class PagedCache(DynamicCache):
    """Cache handed to the model while the attention kernels read from a BlockPool."""

    def __init__(self, pool: BlockPool):
        super().__init__()
        self.pool = pool
        self.seen_tokens = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seen_tokens

    def __len__(self):
        return self.pool.num_layers

    def snapshot(self):
        return {"seen_tokens": self.seen_tokens, **self.pool.snapshot()}

    def restore(self, snapshot):
        self.pool.restore(snapshot)
        self.seen_tokens = snapshot["seen_tokens"]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self.pool.append(key_states.contiguous(), value_states.contiguous(), layer_idx)
        if layer_idx == 0:
            self.seen_tokens += key_states.shape[2]
        return key_states, value_states


def _paged_attention(module, query, cache, scaling):
    pool = cache.pool
    batch_size, n_heads, _, _ = query.shape
    n_kv_heads = pool.num_heads
    groups = n_heads // n_kv_heads
    output = flash_attn_with_kvcache(
        rearrange(query, "b (h g) l d -> (b h) l g d", g=groups),
        rearrange(pool.key, "(n s) d -> n s 1 d", s=pool.block_size),
        rearrange(pool.value, "(n s) d -> n s 1 d", s=pool.block_size),
        cache_seqlens=rearrange(pool.cache_seqlens[module.layer_idx], "b h -> (b h)"),
        block_table=rearrange(pool.block_table[module.layer_idx], "b h n -> (b h) n"),
        softmax_scale=scaling,
        causal=True,
    )
    return rearrange(output, "(b h) l g d -> b l (h g) d", b=batch_size, g=groups), None


@contextmanager
def paged_attention(model):
    """Route attention through the block pool for layers that receive a PagedCache."""

    def wrap(kernel):
        def paged_kernel(module, query, key, value, attention_mask=None, **kwargs):
            cache = getattr(module, "_quill_cache", None)
            if isinstance(cache, PagedCache):
                return _paged_attention(module, query, cache, kwargs.get("scaling"))
            return kernel(module, query, key, value, attention_mask, **kwargs)

        return paged_kernel

    def remember_cache(module, args, kwargs):
        module._quill_cache = kwargs.get("past_key_values") or kwargs.get("past_key_value")

    kernels = dict(ALL_ATTENTION_FUNCTIONS.items())
    for name, kernel in kernels.items():
        ALL_ATTENTION_FUNCTIONS[name] = wrap(kernel)
    hooks = [layer.self_attn.register_forward_pre_hook(remember_cache, with_kwargs=True) for layer in model.model.layers]
    try:
        yield
    finally:
        for name, kernel in kernels.items():
            ALL_ATTENTION_FUNCTIONS[name] = kernel
        for hook in hooks:
            hook.remove()
        for layer in model.model.layers:
            layer.self_attn._quill_cache = None
