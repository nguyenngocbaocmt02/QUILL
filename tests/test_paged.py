# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

pytest.importorskip("flash_attn")

from quill.paged import BlockPool  # noqa: E402


def make_pool(max_blocks_per_head=2, num_blocks_ratio=1.0):
    return BlockPool(
        num_layers=2,
        num_heads=2,
        head_dim=4,
        max_blocks_per_head=max_blocks_per_head,
        block_size=4,
        num_blocks_ratio=num_blocks_ratio,
        device="cpu",
        dtype=torch.float32,
    )


def test_append_then_gather():
    pool = make_pool()
    keys = torch.randn(1, 2, 7, 4)
    pool.append(keys, -keys, layer_idx=1)
    pool.append(keys[:, :, :3], -keys[:, :, :3], layer_idx=1)
    gathered_keys, gathered_values = pool.gather(1)
    expected = torch.cat([keys, keys[:, :, :3]], dim=2)
    torch.testing.assert_close(gathered_keys, expected)
    torch.testing.assert_close(gathered_values, -expected)
    assert pool.cache_seqlens[0].sum() == 0


def test_replace_with_different_lengths():
    pool = make_pool()
    pool.append(torch.randn(1, 2, 8, 4), torch.randn(1, 2, 8, 4), layer_idx=0)
    free_before = pool.num_free
    new_keys = [torch.randn(5, 4), torch.randn(2, 4)]
    pool.replace(0, new_keys, [k + 1 for k in new_keys])
    assert pool.cache_seqlens[0, 0].tolist() == [5, 2]
    assert pool.num_free == free_before + 4 - 3
    keys, values = pool.gather(0)
    torch.testing.assert_close(keys[0, 0, :5], new_keys[0])
    torch.testing.assert_close(keys[0, 1, :2], new_keys[1])
    assert (keys[0, 1, 2:] == 0).all()
    torch.testing.assert_close(values[0, 1, :2], new_keys[1] + 1)


def test_snapshot_restore_after_growth():
    pool = make_pool()
    keys = torch.randn(1, 2, 6, 4)
    for layer_idx in range(2):
        pool.append(keys, keys, layer_idx)
    snapshot = pool.snapshot()
    context, _ = pool.gather(0)
    for layer_idx in range(2):
        pool.append(torch.randn(1, 2, 20, 4), torch.randn(1, 2, 20, 4), layer_idx)
    assert pool.num_blocks > snapshot["num_blocks"]
    pool.restore(snapshot)
    torch.testing.assert_close(pool.gather(0)[0], context)
    torch.testing.assert_close(pool.cache_seqlens, snapshot["cache_seqlens"])
    pool.append(torch.randn(1, 2, 40, 4), torch.randn(1, 2, 40, 4), 0)
    assert pool.cache_seqlens[0, 0].tolist() == [46, 46]
