# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

from quill import QuillPress


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        attn_implementation="eager",
    )
    return LlamaForCausalLM(config).eval()


def prefill(model, press, n_tokens, chunk):
    input_ids = torch.randint(0, 128, (1, n_tokens), generator=torch.Generator().manual_seed(1))
    cache = DynamicCache()
    press.reset(n_tokens)
    with torch.inference_mode(), press(model):
        for start in range(0, n_tokens, chunk):
            ids = input_ids[:, start : start + chunk]
            position_ids = torch.arange(start, start + ids.shape[1]).unsqueeze(0)
            model.model(input_ids=ids, past_key_values=cache, position_ids=position_ids)
    return cache


def test_uniform_streaming_budget(model):
    press = QuillPress(compression_ratio=0.5, allocation="uniform", compress_every=64)
    press.scorer.n_features = 32
    cache = prefill(model, press, n_tokens=200, chunk=64)
    # Evictions at 128 and 192 tokens bring the cache to 100, then 8 tokens are appended.
    for layer in cache.layers:
        assert layer.keys.shape[2] == 108


def test_uniform_one_shot_budget(model):
    press = QuillPress(compression_ratio=0.5, allocation="uniform", compress_every=None)
    press.scorer.n_features = 32
    press.reset(200)
    assert press.chunk_size == 200
    cache = prefill(model, press, n_tokens=200, chunk=press.chunk_size)
    for layer in cache.layers:
        assert layer.keys.shape[2] == 100


def test_no_compression(model):
    press = QuillPress(compression_ratio=0.0, allocation="uniform", compress_every=64)
    cache = prefill(model, press, n_tokens=200, chunk=64)
    assert all(layer.keys.shape[2] == 200 for layer in cache.layers)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        QuillPress(compression_ratio=0.5, allocation="dynamic")
    with pytest.raises(ValueError):
        QuillPress(compression_ratio=0.5, compress_every=0)
