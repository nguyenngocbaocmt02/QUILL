# SPDX-License-Identifier: Apache-2.0

import torch
from transformers.models.llama.modeling_llama import rotate_half

from quill.scorer import QuillScorer, _rope_rotations


def random_inputs(n_heads=2, n_tokens=96, head_dim=16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    keys = torch.randn(1, n_heads, n_tokens, head_dim, generator=generator)
    values = torch.randn(1, n_heads, n_tokens, head_dim, generator=generator)
    queries = torch.randn(1, 2 * n_heads, 64, head_dim, generator=generator)
    return keys, values, queries


def scores_for(scorer, keys, values, queries):
    covariance = scorer.query_covariance(queries, torch.eye(keys.shape[-1]), keys.shape[1])
    spread = scorer.spread(covariance, keys)
    return scorer.score(keys, values, covariance, spread, layer_idx=0, seed=0)


def test_rope_rotation_matches_rotate_half():
    head_dim = 16
    angles = torch.rand(5, head_dim // 2) * 6
    cos, sin = torch.cat([angles.cos()] * 2, -1), torch.cat([angles.sin()] * 2, -1)
    x = torch.randn(5, head_dim)
    expected = x * cos + rotate_half(x) * sin
    rotated = torch.einsum("pij,pj->pi", _rope_rotations(cos, sin, head_dim), x)
    torch.testing.assert_close(rotated, expected)


def test_scores_shape_and_sinks():
    scorer = QuillScorer(n_features=32, n_sink=4)
    keys, values, queries = random_inputs()
    scores = scores_for(scorer, keys, values, queries)
    assert scores.shape == keys.shape[:3]
    assert (scores[..., :4].amin(-1) > scores[..., 4:].amax(-1)).all()


def test_leverage_is_bounded():
    scorer = QuillScorer(n_features=32, n_sink=4)
    keys, values, queries = random_inputs()
    scores = scores_for(scorer, keys, values, queries)[..., 4:]
    assert (scores > 0).all() and (scores < 1).all()
    assert (scores.sum(-1) < scorer.n_features).all()


def test_scores_are_deterministic():
    keys, values, queries = random_inputs()
    first = scores_for(QuillScorer(n_features=32), keys, values, queries)
    second = scores_for(QuillScorer(n_features=32), keys, values, queries)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
