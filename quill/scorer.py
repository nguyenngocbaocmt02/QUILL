# SPDX-License-Identifier: Apache-2.0

import math
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch


@contextmanager
def _tf32():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _rope_rotations(cos: torch.Tensor, sin: torch.Tensor, head_dim: int) -> torch.Tensor:
    """RoPE as explicit (positions, head_dim, head_dim) matrices, partial RoPE included."""
    rotary_dim = cos.shape[-1]
    half = rotary_dim // 2
    rotations = torch.eye(head_dim, device=cos.device, dtype=cos.dtype).expand(cos.shape[0], -1, -1).clone()
    rotate_half = torch.zeros(rotary_dim, rotary_dim, device=cos.device, dtype=cos.dtype)
    rotate_half[half:, :half] = torch.eye(half, device=cos.device, dtype=cos.dtype)
    rotate_half[:half, half:] = -torch.eye(half, device=cos.device, dtype=cos.dtype)
    identity = torch.eye(rotary_dim, device=cos.device, dtype=cos.dtype)
    rotations[:, :rotary_dim, :rotary_dim] = cos.unsqueeze(1) * identity + sin.unsqueeze(1) * rotate_half
    return rotations


def _cholesky(matrix: torch.Tensor) -> torch.Tensor:
    """Cholesky factor with diagonal jitter, falling back to float64 on CPU."""
    matrix = 0.5 * (matrix + matrix.transpose(-2, -1))
    if not torch.isfinite(matrix).all():
        raise FloatingPointError("non-finite matrix in QUILL")
    identity = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    result = torch.linalg.cholesky_ex(matrix)
    if not (result.info != 0).any() and torch.isfinite(result.L).all():
        return result.L
    scale = torch.diagonal(matrix, dim1=-2, dim2=-1).abs().amax(-1)[..., None, None].clamp_min(1e-12)
    for jitter in (1e-4, 1e-3, 1e-2, 1e-1):
        result = torch.linalg.cholesky_ex(matrix + scale * jitter * identity)
        if not (result.info != 0).any() and torch.isfinite(result.L).all():
            return result.L
    matrix64, identity64, scale64 = matrix.double().cpu(), identity.double().cpu(), scale.double().cpu()
    for jitter in (1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0):
        result = torch.linalg.cholesky_ex(matrix64 + scale64 * jitter * identity64)
        if not (result.info != 0).any() and torch.isfinite(result.L).all():
            return result.L.to(device=matrix.device, dtype=matrix.dtype)
    raise RuntimeError("QUILL Cholesky factorization failed")


def _project(keys, values, metric_root, key_basis, phase, value_basis):
    transformed_keys = torch.einsum("bhij,bhtj->bhti", metric_root.transpose(-2, -1), keys)
    key_projection = torch.einsum("bhtd,hfd->bhtf", transformed_keys, key_basis) + phase.unsqueeze(0).unsqueeze(2)
    value_projection = torch.einsum("bhtd,hfd->bhtf", values, value_basis)
    return key_projection, value_projection


def _gram(features):
    gram = torch.einsum("bhtd,bhte->bhde", features, features)
    return 0.5 * (gram + gram.transpose(-2, -1))


def _features(keys, values, metric_root, key_basis, phase, value_basis, scale):
    key_projection, value_projection = _project(keys, values, metric_root, key_basis, phase, value_basis)
    return scale * torch.cos(key_projection) * value_projection


def _gram_fp32(features):
    """Gram matrix in fp32 with TF32 off: the ridge is small next to its entries."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return _gram(features.float())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _leverage(features, inverse):
    projected = torch.einsum("bhde,bhte->bhtd", inverse, features)
    return (features * projected).sum(-1)


_compiled_features = torch.compile(_features, dynamic=True)
_compiled_leverage = torch.compile(_leverage, dynamic=True)


@dataclass
class QuillScorer:
    """
    Ridge leverage of KV pairs under the query-induced product kernel.

    A pair (k, v) is mapped to phi(k, v) = sqrt(2 / F) cos(W L^T k + b) * (R v), where
    L L^T = gamma Sigma_q / d is the metric of the upcoming queries, W is Gaussian, b is
    uniform on [0, 2 pi) and R is Rademacher. The score of a pair is its ridge leverage
    phi^T (Phi^T Phi + lambda I)^{-1} phi. The bandwidth gamma of each head is set from
    its spread S_h = tr(Sigma_q Sigma_k) / d.
    """

    n_features: int = 256
    ridge: float = 0.05
    bandwidth_scale: float = 0.05
    min_bandwidth: float = 0.03
    max_bandwidth: float = 0.6
    n_sink: int = 32
    n_future_positions: int = 512
    epsilon: float = 1e-5
    compile: bool = False
    _bases: dict = field(default_factory=dict, init=False, repr=False)
    _rotations: dict = field(default_factory=dict, init=False, repr=False)

    def bases(self, layer_idx, seed, n_heads, key_dim, value_dim, dtype, device):
        key = (layer_idx, seed, n_heads, key_dim, value_dim, dtype, device)
        if key not in self._bases:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed * 100003 + layer_idx * 1009)
            key_basis = torch.randn(n_heads, self.n_features, key_dim, generator=generator)
            phase = torch.rand(n_heads, self.n_features, generator=generator) * (2 * math.pi)
            generator.manual_seed(seed * 100003 + layer_idx * 1009 + 501)
            value_basis = torch.randint(0, 2, (n_heads, self.n_features, value_dim), generator=generator) * 2.0 - 1
            self._bases[key] = tuple(t.to(device=device, dtype=dtype) for t in (key_basis, phase, value_basis))
        return self._bases[key]

    def average_rotation(self, rotary_emb, next_position: int, head_dim: int, device) -> torch.Tensor:
        """Mean RoPE rotation over the next `n_future_positions` positions."""
        key = (next_position, head_dim, device)
        if key not in self._rotations:
            if len(self._rotations) >= 32:
                self._rotations.pop(next(iter(self._rotations)))
            positions = torch.arange(next_position, next_position + self.n_future_positions, device=device)
            dummy = torch.zeros(1, 1, head_dim, device=device)
            cos, sin = rotary_emb(dummy, positions.unsqueeze(0))
            self._rotations[key] = _rope_rotations(cos[0], sin[0], head_dim).mean(dim=0)
        return self._rotations[key]

    def query_covariance(self, queries: torch.Tensor, rotation: torch.Tensor, n_kv_heads: int) -> torch.Tensor:
        """Covariance of pre-RoPE queries (b, h_q, t, d) under `rotation`, averaged over each GQA group."""
        bsz, n_heads, q_len, head_dim = queries.shape
        queries = (queries.float() @ rotation.T).view(bsz, n_kv_heads, n_heads // n_kv_heads, q_len, head_dim)
        queries = queries.mean(dim=2)
        queries = queries - queries.mean(dim=2, keepdim=True)
        return torch.einsum("bhtd,bhte->bhde", queries, queries) / max(q_len, 1)

    def spread(self, query_covariance: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """S_h = tr(Sigma_q Sigma_k) / d over the non-sink keys, shape (b, h)."""
        keys = keys[:, :, self.n_sink :].float()
        keys = keys - keys.mean(dim=2, keepdim=True)
        key_covariance = torch.einsum("bhtd,bhte->bhde", keys, keys) / max(keys.shape[2], 1)
        head_dim = keys.shape[-1]
        return torch.einsum("bhde,bhed->bh", query_covariance / head_dim, key_covariance).clamp_min(1e-9)

    def metric_root(self, query_covariance: torch.Tensor, spread: torch.Tensor) -> torch.Tensor:
        head_dim = query_covariance.shape[-1]
        bandwidth = (self.bandwidth_scale * spread).clamp(self.min_bandwidth, self.max_bandwidth)
        metric = query_covariance * bandwidth[..., None, None]
        diagonal_mean = torch.diagonal(metric, dim1=-2, dim2=-1).mean(-1)[..., None, None]
        identity = torch.eye(head_dim, device=metric.device, dtype=metric.dtype)
        metric = metric + diagonal_mean.clamp_min(1e-12) * self.epsilon * identity
        return _cholesky(metric / head_dim)

    def score(self, keys, values, query_covariance, spread, layer_idx: int, seed: int) -> torch.Tensor:
        """Scores (b, h, t) in the cache dtype; the first `n_sink` positions score above all others."""
        bsz, n_heads, k_len, head_dim = keys.shape
        active_keys = keys[:, :, self.n_sink :]
        active_values = values[:, :, self.n_sink :]
        scale = math.sqrt(2.0 / self.n_features)
        key_basis, phase, value_basis = self.bases(
            layer_idx, seed, n_heads, head_dim, values.shape[-1], keys.dtype, keys.device
        )
        identity = torch.eye(self.n_features, device=keys.device)

        with _tf32():
            metric_root = self.metric_root(query_covariance, spread)
            if self.compile:
                features = _compiled_features(
                    active_keys.to(torch.bfloat16),
                    active_values.to(torch.bfloat16),
                    metric_root.to(torch.bfloat16),
                    key_basis.to(torch.bfloat16),
                    phase.to(torch.bfloat16),
                    value_basis.to(torch.bfloat16),
                    scale,
                )
                gram = _gram_fp32(features)
                ridge = self.ridge * torch.diagonal(gram, dim1=-2, dim2=-1).sum(-1) / max(active_keys.shape[2], 1)
                inverse = torch.cholesky_inverse(_cholesky(gram + ridge[..., None, None] * identity))
                scores = _compiled_leverage(features, inverse.to(torch.bfloat16)).float()
            else:
                key_projection, value_projection = _project(
                    active_keys.float(),
                    active_values.float(),
                    metric_root,
                    key_basis.float(),
                    phase.float(),
                    value_basis.float(),
                )
                features = scale * torch.cos(key_projection) * value_projection
                if not torch.isfinite(features).all():
                    raise FloatingPointError("non-finite QUILL features")
                gram = _gram(features)
                ridge = self.ridge * features.pow(2).sum(dim=(-2, -1)) / max(active_keys.shape[2], 1)
                inverse = torch.cholesky_inverse(_cholesky(gram + ridge[..., None, None] * identity))
                scores = _leverage(features, inverse)

        scores = scores.to(values.dtype)
        if self.n_sink > 0 and k_len > self.n_sink:
            sink = scores.amax(dim=-1, keepdim=True) + 1
            scores = torch.cat([sink.expand(-1, -1, self.n_sink), scores], dim=-1)
        return scores
