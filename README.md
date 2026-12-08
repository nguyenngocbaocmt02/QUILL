# QUILL

Code for [QUILL: Query-Induced Readout Leverage for Long-Context Cache Eviction](https://arxiv.org/abs/2612.08713) (AAAI 2027).

QUILL is a KV cache eviction method for long-context inference. It keeps the key-value
pairs with the highest ridge leverage under a kernel induced by the upcoming queries, and
evicts while the prompt is read, so memory stays bounded during both prefill and decoding.

For every head, each pair (k, v) is mapped to random features

    phi(k, v) = sqrt(2 / F) cos(W L^T k + b) * (R v)

where L L^T = gamma Sigma_q / d is the covariance of the queries rotated to the next 512
positions, W is Gaussian, b is uniform on [0, 2 pi) and R is Rademacher. The score of a
pair is phi^T (Phi^T Phi + lambda I)^{-1} phi. The bandwidth gamma of each head follows
its spread S_h = tr(Sigma_q Sigma_k) / d, measured at the first eviction of the prompt.

QUILL is implemented on top of [KVPress](https://github.com/NVIDIA/kvpress).

## Installation

```bash
pip install -e .                       # uniform allocation
pip install -e ".[paged]" --no-build-isolation   # adaptive allocation (flash-attn)
pip install -e ".[eval]"               # evaluation script
```

## Usage

```python
from transformers import pipeline
from quill import QuillPress

pipe = pipeline(
    "quill-text-generation",
    model="meta-llama/Llama-3.1-8B-Instruct",
    device_map="auto",
    model_kwargs={"attn_implementation": "flash_attention_2", "dtype": "auto"},
)
press = QuillPress(compression_ratio=0.75)
answer = pipe(context, question=question, press=press)["answer"]
```

The context is prefilled in chunks of `compress_every` tokens with absolute position ids.
After each chunk, every layer evicts down to `(1 - compression_ratio)` times the prompt
length. Tokens after the last full chunk are kept until the next eviction, which happens
during decoding. Questions that share a context are answered from the same compressed cache.

With `compress_every=None`, the whole context is prefilled first and compressed once, and
the cache is left unchanged while answering. This is the setting of the KVPress benchmark,
where the same method is available as `QuillPress` and `AdaKVPress(QuillPress())`. The
uniform allocation selects the same tokens as `QuillPress`. The adaptive allocation draws
the random features of each head from its own seed, as in the paper, while
`AdaKVPress(QuillPress())` uses one draw per layer, so the two keep slightly different sets.

| Argument | Default | |
|---|---|---|
| `compression_ratio` | `0.0` | Fraction of the prompt removed; `0.75` keeps 25%. |
| `allocation` | `"adaptive"` | `"adaptive"`: heads of a layer share the budget, with at least `alpha_safeguard` of a uniform share per head, and evicted tokens are released from a paged cache. `"uniform"`: every head keeps the same number of tokens. |
| `compile` | `False` | Features and leverage in bf16 with `torch.compile`; the Gram matrix and the linear system stay in fp32. |
| `compress_every` | `2048` | New tokens between two evictions. `None` compresses once, after the prompt. |
| `alpha_safeguard` | `0.2` | Minimum share kept by each head (adaptive). |
| `scorer` | `QuillScorer()` | Feature dimension (256), ridge (0.05), sink tokens (32), future positions (512). |

The adaptive allocation needs flash-attn. The uniform allocation works with any attention
implementation supported by KVPress.

## Evaluation

```bash
python scripts/evaluate.py --model meta-llama/Llama-3.1-8B-Instruct \
    --dataset ruler --data_dir 4096 --compression_ratio 0.75
python scripts/evaluate.py --model Qwen/Qwen3-8B --dataset longbench --data_dir narrativeqa \
    --compression_ratio 0.5 --allocation uniform
python scripts/evaluate.py --model meta-llama/Llama-3.1-8B-Instruct \
    --dataset ruler --data_dir 4096 --compression_ratio 0.75 --compress_every none
```

The script follows the KVPress evaluation protocol and writes `predictions.csv` and
`metrics.json` to `--output_dir`. The paper runs enabled TF32 matmuls globally, which also
affects the RoPE angles computed by the model; pass `--tf32` to reproduce them exactly.

## Citation

```bibtex
@inproceedings{nguyen2027quill,
  title         = {{QUILL}: Query-Induced Readout Leverage for Long-Context Cache Eviction},
  author        = {Nguyen, Bao and Nguyen, Hieu Trung and Tsaras, Dimitris and She, Ruifeng and Ma, Wenao and Fu, Xiaojin},
  booktitle     = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year          = {2027},
  eprint        = {2612.08713},
  archivePrefix = {arXiv},
}
```

## License

Apache 2.0. See `NOTICE` for the code adapted from KVPress.
