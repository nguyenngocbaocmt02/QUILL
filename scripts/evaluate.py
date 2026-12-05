# SPDX-License-Identifier: Apache-2.0
"""
Evaluate QuillPress on RULER or LongBench with the KVPress protocol.

    python scripts/evaluate.py --model meta-llama/Llama-3.1-8B-Instruct --dataset ruler --data_dir 4096 \
        --compression_ratio 0.75

Questions that share a context are answered from the same compressed cache. Predictions and
metrics are written to `--output_dir`.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quill import QuillPress  # noqa: E402

DATASETS = {"ruler": "simonjegou/ruler", "longbench": "Xnhyacinth/LongBench"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="ruler", help="ruler, longbench, or a local dataset directory")
    parser.add_argument("--data_dir", default="4096", help="RULER context length or LongBench task")
    parser.add_argument("--metric", choices=["ruler", "longbench"], default=None)
    parser.add_argument("--compression_ratio", type=float, default=0.75)
    parser.add_argument("--allocation", choices=["adaptive", "uniform"], default="adaptive")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--compress_every",
        type=lambda value: None if value.lower() == "none" else int(value),
        default=2048,
        help="tokens between two evictions during prefill; 'none' compresses once after the prompt",
    )
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--samples_per_task", type=int, default=None)
    parser.add_argument("--max_context_length", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tf32", action="store_true", help="enable TF32 matmuls globally, as in the paper runs")
    parser.add_argument("--output_dir", default="results")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data(args):
    df = load_dataset(DATASETS.get(args.dataset, args.dataset), data_dir=args.data_dir, split="test").to_pandas()
    if args.fraction < 1.0:
        df = df.sample(frac=args.fraction, random_state=args.seed)
    if args.samples_per_task is not None:
        df = df.groupby("task", group_keys=False).head(args.samples_per_task)
    return df


def compute_metrics(df, metric):
    if metric == "ruler":
        from evaluation.ruler_metrics import calculate_metrics

        return calculate_metrics(df)
    from evaluation.longbench_metrics import calculate_metrics

    return {task: calculate_metrics(group) for task, group in df.groupby("task")}


@torch.inference_mode()
def main():
    args = parse_args()
    set_seed(args.seed)
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    metric = args.metric or ("longbench" if "longbench" in args.dataset.lower() else "ruler")

    generator = pipeline(
        "quill-text-generation",
        model=args.model,
        device_map="auto",
        model_kwargs={"attn_implementation": "flash_attention_2", "dtype": "auto"},
    )
    press = QuillPress(
        compression_ratio=args.compression_ratio,
        allocation=args.allocation,
        compile=args.compile,
        compress_every=args.compress_every,
    )
    df = load_data(args)

    df["predicted_answer"] = None
    for context, group in tqdm(df.groupby("context"), total=df["context"].nunique()):
        output = generator(
            context,
            questions=group["question"].tolist(),
            answer_prefix=group["answer_prefix"].iloc[0],
            press=press,
            max_new_tokens=args.max_new_tokens or int(group["max_new_tokens"].iloc[0]),
            max_context_length=args.max_context_length,
        )
        df.loc[group.index, "predicted_answer"] = output["answers"]
        torch.cuda.empty_cache()

    mode = "oneshot" if args.compress_every is None else f"chunk{args.compress_every}"
    parts = [Path(args.dataset).name, args.data_dir, Path(args.model).name, args.allocation, mode]
    name = "_".join([*parts, str(args.compression_ratio)])
    output_dir = Path(args.output_dir) / name
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "predictions.csv", index=False)
    metrics = compute_metrics(df.copy(), metric)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
