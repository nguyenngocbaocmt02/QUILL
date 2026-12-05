# SPDX-License-Identifier: Apache-2.0

import contextlib
import logging

import torch
from kvpress import KVPressTextGenerationPipeline
from transformers import AutoModelForCausalLM, DynamicCache
from transformers.pipelines import PIPELINE_REGISTRY

from quill.press import QuillPress

logger = logging.getLogger(__name__)


class QuillPipeline(KVPressTextGenerationPipeline):
    """
    KVPress text generation with streaming prefill for QuillPress.

    The context is prefilled in chunks of `press.compress_every` tokens with absolute
    position ids, so QUILL evicts while the prompt is read. With `compress_every=None` the
    context is prefilled at once, compressed once, and the cache is not compressed further
    while answering. Questions that share a context all start from the same compressed
    cache. Other presses fall back to the KVPress pipeline.
    """

    def _forward(self, input_tensors, max_new_tokens=50, press=None, cache=None, **kwargs):
        if not isinstance(press, QuillPress):
            return super()._forward(input_tensors, max_new_tokens=max_new_tokens, press=press, cache=cache, **kwargs)

        context_ids = input_tensors["context_ids"].to(self.model.device)
        questions = input_tensors["questions_ids"]
        context_length = context_ids.shape[1]
        press.reset(context_length)
        adaptive = press.allocation == "adaptive"
        if adaptive:
            from quill.paged import paged_attention

            cache = press.paged_cache(self.model)
            attention = paged_attention(self.model)
        else:
            cache = DynamicCache()
            attention = contextlib.nullcontext()

        with press(self.model), attention:
            for start in range(0, context_length, press.chunk_size):
                chunk = context_ids[:, start : start + press.chunk_size]
                position_ids = torch.arange(start, start + chunk.shape[1], device=chunk.device).unsqueeze(0)
                self.model.model(input_ids=chunk, past_key_values=cache, position_ids=position_ids)

            one_shot = press.compress_every is None
            shared_context = len(questions) > 1
            press.paused = one_shot or shared_context
            longest = max(q.shape[1] for q in questions) + max_new_tokens
            if shared_context and not one_shot and longest >= press.compress_every:
                logger.warning("Compression is paused while answering questions that share a context.")
            snapshot = cache.snapshot() if adaptive and shared_context else None

            answers = []
            for question_ids in questions:
                lengths = [cache.get_seq_length(i) for i in range(len(cache))] if not adaptive else None
                answers.append(
                    self.generate_answer(
                        question_ids=question_ids.to(self.model.device),
                        cache=cache,
                        context_length=context_length,
                        max_new_tokens=max_new_tokens,
                    )
                )
                if adaptive and shared_context:
                    cache.restore(snapshot)
                elif not adaptive:
                    self._remove_answer_from_cache(cache, lengths)
        return answers


PIPELINE_REGISTRY.register_pipeline(
    "quill-text-generation",
    pipeline_class=QuillPipeline,
    pt_model=AutoModelForCausalLM,
)
