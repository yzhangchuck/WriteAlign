"""Public Write Prediction compressor: sentence-level context compression."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from write_prediction.capture import capture_last_row, load_model, model_dtype
from write_prediction.kernels import KernelStatus, apply_accelerations, probe_kernels
from write_prediction.prompt import (
    SHORT_SPAN,
    encode_packed,
    pack_context,
    select_under_budget,
    token_lens,
)
from write_prediction.score import single_scores, step_scores_selflogp


@dataclass
class CompressResult:
    text: str
    scores: list[float]
    kept_indices: list[int]
    n_tokens: int
    original_n_tokens: int
    scored: bool
    compression_ms: float
    extra: dict[str, Any] = field(default_factory=dict)


class Compressor:
    """Write Prediction sentence compressor.

    Frozen operator: all heads, Answer-sink last prompt token, SelfLogP-Use,
    L1-normalized sentence scores, greedy pack under a reader-tokenizer budget.

    Accelerations applied on load:
      * Qwen2.5 / Llama: FLASH_CAUSAL_PREFILL (PyTorch SDPA flash)
      * Qwen3.5: FlashQLA GDN + causal_conv1d when those packages are installed
    """

    def __init__(
        self,
        tokenizer,
        model,
        weights,
        *,
        device: str = "cpu",
        kernels: KernelStatus | None = None,
        max_seq_len: int = 32768,
        instruction: str = SHORT_SPAN,
    ):
        self.tokenizer = tokenizer
        self.model = model
        self.weights = weights
        self.device = device
        self.kernels = kernels or probe_kernels()
        # Retained for API compatibility. Scoring always uses the full prompt.
        self.max_seq_len = int(max_seq_len)
        self.instruction = instruction
        if hasattr(model, "config"):
            model.config.use_cache = False

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        device: str | None = None,
        dtype: str = "auto",
        attn_implementation: str = "sdpa",
        max_seq_len: int = 32768,
        instruction: str = SHORT_SPAN,
        accelerate: bool = True,
    ) -> "Compressor":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        kernels = apply_accelerations() if accelerate else probe_kernels()
        tok, model, weights = load_model(
            model_name, device, model_dtype(device, dtype), attn_implementation
        )
        return cls(
            tok,
            model,
            weights,
            device=device,
            kernels=kernels,
            max_seq_len=max_seq_len,
            instruction=instruction,
        )

    def score_sentences(
        self,
        context: str,
        question: str,
        *,
        context_type: str | None = None,
        use_chat: bool = True,
    ) -> tuple[list[float], list[str], Any]:
        packed = pack_context(
            context,
            question,
            instruction=self.instruction,
            context_type=context_type,
        )
        encoded = encode_packed(self.tokenizer, packed, use_chat=use_chat)
        if encoded is None:
            sents = [s.text for s in packed.sentences]
            return [0.0] * len(sents), sents, packed
        ids, packed = encoded
        ids = ids.to(self.device)
        sink = int(ids.shape[1] - 1)
        packed.sink_token = sink
        state = capture_last_row(
            self.model,
            ids,
            self.weights,
            receivers=[sink],
            output_hidden_states=False,
            packed=packed,
            reduce_messages=True,
        )
        try:
            raw = step_scores_selflogp(
                self.model, state, self.weights, packed, sink
            )
        finally:
            del state
        scores = single_scores([raw])
        return scores, [s.text for s in packed.sentences], packed

    def compress(
        self,
        context: str,
        question: str,
        *,
        budget: int = 1500,
        budget_tokenizer=None,
        context_type: str | None = None,
        use_chat: bool = True,
    ) -> CompressResult:
        """Compress ``context`` to ``budget`` tokens of ``budget_tokenizer``.

        ``budget_tokenizer`` defaults to the compressor tokenizer. LongBench
        numbers in the paper count budget with Qwen2.5-7B-Instruct.
        """
        budget_tok = budget_tokenizer or self.tokenizer
        t0 = time.perf_counter()
        packed = pack_context(
            context,
            question,
            instruction=self.instruction,
            context_type=context_type,
        )
        sentences = [s.text for s in packed.sentences]
        lengths = token_lens(budget_tok, sentences)
        total = int(sum(lengths))
        if total <= int(budget) and sentences:
            ms = (time.perf_counter() - t0) * 1000.0
            text = " ".join(sentences)
            return CompressResult(
                text=text,
                scores=[0.0] * len(sentences),
                kept_indices=list(range(len(sentences))),
                n_tokens=total,
                original_n_tokens=total,
                scored=False,
                compression_ms=ms,
                extra={"bypass": True},
            )
        scores, sentences, packed = self.score_sentences(
            context, question, context_type=context_type, use_chat=use_chat
        )
        lengths = token_lens(budget_tok, sentences)
        selected, text, n = select_under_budget(
            scores, sentences, lengths, int(budget), budget_tok
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return CompressResult(
            text=text,
            scores=scores,
            kept_indices=selected,
            n_tokens=n,
            original_n_tokens=int(sum(lengths)),
            scored=True,
            compression_ms=ms,
            extra={"bypass": False, "prompt_len": None},
        )
