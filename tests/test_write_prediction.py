from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from write_prediction.kernels import apply_accelerations, probe_kernels
from write_prediction.patch import prefill_can_drop_causal_mask
from write_prediction.prompt import (
    encode_packed,
    join_sentences,
    l1_normalize,
    pack_context,
    select_by_score,
    split_sentences,
)
from write_prediction.score import kv_head_index, score_dla, scatter_tokens
from write_prediction.prompt import PackedExample, Sentence


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Hello world. How are you? Fine!", ["Hello world.", "How are you?", "Fine!"]),
        ("Dr. Li paid 3.50. Next!No space? Yes.", ["Dr.", "Li paid 3.50.", "Next!No space?", "Yes."]),
        ("甲。乙！丙？丁；戊…末尾", ["甲。", "乙！", "丙？", "丁；", "戊…末尾"]),
        ("A. B 中文\n下一行。结束", ["A. B 中文\n", "下一行。", "结束"]),
        ("甲？！\n\n乙；丙", ["甲？！\n\n", "乙；", "丙"]),
        ("甲。123；乙。", ["甲。", "乙。"]),
        (" \n ", []),
    ],
)
def test_sentence_boundaries(text, expected):
    assert split_sentences(text) == expected


def test_explicit_split_modes():
    assert split_sentences("A. B 中文。结束", "english") == ["A. B 中文。", "结束"]
    assert split_sentences("A。B！", "chinese") == ["A。", "B！"]
    assert split_sentences("a.b()\n\nc()", "code") == ["a.b()", "c()"]


def test_join_sentences_preserves_source_order_and_spacing():
    text = "甲。\n乙…丙！丁"
    sentences = split_sentences(text)
    assert join_sentences(sentences, [2, 0, 1]) == text
    assert join_sentences(sentences, [2, 1]) == "乙…丙！丁"
    assert join_sentences(["One.", "Two."], [1, 0]) == "One. Two."
    assert join_sentences(["新闻内容：甲。", "乙。"], [0, 1]) == "新闻内容：甲。\n\n乙。"


def test_packed_sentences_keep_punctuation_and_offsets():
    packed = pack_context("甲。乙？甲。", "什么？")
    assert [s.text for s in packed.sentences] == ["甲。", "乙？", "甲。"]
    for sent in packed.sentences:
        assert packed.text[sent.char_start:sent.char_end] == sent.text


def test_l1_normalize_and_select():
    scores = l1_normalize([2.0, 0.0, 2.0])
    assert pytest.approx(scores[0] + scores[2]) == 1.0
    kept = select_by_score([0.1, 0.9, 0.2], [4, 4, 4], budget=6, selectable=[0, 1, 2])
    assert kept == [1]


def test_prefill_drops_unpadded_mask():
    ones = torch.ones(1, 16)
    assert prefill_can_drop_causal_mask(None, 16, None, None, None)
    assert prefill_can_drop_causal_mask(ones, 16, None, None, None)
    zeros = ones.clone()
    zeros[0, -1] = 0
    assert not prefill_can_drop_causal_mask(zeros, 16, None, None, None)
    assert not prefill_can_drop_causal_mask(ones, 16, object(), None, None)


def test_kv_head_index_gqa():
    mapping = kv_head_index(8, 2)
    assert mapping.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


def test_as_kv_values_layouts():
    from write_prediction.score import as_kv_values

    kv, t, d = 2, 5, 4
    stacked = torch.arange(kv * t * d).reshape(kv, t, d).float()
    got = as_kv_values(stacked, kv, d)
    assert got.shape == (kv, t, d)
    flat = stacked.transpose(0, 1).reshape(t, kv * d)
    got2 = as_kv_values(flat, kv, d)
    assert got2.shape == (kv, t, d)
    assert torch.equal(got, got2)


def test_scatter_and_score_dla():
    packed = PackedExample(
        example_id="x",
        text="ab",
        question="q",
        answer="",
        sentences=[
            Sentence(0, "c", 0, "a", 0, 1, token_ids=[0, 1]),
            Sentence(1, "c", 1, "b", 1, 2, token_ids=[2]),
        ],
        question_char=(-1, -1),
        answer_prompt_char=(-1, -1),
        context_char_end=2,
    )
    src = torch.zeros(2, 3, 4)
    src[:, 0] = 1.0
    src[:, 2] = 2.0
    sent = scatter_tokens(src, [0, 1, 2], [0, 0, 1], 2)
    assert sent.shape == (2, 2, 4)
    direction = torch.ones(4)
    scores = score_dla([sent], packed, direction)
    assert len(scores) == 2
    assert scores[1] > 0


def test_flashqla_wrapper_drops_use_cache():
    from write_prediction.kernels import wrap_flashqla_chunk

    seen: dict = {}

    def fn(q, k, v, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, cu_seqlens=None):
        seen["args"] = (q, k, v, g, beta)
        seen["initial_state"] = initial_state
        seen["use_qk_l2norm_in_kernel"] = use_qk_l2norm_in_kernel
        return ("ok", None)

    wrapped = wrap_flashqla_chunk(fn)
    out, state = wrapped(
        1,
        2,
        3,
        g=4,
        beta=5,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=None,
        use_cache=False,
        chunk_size=64,
    )
    assert out == "ok"
    assert state is None
    assert seen["args"] == (1, 2, 3, 4, 5)
    assert seen["use_qk_l2norm_in_kernel"] is True


def test_probe_kernels_never_raises():
    status = probe_kernels()
    d = status.as_dict()
    assert d["flash_causal_prefill"] is True
    assert "flash_qla" in d
    applied = apply_accelerations()
    assert applied.flash_causal_prefill is True


def test_cli_check_kernels():
    from write_prediction.__main__ import main

    assert main(["check-kernels"]) == 0


class _CharTok:
    eos_token = "</s>"
    pad_token = "</s>"
    pad_token_id = 0
    chat_template = None

    def encode(self, text, add_special_tokens=False):
        return [(ord(c) % 120) + 1 for c in str(text)]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(max(32, int(i))) for i in ids)

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False, return_tensors=None, padding=False):
        if isinstance(text, list):
            return {"input_ids": [self.encode(t) for t in text]}
        ids = self.encode(text)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(ids))]
        return out


class _ChatTok(_CharTok):
    chat_template = "<unused>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        body = messages[0]["content"]
        wrapped = f"<s>\n{body}</s>"
        if add_generation_prompt:
            wrapped += "\n<s>assistant\n"
        return wrapped


def test_tiny_qwen2_forward():
    pytest.importorskip("transformers")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from write_prediction.capture import capture_last_row, extract_weights
    from write_prediction.compressor import Compressor
    from write_prediction.prompt import encode_packed, pack_context
    from write_prediction.score import single_scores, step_scores_selflogp

    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_dropout=0.0,
        use_sliding_window=False,
        sliding_window=None,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    if hasattr(model, "config"):
        model.config._attn_implementation = "sdpa"
        model.config.use_cache = False
    weights = extract_weights(model)
    tok = _CharTok()
    context = "Alpha is a cat. Beta is a dog living in Houston. Gamma is a bird."
    question = "Where does Beta live?"
    packed = pack_context(context, question, context_type="english")
    encoded = encode_packed(tok, packed, use_chat=False)
    assert encoded is not None
    ids, packed = encoded
    assert ids.shape[1] >= 8
    sink = int(packed.sink_token)
    assert sink == int(ids.shape[1] - 1)
    state = capture_last_row(
        model,
        ids,
        weights,
        receivers=[sink],
        output_hidden_states=False,
        packed=packed,
        reduce_messages=True,
    )
    raw = step_scores_selflogp(model, state, weights, packed, sink)
    scores = single_scores([raw])
    assert len(scores) == len(packed.sentences)
    assert pytest.approx(sum(scores), abs=1e-5) == 1.0

    # A legacy length setting must never cut off the question or answer prompt.
    compressor = Compressor(tok, model, weights, device="cpu", max_seq_len=8)
    full_scores, _, full = compressor.score_sentences(context, question, use_chat=False)
    assert full.sink_token == sink
    assert full.question_tokens and full.question_tokens[-1] < full.sink_token
    assert full_scores == pytest.approx(scores)
    out = compressor.compress(context, question, budget=20, context_type="english", use_chat=False)
    assert out.text
    assert out.n_tokens <= 20 or out.scored
    assert json.dumps(out.kept_indices)


def test_sink_is_last_chat_prompt_token_not_answer_colon():
    tok = _ChatTok()
    packed = pack_context(
        "Alpha is a cat. Beta lives in Houston.",
        "Where does Beta live?",
        context_type="english",
    )
    encoded = encode_packed(tok, packed, use_chat=True)
    assert encoded is not None
    ids, packed = encoded
    last = int(ids.shape[1] - 1)
    assert packed.sink_token == last
    assert packed.text.endswith("<s>assistant\n")
    assert packed.answer_prompt_tokens
    colon = packed.answer_prompt_tokens[-1]
    assert colon < last
    assert packed.text[packed.answer_prompt_char[0] : packed.answer_prompt_char[1]] == "Answer:"
