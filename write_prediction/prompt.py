"""Pack context into a DQA prompt, split sentences, and select under a token budget."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import torch

EPS = 1e-12
SHORT_SPAN = "Answer with only the shortest answer span."


@dataclass
class Sentence:
    sid: int
    title: str
    sent_index: int
    text: str
    char_start: int
    char_end: int
    is_gold: bool = False
    token_ids: list[int] = field(default_factory=list)

    @property
    def n_tokens(self) -> int:
        return len(self.token_ids)


@dataclass
class PackedExample:
    example_id: str
    text: str
    question: str
    answer: str
    sentences: list[Sentence]
    question_char: tuple[int, int]
    answer_prompt_char: tuple[int, int]
    context_char_end: int
    sink_token: int = -1
    question_tokens: list[int] = field(default_factory=list)
    answer_prompt_tokens: list[int] = field(default_factory=list)
    layout: str = "dqa"
    prefix_question_char: tuple[int, int] = (-1, -1)
    document_char: tuple[int, int] = (0, 0)
    prefix_question_tokens: list[int] = field(default_factory=list)

    @property
    def selectable_sids(self) -> list[int]:
        return [s.sid for s in self.sentences if s.token_ids]


def _sync_sentence(sentences: list[str], text: str) -> list[str]:
    """Restore original spans, including trailing punctuation (Sentinel)."""
    if not sentences:
        return []
    seen = 0
    n = len(sentences)
    out: list[str] = []
    for i, sent in enumerate(sentences):
        if not sent.strip():
            continue
        if i == n - 1:
            rest = text[seen:]
            if rest.strip():
                out.append(rest)
            break
        nxt = sentences[i + 1] if i + 1 < n else ""
        if not nxt:
            rest = text[seen:]
            if rest.strip():
                out.append(rest)
            break
        needle = nxt[: min(10, len(nxt))]
        start = text.find(needle, seen + len(sent.strip()))
        if start > seen:
            span = text[seen:start]
            if span.strip():
                out.append(span)
            seen = start
        else:
            rest = text[seen:]
            if rest.strip():
                out.append(rest)
            break
    return out


def _count_words_multilingual(text: str) -> int:
    text = text.strip()
    if not text:
        return 0
    has_zh = any("\u4e00" <= ch <= "\u9fff" for ch in text)
    if has_zh:
        n_zh = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        n_en = len([w for w in text.split() if any(ch.isalpha() for ch in w)])
        return n_zh + n_en
    return len([w for w in text.split() if any(ch.isalpha() for ch in w)])


def _split_chinese_simple(text: str, min_word_length: int = 1) -> list[str]:
    """Sentinel fast Chinese split: 。？！； and newlines, then drop stubs."""
    raw = re.split(r"[。？！；\n]+", text)
    sents = [s.strip() for s in raw if s.strip()]
    if not sents:
        return [text] if text.strip() else []
    out: list[str] = []
    for sent in _sync_sentence(sents, text):
        cleaned = sent.strip()
        if not cleaned:
            continue
        if _count_words_multilingual(cleaned) < min_word_length:
            continue
        out.append(sent)
    return out


def split_sentences(text: str, context_type: str | None = None) -> list[str]:
    original = str(text or "")
    if not original.strip():
        return []
    ctx = (context_type or "").strip().lower()
    has_zh = any("\u4e00" <= ch <= "\u9fff" for ch in original)
    if ctx == "code":
        return [p.strip() for p in original.strip().split("\n") if p.strip()]
    if ctx == "chinese" or has_zh:
        return _split_chinese_simple(original)
    text = original.strip()
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def join_sentences(sentences: Iterable[str], indices: list[int]) -> str:
    sents = list(sentences)
    kept = [sents[i] for i in sorted(indices)]
    if any("新闻内容：" in s for s in sents):
        return "\n\n".join(kept)
    if any("\u4e00" <= ch <= "\u9fff" for s in kept for ch in s):
        return "".join(kept)
    return " ".join(kept)


def pack_context(
    context: str,
    question: str,
    *,
    instruction: str = SHORT_SPAN,
    context_type: str | None = None,
    title: str = "context",
) -> PackedExample:
    sents = split_sentences(context, context_type=context_type)
    if not sents:
        sents = [context] if context else [""]
    sentences = [
        Sentence(
            sid=i,
            title=title,
            sent_index=i,
            text=s,
            char_start=-1,
            char_end=-1,
        )
        for i, s in enumerate(sents)
    ]
    raw = {
        "_id": "",
        "question": question,
        "answer": "",
        "context": [(title, sents)],
        "supporting_facts": [],
    }
    packed = pack_hotpot_example(raw, layout="dqa")
    return apply_instruction(packed, instruction=instruction or "")


def pack_hotpot_example(
    example: Mapping[str, Any],
    question: str | None = None,
    include_question: bool = True,
    sink_prompt: str = "Answer:",
    layout: str = "dqa",
) -> PackedExample:
    question = str(question).strip() if question is not None else str(example.get("question", "")).strip()
    answer = str(example.get("answer", "")).strip()
    parts: list[str] = []
    sentences: list[Sentence] = []
    sid = 0
    raw_ctx = example.get("context") or []
    docs: list[tuple[str, list[str]]] = []
    if isinstance(raw_ctx, Mapping):
        titles = raw_ctx.get("title") or []
        groups = raw_ctx.get("sentences") or []
        docs = [(str(t), [str(s) for s in g]) for t, g in zip(titles, groups)]
    else:
        for title, sent_texts in raw_ctx:
            docs.append((str(title), [str(s) for s in sent_texts]))
    for doc_i, (title, sent_texts) in enumerate(docs, start=1):
        if parts:
            parts.append("")
        parts.append(f"Document {doc_i}: {title}")
        for sent_index, sent in enumerate(sent_texts):
            if not sent:
                continue
            sentences.append(
                Sentence(
                    sid=sid,
                    title=title,
                    sent_index=sent_index,
                    text=sent,
                    char_start=-1,
                    char_end=-1,
                )
            )
            sid += 1
            parts.append(sent)
    context_block = "\n".join(parts)
    a_line = sink_prompt or "Answer:"
    q_line = f"Question: {question}"
    if include_question:
        text = f"{context_block}\n\n{q_line}\n{a_line}"
        last_q = text.rfind(q_line)
        question_char = (last_q, last_q + len(q_line))
    else:
        text = f"{context_block}\n\n{a_line}"
        question_char = (-1, -1)
    doc_start = text.find(context_block)
    document_char = (doc_start, doc_start + len(context_block)) if doc_start >= 0 else (0, 0)
    a_start = text.rfind(a_line)
    cursor = 0
    for sent in sentences:
        pos = text.find(sent.text, cursor)
        if pos < 0:
            pos = text.find(sent.text)
        sent.char_start = pos
        sent.char_end = pos + len(sent.text)
        cursor = sent.char_end
    return PackedExample(
        example_id=str(example.get("_id", example.get("id", "")) or ""),
        text=text,
        question=question,
        answer=answer,
        sentences=sentences,
        question_char=question_char,
        answer_prompt_char=(a_start, a_start + len(a_line)),
        context_char_end=document_char[1],
        layout=layout,
        document_char=document_char,
    )


def apply_instruction(packed: PackedExample, instruction: str = SHORT_SPAN) -> PackedExample:
    sids = [s.sid for s in packed.sentences]
    text = reconstruct_prompt(packed, sids, instruction=instruction)
    cursor = 0
    for sent in packed.sentences:
        pos = text.find(sent.text, cursor)
        if pos < 0:
            pos = text.find(sent.text)
        sent.char_start = pos
        sent.char_end = pos + len(sent.text) if pos >= 0 else -1
        if pos >= 0:
            cursor = sent.char_end
    q_line = f"Question: {packed.question}"
    last_q = text.rfind(q_line)
    packed.question_char = (last_q, last_q + len(q_line)) if last_q >= 0 else (-1, -1)
    a_line = "Answer:"
    a_start = text.rfind(a_line)
    packed.answer_prompt_char = (a_start, a_start + len(a_line)) if a_start >= 0 else (-1, -1)
    starts = [s.char_start for s in packed.sentences if s.char_start >= 0]
    ends = [s.char_end for s in packed.sentences if s.char_end >= 0]
    packed.document_char = (min(starts), max(ends)) if starts else (0, 0)
    packed.context_char_end = packed.document_char[1]
    packed.text = text
    packed.sink_token = -1
    return packed


def reconstruct_prompt(
    packed: PackedExample,
    selected_sids: Sequence[int],
    instruction: str | None = None,
) -> str:
    keep = set(int(s) for s in selected_sids)
    by_title: list[tuple[str, list[Sentence]]] = []
    current_title = None
    bucket: list[Sentence] = []
    for sent in packed.sentences:
        if sent.title != current_title:
            if current_title is not None:
                by_title.append((current_title, bucket))
            current_title = sent.title
            bucket = []
        if sent.sid in keep:
            bucket.append(sent)
    if current_title is not None:
        by_title.append((current_title, bucket))
    parts: list[str] = []
    doc_i = 0
    for title, sents in by_title:
        if not sents:
            continue
        doc_i += 1
        if parts:
            parts.append("")
        parts.append(f"Document {doc_i}: {title}")
        parts.extend(s.text for s in sents)
    context_block = "\n".join(parts)
    q_line = f"Question: {packed.question}"
    if instruction:
        return f"{context_block}\n\n{instruction}\n{q_line}\nAnswer:"
    return f"{context_block}\n\n{q_line}\nAnswer:"


def apply_chat_template(tokenizer, prompt: str) -> str:
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply) or not getattr(tokenizer, "chat_template", None):
        return prompt
    return apply(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def shift_packed_chars(packed: PackedExample, delta: int) -> PackedExample:
    if delta == 0:
        return packed

    def shift_pair(pair: tuple[int, int]) -> tuple[int, int]:
        a, b = pair
        if a < 0:
            return pair
        return (a + delta, b + delta)

    packed.question_char = shift_pair(packed.question_char)
    packed.answer_prompt_char = shift_pair(packed.answer_prompt_char)
    packed.document_char = shift_pair(packed.document_char)
    packed.prefix_question_char = shift_pair(packed.prefix_question_char)
    packed.context_char_end = packed.document_char[1]
    for sent in packed.sentences:
        if sent.char_start >= 0:
            sent.char_start += delta
            sent.char_end += delta
    return packed


def wrap_chat(tokenizer, packed: PackedExample) -> PackedExample | None:
    prompt = packed.text
    wrapped = apply_chat_template(tokenizer, prompt)
    if wrapped == prompt:
        return packed
    idx = wrapped.find(prompt)
    if idx < 0:
        return None
    packed.text = wrapped
    return shift_packed_chars(packed, idx)


def assign_token_spans(packed: PackedExample, offsets: Sequence[tuple[int, int]]) -> PackedExample:
    for sent in packed.sentences:
        sent.token_ids = []
    packed.question_tokens = []
    packed.answer_prompt_tokens = []
    packed.prefix_question_tokens = []
    q0, q1 = packed.question_char
    pq0, pq1 = packed.prefix_question_char
    d0, d1 = packed.document_char
    a0, a1 = packed.answer_prompt_char
    ordered = [
        sent
        for sent in packed.sentences
        if sent.char_start >= 0 and sent.char_end > sent.char_start
    ]
    ordered.sort(key=lambda s: s.char_start)
    j = 0
    n_ord = len(ordered)
    for tok_i, (start, end) in enumerate(offsets):
        if start == end:
            continue
        if a1 > a0 and start >= a0 and start < a1:
            packed.answer_prompt_tokens.append(tok_i)
            continue
        if q1 > q0 and start >= q0 and start < q1:
            packed.question_tokens.append(tok_i)
            continue
        if pq1 > pq0 and (pq0, pq1) != (q0, q1) and start >= pq0 and start < pq1:
            packed.prefix_question_tokens.append(tok_i)
            continue
        if d1 > d0 and (start < d0 or start >= d1):
            continue
        while j < n_ord and ordered[j].char_end <= start:
            j += 1
        if j < n_ord:
            sent = ordered[j]
            if start >= sent.char_start and start < sent.char_end:
                sent.token_ids.append(tok_i)
    return packed


def encode_packed(tokenizer, packed: PackedExample, *, use_chat: bool = True):
    work = packed
    if use_chat:
        wrapped = wrap_chat(tokenizer, packed)
        if wrapped is None:
            return None
        work = wrapped
    encoded = tokenizer(
        work.text,
        return_offsets_mapping=True,
        add_special_tokens=not use_chat,
        return_tensors=None,
    )
    ids = encoded["input_ids"]
    if len(ids) < 8:
        return None
    assign_token_spans(work, encoded["offset_mapping"])
    # Receiver is the last token of the assembled (chat-wrapped) prompt.
    # That is not the colon of the user-side "Answer:" span; those tokens
    # stay in answer_prompt_tokens for span bookkeeping only.
    work.sink_token = len(ids) - 1
    if not work.selectable_sids:
        return None
    return torch.tensor([ids], dtype=torch.long), work


def l1_normalize(scores: Sequence[float]) -> list[float]:
    vals = [max(float(x), 0.0) for x in scores]
    z = float(sum(vals)) + EPS
    return [v / z for v in vals]


def select_by_score(
    scores: Sequence[float],
    token_lengths: Sequence[int],
    budget: int,
    selectable: Sequence[int],
) -> list[int]:
    ranked = sorted(selectable, key=lambda sid: (scores[sid], -sid), reverse=True)
    chosen: list[int] = []
    used = 0
    for sid in ranked:
        cost = int(token_lengths[sid])
        if cost <= 0:
            continue
        if used + cost <= budget:
            chosen.append(sid)
            used += cost
    return sorted(chosen)


def token_lens(tokenizer, texts: Sequence[str]) -> list[int]:
    strs = [str(t) for t in texts]
    if not strs:
        return []
    try:
        enc = tokenizer(strs, add_special_tokens=False, padding=False)
        ids = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
        return [len(x) for x in ids]
    except TypeError:
        return [len(tokenizer.encode(t, add_special_tokens=False)) for t in strs]


def trim_to_budget(text: str, tokenizer, budget: int) -> tuple[str, int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= budget:
        return text, len(ids)
    clipped = tokenizer.decode(ids[: max(1, int(budget))], skip_special_tokens=True)
    n = len(tokenizer.encode(clipped, add_special_tokens=False))
    while n > budget and clipped:
        clipped = clipped[:-1]
        n = len(tokenizer.encode(clipped, add_special_tokens=False))
    return clipped, n


def select_under_budget(
    scores: Sequence[float],
    sentences: Sequence[str],
    lengths: Sequence[int],
    budget: int,
    tokenizer,
) -> tuple[list[int], str, int]:
    selectable = [i for i, n in enumerate(lengths) if int(n) > 0]
    selected = select_by_score(scores, lengths, budget, selectable)
    if not selected:
        order = sorted(
            selectable or range(len(sentences)),
            key=lambda i: (float(scores[i]), -i),
            reverse=True,
        )
        selected = [order[0]] if order else [0]
    text = join_sentences(sentences, selected)
    n = len(tokenizer.encode(text, add_special_tokens=False))
    while n > budget and len(selected) > 1:
        worst = min(selected, key=lambda i: (float(scores[i]), -i))
        selected = sorted(s for s in selected if s != worst)
        text = join_sentences(sentences, selected)
        n = len(tokenizer.encode(text, add_special_tokens=False))
    if n > budget:
        text, n = trim_to_budget(text, tokenizer, budget)
    return selected, text, n
