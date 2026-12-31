"""SelfLogP-Use sentence scores from last-row residual writes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor
from torch.nn import Module

from write_prediction.prompt import PackedExample, l1_normalize

EPS = 1e-12


@dataclass
class Weights:
    wo: list[Tensor]
    bias: list[Tensor | None]
    kv_of_head: Tensor
    num_heads: int
    num_kv_heads: int
    head_dim: int


@dataclass
class State:
    attns: list[Tensor]
    values: list[Tensor]
    attn_outputs: list[Tensor]
    hidden_states: list[Tensor]
    logits: Tensor
    input_ids: Tensor
    selected_row_match_abs: float = 0.0
    receivers: tuple[int, ...] | None = None
    gates: list | None = None
    messages: list | None = None


def kv_head_index(num_query_heads: int, num_kv_heads: int) -> Tensor:
    if num_query_heads % num_kv_heads != 0:
        raise ValueError(f"GQA mismatch: {num_query_heads} q-heads, {num_kv_heads} kv-heads")
    group = num_query_heads // num_kv_heads
    return torch.arange(num_query_heads) // group


def packed_sentence_index(packed: PackedExample) -> tuple[list[int], list[int]]:
    cached = getattr(packed, "_tok_index", None)
    if cached is not None:
        return cached
    tok_ids: list[int] = []
    tok_sids: list[int] = []
    for sent in packed.sentences:
        sid = int(sent.sid)
        ids = [int(tid) for tid in sent.token_ids]
        tok_ids.extend(ids)
        tok_sids.extend([sid] * len(ids))
    packed._tok_index = (tok_ids, tok_sids)
    return tok_ids, tok_sids


def sentence_index_tensors(packed: PackedExample, device) -> tuple[Tensor, Tensor]:
    cached = getattr(packed, "_tok_index_t", None)
    if cached is not None and cached[0].device == device:
        return cached
    tok_ids, tok_sids = packed_sentence_index(packed)
    t = torch.tensor(tok_ids, device=device, dtype=torch.long)
    s = torch.tensor(tok_sids, device=device, dtype=torch.long)
    packed._tok_index_t = (t, s)
    return t, s


def scatter_tokens(src: Tensor, tok_ids, tok_sids, n_sent: int) -> Tensor:
    n_heads, t_len, *rest = src.shape
    out = src.new_zeros((n_heads, n_sent, *rest))
    if isinstance(tok_ids, Tensor):
        if tok_ids.numel() == 0:
            return out
        t = tok_ids if tok_ids.device == src.device else tok_ids.to(device=src.device)
        s = tok_sids if tok_sids.device == src.device else tok_sids.to(device=src.device)
    else:
        if not tok_ids:
            return out
        t = torch.tensor(tok_ids, device=src.device, dtype=torch.long)
        s = torch.tensor(tok_sids, device=src.device, dtype=torch.long)
    if t_len <= 0 or n_sent <= 0:
        return out
    valid = (t >= 0) & (t < t_len) & (s >= 0) & (s < n_sent)
    t_safe = t.clamp(0, t_len - 1)
    s_safe = s.clamp(0, n_sent - 1)
    gathered = src.index_select(1, t_safe)
    gathered = gathered * valid.to(dtype=gathered.dtype).view((1, valid.numel()) + (1,) * len(rest))
    s_exp = s_safe.view((1, s_safe.numel()) + (1,) * len(rest)).expand_as(gathered)
    out.scatter_add_(1, s_exp, gathered)
    return out


def sentence_residual_messages(
    attn_row: Tensor,
    values: Tensor,
    wo: Tensor,
    kv_of_head: Tensor,
    packed: PackedExample,
    gate: Tensor | None = None,
) -> Tensor:
    """W_O(sum_{j in r} A_j V_j) → [H, S, M]."""
    vh = values.float().index_select(0, kv_of_head.to(device=values.device))
    t = min(int(attn_row.shape[-1]), int(vh.shape[1]))
    av = attn_row.float()[:, :t].unsqueeze(-1) * vh[:, :t]
    if gate is not None:
        g = gate.detach().float().to(device=av.device).reshape(int(av.shape[0]), int(av.shape[-1]))
        av = av * g.unsqueeze(1)
    tok_t, sid_t = sentence_index_tensors(packed, av.device)
    sent_av = scatter_tokens(av, tok_t, sid_t, len(packed.sentences))
    return torch.einsum("hmd,hsd->hsm", wo.float().to(device=sent_av.device), sent_av)


def as_kv_values(raw: Tensor, num_kv_heads: int, head_dim: int) -> Tensor:
    """Normalize captured V to ``[KV, T, D]``.

    The last-row tap stores ``value_states[0]`` as ``[KV, T, D]``. Older
    captures stored ``[T, KV*D]`` or batched ``[1, T, KV*D]``.
    """
    if raw.dim() == 4:
        raw = raw[0]
    if raw.dim() == 3:
        if int(raw.shape[0]) == int(num_kv_heads) and int(raw.shape[-1]) == int(head_dim):
            return raw.contiguous()
        if int(raw.shape[1]) == int(num_kv_heads) and int(raw.shape[-1]) == int(head_dim):
            return raw.transpose(0, 1).contiguous()
        if int(raw.shape[0]) == 1:
            raw = raw[0]
    seq_len = int(raw.shape[0])
    return raw.reshape(seq_len, num_kv_heads, head_dim).transpose(0, 1).contiguous()


def logits_at_receiver(state: State, receiver: int) -> Tensor:
    logits = state.logits
    if logits.dim() == 1:
        return logits
    if logits.dim() == 2:
        return logits.reshape(-1)
    seq = int(logits.shape[1])
    idx = int(receiver)
    if seq == 1:
        idx = 0
    else:
        idx = min(max(idx, 0), seq - 1)
    return logits[0, idx]


def selected_row(attn: Tensor, receiver: int, receivers: Sequence[int] | None = None) -> Tensor:
    if attn.dim() == 2:
        return attn.float()
    if receivers is not None and int(attn.shape[1]) == len(receivers):
        try:
            idx = [int(x) for x in receivers].index(int(receiver))
        except ValueError:
            idx = int(receiver)
        return attn[:, idx, :].float()
    return attn[:, int(receiver), :].float()


def as_sentence_messages(msg: Tensor, packed: PackedExample) -> Tensor:
    if int(msg.shape[1]) == len(packed.sentences):
        return msg
    tok_ids, tok_sids = packed_sentence_index(packed)
    return scatter_tokens(msg.float(), tok_ids, tok_sids, len(packed.sentences))


def heads_by_layer(
    heads: Sequence[tuple[int, int]] | None, n_layers: int, n_heads: int
) -> dict[int, list[int]]:
    if heads is None:
        return {layer: list(range(n_heads)) for layer in range(n_layers)}
    keep: dict[int, list[int]] = {layer: [] for layer in range(n_layers)}
    for layer, head in heads:
        if 0 <= int(layer) < n_layers:
            keep[int(layer)].append(int(head))
    return keep


def full_vocab_mixture(weight: Tensor, probs: Tensor, vocab: int) -> Tensor:
    chunk = 4096
    expected = torch.zeros(int(weight.shape[1]), device=weight.device, dtype=torch.float32)
    for start in range(0, int(vocab), chunk):
        end = min(start + chunk, int(vocab))
        expected = expected + torch.matmul(probs[start:end], weight[start:end].float())
    return expected


def fit_direction(d: Tensor, hidden: int, device) -> Tensor:
    if int(d.numel()) != int(hidden):
        d = d[:hidden] if int(d.numel()) > int(hidden) else torch.nn.functional.pad(
            d, (0, hidden - int(d.numel()))
        )
    return d.to(device=device)


def selflogp_dla_direction(model: Module, logits_row: Tensor, hidden: int, device) -> Tensor:
    """w_y - E_p[w]: greedy token minus the full next-token mixture."""
    weight = model.get_output_embeddings().weight
    logits = logits_row.float().reshape(-1)
    vocab = min(int(logits.numel()), int(weight.shape[0]))
    row = logits[:vocab]
    probs = torch.softmax(row, dim=0)
    idx = torch.topk(row, k=1).indices
    p_top = torch.softmax(row.index_select(0, idx), dim=0)
    positive = torch.matmul(p_top, weight.index_select(0, idx).float())
    expected = full_vocab_mixture(weight, probs, vocab)
    return fit_direction(positive - expected, hidden, device)


def score_dla(
    messages: Sequence[Tensor],
    packed: PackedExample,
    direction: Tensor,
    heads: Sequence[tuple[int, int]] | None = None,
) -> list[float]:
    n_sent = len(packed.sentences)
    if not messages:
        return [0.0] * n_sent
    acc = None
    d = direction.float().reshape(-1)
    keep = heads_by_layer(heads, len(messages), int(messages[0].shape[0]))
    for layer, msg in enumerate(messages):
        sent = as_sentence_messages(msg, packed)
        idx = torch.tensor(keep[layer], device=sent.device, dtype=torch.long)
        if idx.numel() == 0:
            continue
        inner = torch.einsum("hsm,m->hs", sent.index_select(0, idx), d.to(device=sent.device))
        part = inner.abs().sum(dim=0)
        acc = part if acc is None else acc + part
    if acc is None:
        return [0.0] * n_sent
    return [float(x) for x in acc.detach().cpu().tolist()]


def score_dla_from_cpu(
    messages: Sequence[Tensor],
    packed: PackedExample,
    direction: Tensor,
    heads: Sequence[tuple[int, int]] | None,
) -> list[float]:
    n_sent = len(packed.sentences)
    acc = None
    d = direction.detach().float().reshape(-1).cpu()
    keep = heads_by_layer(heads, len(messages), int(messages[0].shape[0]))
    for layer, msg in enumerate(messages):
        sent = as_sentence_messages(msg, packed)
        if sent.device.type != "cpu":
            sent = sent.detach().to("cpu")
        sent = sent.float()
        idx = keep[layer]
        if not idx:
            continue
        if len(idx) != int(sent.shape[0]):
            sent = sent.index_select(0, torch.tensor(idx, dtype=torch.long))
        inner = torch.einsum("hsm,m->hs", sent, d)
        part = inner.abs().sum(dim=0)
        acc = part if acc is None else acc + part
    if acc is None:
        return [0.0] * n_sent
    return [float(x) for x in acc.detach().tolist()]


def step_scores_selflogp(
    model: Module,
    state: State,
    weights: Weights,
    packed: PackedExample,
    receiver: int,
    heads: Sequence[tuple[int, int]] | None = None,
) -> list[float]:
    row = logits_at_receiver(state, receiver).detach().clone()
    state.attn_outputs = []
    state.hidden_states = []
    state.logits = row
    recvs = getattr(state, "receivers", None)
    gates = list(getattr(state, "gates", None) or [])
    pre = list(getattr(state, "messages", None) or [])
    if pre:
        state.messages = []
        state.attns = []
        state.values = []
        hidden = int(pre[0].shape[-1])
        d_slp = selflogp_dla_direction(model, row, hidden, pre[0].device)
        if pre[0].device.type == "cpu":
            return score_dla_from_cpu(pre, packed, d_slp, heads)
        return score_dla(pre, packed, d_slp, heads)
    cpu_messages: list[Tensor] = []
    n_layers = len(state.attns)
    for i in range(n_layers):
        attn = state.attns[i]
        val = state.values[i]
        sent = sentence_residual_messages(
            selected_row(attn, receiver, recvs),
            val,
            weights.wo[i],
            weights.kv_of_head,
            packed,
            gate=gates[i] if i < len(gates) else None,
        )
        cpu_messages.append(sent.detach())
        state.attns[i] = None
        state.values[i] = None
    state.attns = []
    state.values = []
    hidden = int(cpu_messages[0].shape[-1])
    d_slp = selflogp_dla_direction(model, row, hidden, cpu_messages[0].device)
    if cpu_messages[0].device.type == "cpu":
        return score_dla_from_cpu(cpu_messages, packed, d_slp, heads)
    return score_dla(cpu_messages, packed, d_slp, heads)


def single_scores(steps: Sequence[Sequence[float]]) -> list[float]:
    if not steps:
        return []
    return l1_normalize(steps[0])
