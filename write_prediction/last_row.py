"""Last-query-row softmax over keys (torch GEMM, same math as the research probe)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def _repeat_kv(key_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return key_states
    batch, num_kv, slen, dim = key_states.shape
    key_states = key_states[:, :, None, :, :].expand(batch, num_kv, n_rep, slen, dim)
    return key_states.reshape(batch, num_kv * n_rep, slen, dim)


def last_row_sink_probs(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    num_key_value_groups: int,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    query_pos: Optional[int] = None,
    head_idx: Optional[torch.Tensor] = None,
    query_tail_k: int = 1,
) -> torch.Tensor:
    """Softmax of the last ``query_tail_k`` query rows. Returns ``[B, H, T]``."""
    key_states = _repeat_kv(key_states, num_key_value_groups)
    q_end = query_states.shape[2] - 1 if query_pos is None else int(query_pos)
    q_end = max(0, min(q_end, query_states.shape[2] - 1))
    tail = max(1, int(query_tail_k or 1))
    q_start = max(0, q_end - tail + 1)
    q_rows = query_states[:, :, q_start : q_end + 1, :]
    if head_idx is not None:
        idx = head_idx.to(device=q_rows.device, dtype=torch.long)
        q_rows = q_rows.index_select(1, idx)
        key_states = key_states.index_select(1, idx)
    scores = torch.matmul(q_rows, key_states.transpose(2, 3)) * scaling
    seq_k = scores.shape[-1]
    if attention_mask is None:
        pass
    elif attention_mask.dim() == 4:
        scores = scores + attention_mask[:, :, q_start : q_end + 1, :seq_k]
    elif attention_mask.dim() == 2:
        valid = attention_mask[:, :seq_k].unsqueeze(1).unsqueeze(1).to(scores.dtype)
        scores = scores + (1.0 - valid) * -1.0e4
    probs = F.softmax(scores.float(), dim=-1).to(query_states.dtype)
    if tail == 1:
        return probs.squeeze(2)
    return probs.mean(dim=2)
