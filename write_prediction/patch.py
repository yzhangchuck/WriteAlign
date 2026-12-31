"""Last-row QK tap via decoder self-attention monkey-patch.

Hidden-state attention never requests ``output_attentions``. Last-query-row
softmax is computed from Q,K inside the layer. Values are captured, the
caller scores, then layer tensors are dropped before the next layer.

Works on Qwen2Attention, LlamaAttention (q/k/v/o + RoPE), and Qwen3.5
full-attention layers. Linear DeltaNet layers are not patched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
from torch import Tensor

from write_prediction.last_row import last_row_sink_probs

try:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
except ImportError:
    ALL_ATTENTION_FUNCTIONS = {}  # type: ignore

apply_rotary_pos_emb = None
eager_attention_forward = None
try:
    from transformers.models.qwen2.modeling_qwen2 import (
        apply_rotary_pos_emb,
        eager_attention_forward,
    )
except ImportError:
    try:
        from transformers.models.llama.modeling_llama import (
            apply_rotary_pos_emb,
            eager_attention_forward,
        )
    except ImportError:
        pass

LayerCallback = Callable[[int, Tensor, Tensor], None]
_ATTN_ATTRS = ("q_proj", "k_proj", "v_proj", "o_proj", "head_dim", "num_key_value_groups", "layer_idx")


def last_row_attention(
    query_states: Tensor,
    key_states: Tensor,
    num_key_value_groups: int,
    attention_mask: Optional[Tensor],
    scaling: float,
    query_pos: Optional[int] = None,
    head_idx: Optional[Tensor] = None,
    query_tail_k: int = 1,
) -> Tensor:
    """Softmax of the last ``query_tail_k`` query rows, then mean.

    ``query_tail_k=1`` is the original last-row path. ``query_tail_k=16`` matches
    EHPC's observe window: mean attention over the prompt tail, same Sentinel
    prompt (not EHPC's bare ``context\\n\\nquery`` string).
    Returns [B, H, T] or [B, K, T].
    """
    return last_row_sink_probs(
        query_states,
        key_states,
        num_key_value_groups,
        attention_mask,
        scaling,
        query_pos=query_pos,
        head_idx=head_idx,
        query_tail_k=query_tail_k,
    )


@dataclass
class LastRowTap:
    """Filled during a patched forward; tensors are per-layer last-row A and V."""

    query_pos: Optional[int] = None
    on_layer: Optional[LayerCallback] = None
    keep: bool = True
    keep_values: bool = True
    keep_heads: Optional[list[tuple[int, int]]] = None
    attentions: dict[int, Tensor] = field(default_factory=dict)
    values: dict[int, Tensor] = field(default_factory=dict)
    gates: dict[int, Tensor] = field(default_factory=dict)
    on_gpu: Optional[Callable] = None

    def heads_for_layer(self, layer_idx: int) -> Optional[list[int]]:
        if not self.keep_heads:
            return None
        return [h for layer, h in self.keep_heads if int(layer) == int(layer_idx)]

    def reset(self) -> None:
        self.attentions.clear()
        self.values.clear()
        self.gates.clear()
        self.on_gpu = None
        self.on_layer = None

    def consume(self, layer_idx: int, attn_sink: Tensor, values: Tensor, gate: Tensor | None = None) -> None:
        if self.on_gpu is not None:
            self.on_gpu(int(layer_idx), attn_sink, values, gate)
            return
        # Copy off the GPU before later layers allocate the SDPA workspace.
        attn_sink = attn_sink.detach().to("cpu")
        values = values.detach().to("cpu") if self.keep_values else values
        if self.on_layer is not None:
            self.on_layer(layer_idx, attn_sink, values)
        if self.keep:
            self.attentions[layer_idx] = attn_sink
            if self.keep_values:
                self.values[layer_idx] = values
            if gate is not None:
                self.gates[layer_idx] = gate.detach().to("cpu")


def is_decoder_self_attention(module: torch.nn.Module) -> bool:
    """Qwen2Attention, LlamaAttention, and other q/k/v/o decoder self-attn."""
    return all(hasattr(module, name) for name in _ATTN_ATTRS) and hasattr(module, "forward")


def _hidden_state_attention():
    if ALL_ATTENTION_FUNCTIONS and "sdpa" in ALL_ATTENTION_FUNCTIONS:
        return ALL_ATTENTION_FUNCTIONS["sdpa"]
    return eager_attention_forward


def _rope_apply():
    if apply_rotary_pos_emb is not None:
        return apply_rotary_pos_emb
    try:
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as llama_rope

        return llama_rope
    except ImportError as exc:
        raise RuntimeError("apply_rotary_pos_emb is not available") from exc


def _attn_scaling(module: torch.nn.Module) -> float:
    scaling = getattr(module, "scaling", None)
    if scaling is not None:
        return float(scaling)
    return float(module.head_dim) ** -0.5


def _sliding_window(module: torch.nn.Module):
    cfg = getattr(module, "config", None)
    if cfg is None or not getattr(cfg, "use_sliding_window", False):
        return None
    window = getattr(cfg, "sliding_window", None)
    if window is None:
        return None
    max_layers = getattr(cfg, "max_window_layers", 0)
    if int(getattr(module, "layer_idx", 0)) < int(max_layers):
        return None
    return window


def _make_last_row_forward(tap: LastRowTap) -> Callable:
    """Decoder self-attention.forward replacement (transformers >= 4.45)."""

    hidden_attn = _hidden_state_attention()
    rope = _rope_apply()

    def patched_forward(
        self,
        hidden_states: Tensor,
        position_embeddings,
        attention_mask: Optional[Tensor] = None,
        past_key_value=None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape)
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        # Qwen3 applies q/k RMSNorm on the head dim. Qwen2 and Llama have neither.
        if getattr(self, "q_norm", None) is not None:
            query_states = self.q_norm(query_states)
        if getattr(self, "k_norm", None) is not None:
            key_states = self.k_norm(key_states)
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = rope(query_states, key_states, cos, sin)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        scaling = _attn_scaling(self)
        layer_heads = tap.heads_for_layer(int(self.layer_idx))
        if layer_heads is not None and not layer_heads:
            empty = query_states.new_zeros((query_states.shape[0], 0, query_states.shape[2]))
            tap.consume(int(self.layer_idx), empty[0], value_states[0].contiguous())
        else:
            head_idx = None
            if layer_heads is not None:
                head_idx = torch.tensor(layer_heads, device=query_states.device, dtype=torch.long)
            attn_sink = last_row_attention(
                query_states,
                key_states,
                self.num_key_value_groups,
                attention_mask,
                scaling,
                query_pos=tap.query_pos,
                head_idx=head_idx,
            )
            tap.consume(int(self.layer_idx), attn_sink[0], value_states[0].contiguous())
            del attn_sink

        attn_kwargs = dict(kwargs)
        attn_kwargs.pop("attention_mask", None)
        attn_kwargs["output_attentions"] = False
        if attention_mask is None:
            # sdpa_attention_forward enables the flash kernel only when is_causal
            # is set and there is no additive mask. Last-token causal attention
            # sees every key, so the side-channel last-row softmax is unchanged.
            attn_kwargs["is_causal"] = True
        dropout = 0.0 if not self.training else float(getattr(self, "attention_dropout", 0.0))

        attn_output, attn_weights = hidden_attn(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            sliding_window=_sliding_window(self),
            **attn_kwargs,
        )
        del attn_weights

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    return patched_forward



def _make_qwen35_last_row_forward(tap: "LastRowTap") -> Callable:
    """Qwen3.5 full attention. Same residual write as the native forward.

    q_proj is [query | gate] per head. The sigmoid gate multiplies SDPA output
    before o_proj. Linear DeltaNet layers are not patched.
    """

    def patched_forward(
        self,
        hidden_states: Tensor,
        position_embeddings,
        attention_mask: Optional[Tensor] = None,
        past_key_value=None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        del past_key_value, cache_position
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2),
            2,
            dim=-1,
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as qwen35_rope

        query_states, key_states = qwen35_rope(query_states, key_states, cos, sin)

        scaling = _attn_scaling(self)
        layer_heads = tap.heads_for_layer(int(self.layer_idx))
        if layer_heads is not None and not layer_heads:
            empty = query_states.new_zeros((query_states.shape[0], 0, query_states.shape[2]))
            tap.consume(int(self.layer_idx), empty[0], value_states[0].contiguous())
        else:
            head_idx = None
            if layer_heads is not None:
                head_idx = torch.tensor(layer_heads, device=query_states.device, dtype=torch.long)
            attn_sink = last_row_attention(
                query_states,
                key_states,
                self.num_key_value_groups,
                attention_mask,
                scaling,
                query_pos=tap.query_pos,
                head_idx=head_idx,
            )
            q_end = query_states.shape[2] - 1 if tap.query_pos is None else int(tap.query_pos)
            q_end = max(0, min(q_end, query_states.shape[2] - 1))
            sink_gate = torch.sigmoid(gate[:, q_end])
            tap.consume(
                int(self.layer_idx),
                attn_sink[0],
                value_states[0].contiguous(),
                gate=sink_gate[0],
            )
            del attn_sink

        attn_kwargs = dict(kwargs)
        for key in ("attention_mask", "position_ids", "cache", "position_embeddings"):
            attn_kwargs.pop(key, None)
        attn_kwargs["output_attentions"] = False
        if attention_mask is None:
            attn_kwargs["is_causal"] = True
        dropout = 0.0 if not self.training else float(getattr(self, "attention_dropout", 0.0))
        interface = _hidden_state_attention()
        impl = getattr(getattr(self, "config", None), "_attn_implementation", None)
        if hasattr(ALL_ATTENTION_FUNCTIONS, "get_interface") and impl:
            from transformers.models.qwen3_5.modeling_qwen3_5 import eager_attention_forward as qwen35_eager

            interface = ALL_ATTENTION_FUNCTIONS.get_interface(impl, qwen35_eager)
        attn_output, attn_weights = interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            **attn_kwargs,
        )
        del attn_weights
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    return patched_forward


def prefill_can_drop_causal_mask(
    attention_mask: Optional[Tensor],
    query_len: int,
    past_key_values,
    or_mask_function,
    and_mask_function,
) -> bool:
    """True when a prefill has no padding and no extra mask, so SDPA ``is_causal`` is enough.

    Materializing the bool ``[1, 1, T, T]`` mask forces the mem-efficient SDPA
    kernel. Dropping it lets flash SDPA run. Padded or cached forwards keep the mask.
    """
    if past_key_values is not None or or_mask_function is not None or and_mask_function is not None:
        return False
    if attention_mask is None:
        return True
    if attention_mask.dim() != 2 or int(attention_mask.shape[-1]) != int(query_len):
        return False
    return bool(attention_mask.all())


def flash_causal_prefill():
    """Skip the dense causal mask on unpadded prefills so SDPA can use flash.

    ``capture_last_row`` uses this. The last token still sees every key;
    flash vs mem-efficient SDPA changes later-layer Q/K enough to move a
    few budget-edge sentences.
    """
    from contextlib import contextmanager
    import sys

    try:
        import transformers.masking_utils as masking_utils
    except ImportError:
        @contextmanager
        def _noop():
            yield

        return _noop()

    @contextmanager
    def _ctx():
        orig = masking_utils.create_causal_mask
        modules = [masking_utils]
        for mod in list(sys.modules.values()):
            if mod is None or mod is masking_utils:
                continue
            fn = getattr(mod, "create_causal_mask", None)
            if fn is orig:
                modules.append(mod)

        def _fast(*args, **kwargs):
            # transformers 4.x: (config, input_embeds, attention_mask, cache_position, past_key_values, ...)
            # transformers 5.x: inputs_embeds= keyword, past_key_values is the 4th positional.
            embeds = kwargs.get("inputs_embeds", kwargs.get("input_embeds"))
            if embeds is None and len(args) > 1:
                embeds = args[1]
            attention_mask = kwargs.get("attention_mask")
            if "attention_mask" not in kwargs and len(args) > 2:
                attention_mask = args[2]
            past_key_values = kwargs.get("past_key_values")
            if "past_key_values" not in kwargs:
                if len(args) > 4:
                    past_key_values = args[4]
                elif len(args) > 3:
                    past_key_values = args[3]
            or_mask_function = kwargs.get("or_mask_function")
            and_mask_function = kwargs.get("and_mask_function")
            if or_mask_function is None and len(args) > 6:
                or_mask_function = args[6]
            if and_mask_function is None and len(args) > 7:
                and_mask_function = args[7]
            query_len = 0
            if embeds is not None and getattr(embeds, "ndim", 0) >= 2:
                query_len = int(embeds.shape[1])
            if query_len and prefill_can_drop_causal_mask(
                attention_mask,
                query_len,
                past_key_values,
                or_mask_function,
                and_mask_function,
            ):
                return None
            return orig(*args, **kwargs)

        for mod in modules:
            mod.create_causal_mask = _fast
        try:
            yield
        finally:
            for mod in modules:
                mod.create_causal_mask = orig

    return _ctx()


def bind_last_row_tap(model: torch.nn.Module) -> LastRowTap:
    """Patch once and reuse the same LastRowTap (mutate query_pos / on_gpu)."""
    tap = getattr(model, "_wp_last_row_tap", None)
    if tap is not None and getattr(model, "_wp_last_row_originals", None):
        return tap
    tap = LastRowTap()
    patch_qwen2_attention_last_row(model, tap)
    model._wp_last_row_tap = tap  # type: ignore[attr-defined]
    return tap


def patch_qwen2_attention_last_row(model: torch.nn.Module, tap: LastRowTap) -> int:
    """Patch decoder self-attention in-place (Qwen2 / Llama). Returns layer count."""
    originals: list[tuple[torch.nn.Module, Callable]] = []
    patched_fn = _make_last_row_forward(tap)
    qwen35_fn = None
    count = 0
    for module in model.modules():
        if is_decoder_self_attention(module):
            originals.append((module, module.forward))
            if type(module).__name__ == "Qwen3_5Attention":
                if qwen35_fn is None:
                    qwen35_fn = _make_qwen35_last_row_forward(tap)
                module.forward = qwen35_fn.__get__(module, module.__class__)
            else:
                module.forward = patched_fn.__get__(module, module.__class__)
            count += 1
    if count == 0:
        raise RuntimeError(
            "no decoder self-attention modules patched for last-row tap "
            "(need q/k/v/o projections; Qwen2 and Llama-style attention)"
        )
    model._wp_last_row_originals = originals  # type: ignore[attr-defined]
    return count


def unpatch_qwen2_attention_last_row(model: torch.nn.Module) -> None:
    originals = getattr(model, "_wp_last_row_originals", None)
    if not originals:
        return
    for module, orig in originals:
        module.forward = orig
    del model._wp_last_row_originals
