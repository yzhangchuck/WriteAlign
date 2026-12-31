"""Load a compressor LM and capture last-row residual writes."""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import Tensor
from torch.nn import Module

from write_prediction.patch import bind_last_row_tap, flash_causal_prefill
from write_prediction.score import (
    State,
    Weights,
    as_kv_values,
    kv_head_index,
    packed_sentence_index,
    sentence_index_tensors,
    sentence_residual_messages,
)

_LOGITS_KEEP_ATTR = "_wp_logits_keep"


def decoder_layers(model: Module) -> list[Module]:
    inner = model.model if hasattr(model, "model") else model
    if hasattr(inner, "layers"):
        return list(inner.layers)
    language = getattr(inner, "language_model", None)
    if language is not None and hasattr(language, "layers"):
        return list(language.layers)
    decoder = getattr(inner, "decoder", None)
    if decoder is not None and hasattr(decoder, "layers"):
        return list(decoder.layers)
    raise AttributeError("cannot find decoder layers")


def attn_out_proj(layer: Module) -> Module:
    attn = layer.self_attn
    for name in ("o_proj", "out_proj", "c_proj"):
        if hasattr(attn, name):
            return getattr(attn, name)
    raise AttributeError("no attention output projection")


def text_config(model: Module):
    config = getattr(model, "config", None)
    return getattr(config, "text_config", None) or config


def extract_weights(model: Module) -> Weights:
    layers = [layer for layer in decoder_layers(model) if hasattr(layer, "self_attn")]
    if not layers:
        raise AttributeError("no full-attention decoder layers")
    config = text_config(model)
    num_heads = int(getattr(config, "num_attention_heads"))
    num_kv = int(getattr(config, "num_key_value_heads", num_heads) or num_heads)
    hidden = int(getattr(config, "hidden_size"))
    head_dim = int(getattr(config, "head_dim", hidden // num_heads))
    wo: list[Tensor] = []
    bias: list[Tensor | None] = []
    for layer in layers:
        proj = attn_out_proj(layer)
        weight = proj.weight.detach()
        out_dim = int(weight.shape[0])
        wo.append(weight.float().view(out_dim, num_heads, head_dim).permute(1, 0, 2).contiguous())
        bias.append(None if proj.bias is None else proj.bias.detach().float())
    mapping = kv_head_index(num_heads, num_kv).to(device=wo[0].device)
    return Weights(
        wo=wo,
        bias=bias,
        kv_of_head=mapping,
        num_heads=num_heads,
        num_kv_heads=num_kv,
        head_dim=head_dim,
    )


def model_dtype(device: str, dtype_name: str = "auto") -> torch.dtype:
    if dtype_name in ("auto", "", None):
        dtype_name = "bfloat16" if str(device).startswith("cuda") else "float32"
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(str(dtype_name).lower(), torch.float32)


def load_model(
    model_name: str,
    device: str,
    dtype: torch.dtype,
    attn_implementation: str = "sdpa",
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_kwargs = {
        "torch_dtype": dtype,
        "attn_implementation": attn_implementation,
        "trust_remote_code": True,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    except (ValueError, OSError, KeyError):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_name, **load_kwargs)
    model.to(device)
    visual = getattr(getattr(model, "model", None), "visual", None)
    if visual is not None:
        visual.to("cpu")
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    return tokenizer, model, extract_weights(model)


def forward_last_logits(model: Module, fwd: dict[str, Any]):
    mode = getattr(model, _LOGITS_KEEP_ATTR, None)
    if mode == "logits_to_keep":
        return model(**fwd, logits_to_keep=1)
    if mode == "num_logits_to_keep":
        return model(**fwd, num_logits_to_keep=1)
    if mode == "full":
        return model(**fwd)
    for name, extra in (
        ("logits_to_keep", {"logits_to_keep": 1}),
        ("num_logits_to_keep", {"num_logits_to_keep": 1}),
        ("full", {}),
    ):
        try:
            out = model(**fwd, **extra) if extra else model(**fwd)
        except TypeError:
            continue
        setattr(model, _LOGITS_KEEP_ATTR, name)
        return out
    return model(**fwd)


def capture_last_row(
    model: Module,
    input_ids: Tensor,
    weights: Weights,
    attention_mask: Tensor | None = None,
    receivers: Sequence[int] | None = None,
    output_hidden_states: bool = False,
    packed=None,
    reduce_messages: bool = False,
) -> State:
    """SDPA hidden path + last-row A_sink. Unpadded prefills use flash SDPA."""
    sink = int(receivers[0]) if receivers else int(input_ids.shape[1] - 1)
    layers = decoder_layers(model)
    full_ids = [idx for idx, layer in enumerate(layers) if hasattr(layer, "self_attn")]
    outs: dict[int, Tensor] = {}
    handles = []
    if output_hidden_states:
        for idx, layer in enumerate(layers):
            if not hasattr(layer, "self_attn"):
                continue
            handles.append(
                attn_out_proj(layer).register_forward_hook(
                    lambda _m, _i, output, idx=idx: outs.__setitem__(
                        idx, (output[0] if isinstance(output, tuple) else output).detach()
                    )
                )
            )
    messages: dict[int, Tensor] = {}
    tap = bind_last_row_tap(model)
    tap.reset()
    tap.query_pos = sink
    if reduce_messages:
        if packed is None:
            raise RuntimeError("reduce_messages requires packed")
        if not getattr(capture_last_row, "_announced", False):
            print("GPU_MESSAGE_REDUCE", flush=True)
            capture_last_row._announced = True
        wo_for = {layer_i: weights.wo[k] for k, layer_i in enumerate(full_ids)}
        kv = weights.kv_of_head
        packed_sentence_index(packed)
        sentence_index_tensors(packed, input_ids.device)

        def on_gpu(layer_idx, attn_sink, raw_values, gate):
            row = attn_sink[0] if attn_sink.dim() == 3 else attn_sink
            val = as_kv_values(raw_values, weights.num_kv_heads, weights.head_dim)
            g = gate[0] if gate is not None and gate.dim() > 1 else gate
            msg = sentence_residual_messages(
                row, val, wo_for[int(layer_idx)], kv, packed, gate=g
            )
            messages[int(layer_idx)] = msg.detach()

        tap.keep = False
        tap.keep_values = False
        tap.on_gpu = on_gpu
    else:
        tap.keep = True
        tap.keep_values = True
    try:
        if not getattr(capture_last_row, "_flash_announced", False):
            print("FLASH_CAUSAL_PREFILL", flush=True)
            capture_last_row._flash_announced = True
        with flash_causal_prefill(), torch.inference_mode():
            fwd = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "output_attentions": False,
                "output_hidden_states": bool(output_hidden_states),
                "use_cache": False,
            }
            oom = False
            try:
                outputs = forward_last_logits(model, fwd)
            except torch.OutOfMemoryError:
                oom = True
            if oom:
                import gc

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                messages.clear()
                tap.attentions.clear()
                tap.values.clear()
                tap.gates.clear()
                print("FORWARD_OOM_RETRY_EFFICIENT_SDPA", flush=True)
                from torch.nn.attention import SDPBackend, sdpa_kernel

                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]):
                    outputs = forward_last_logits(model, fwd)
    finally:
        for handle in handles:
            handle.remove()
        tap.on_gpu = None
    attns = []
    values = []
    attn_out = []
    gates = []
    message_list = []
    for i in full_ids:
        if reduce_messages:
            if i not in messages:
                raise RuntimeError(f"missing gpu message for layer {i}")
            message_list.append(messages[i])
            attn_out.append(messages[i].new_empty((0,)))
            gates.append(None)
            continue
        if i not in tap.attentions or i not in tap.values:
            raise RuntimeError(f"missing last-row tap for layer {i}")
        row = tap.attentions[i]
        if row.dim() == 3:
            row = row[0]
        attns.append(row.float().contiguous())
        values.append(as_kv_values(tap.values[i], weights.num_kv_heads, weights.head_dim))
        gates.append(tap.gates.get(i))
        raw = outs.get(i)
        if raw is None:
            attn_out.append(row.new_empty((0,)))
        else:
            attn_out.append(raw[0].detach() if raw.dim() == 3 else raw.detach())
    if output_hidden_states and getattr(outputs, "hidden_states", None):
        hs = outputs.hidden_states
        last_dec = hs[-2][0].detach() if len(hs) >= 2 else hs[-1][0].detach()
        hidden = [last_dec, last_dec]
    else:
        hidden = []
    return State(
        attns=attns,
        values=values,
        attn_outputs=attn_out,
        hidden_states=hidden,
        logits=outputs.logits.detach(),
        input_ids=input_ids.detach(),
        selected_row_match_abs=0.0,
        receivers=(sink,),
        gates=gates,
        messages=message_list if reduce_messages else None,
    )
