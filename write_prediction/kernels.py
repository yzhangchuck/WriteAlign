"""Optional acceleration kernels for Write Prediction compressor prefills.

Qwen2.5 / Llama
    FLASH_CAUSAL_PREFILL is always on (PyTorch SDPA flash). No extra package.

Qwen3.5 hybrid (GDN + full attention)
    FlashQLA replaces ``torch_chunk_gated_delta_rule``.
    ``causal_conv1d`` replaces the PyTorch 1D conv inside GDN.
    Full-attention layers still use FLASH_CAUSAL_PREFILL.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class KernelStatus:
    flash_causal_prefill: bool = True
    flash_qla: bool = False
    flash_qla_version: str | None = None
    causal_conv1d: bool = False
    causal_conv1d_version: str | None = None
    tilelang: bool = False
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "flash_causal_prefill": self.flash_causal_prefill,
            "flash_qla": self.flash_qla,
            "flash_qla_version": self.flash_qla_version,
            "causal_conv1d": self.causal_conv1d,
            "causal_conv1d_version": self.causal_conv1d_version,
            "tilelang": self.tilelang,
            "notes": list(self.notes),
        }


def probe_kernels() -> KernelStatus:
    status = KernelStatus()
    try:
        import flash_qla  # type: ignore

        status.flash_qla = hasattr(flash_qla, "chunk_gated_delta_rule")
        status.flash_qla_version = getattr(flash_qla, "__version__", None) or "present"
        if not status.flash_qla:
            status.notes.append("flash_qla imported but chunk_gated_delta_rule is missing")
    except ImportError:
        status.notes.append("flash-qla not installed (needed for Qwen3.5 GDN)")
    try:
        import tilelang  # type: ignore

        status.tilelang = True
        del tilelang
    except ImportError:
        if status.flash_qla:
            status.notes.append("tilelang not installed; FlashQLA JIT may fail")
    try:
        import causal_conv1d  # type: ignore

        status.causal_conv1d = True
        status.causal_conv1d_version = getattr(causal_conv1d, "__version__", None) or "present"
    except ImportError:
        status.notes.append("causal_conv1d not installed (optional extra for Qwen3.5)")
    return status


def wrap_flashqla_chunk(fn: Callable) -> Callable:
    """Adapt FlashQLA to transformers 5.20 GDN: ``query/key/value`` names + extra kwargs.

    ``Qwen3_5GatedDeltaNet.forward`` calls ``torch_chunk_gated_delta_rule(..., **kwargs)``
    and that dict includes ``use_cache``. FlashQLA 0.1.4 rejects unknown keywords.
    """
    params = inspect.signature(fn).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    rename = {"query": "q", "key": "k", "value": "v"}

    def wrapped(*args: Any, **kwargs: Any):
        for old, new in rename.items():
            if old in kwargs and new not in kwargs:
                kwargs[new] = kwargs.pop(old)
        if not accepts_var_kw:
            kwargs = {key: val for key, val in kwargs.items() if key in params}
        return fn(*args, **kwargs)

    wrapped.__name__ = getattr(fn, "__name__", "chunk_gated_delta_rule")
    wrapped.__wrapped__ = fn  # type: ignore[attr-defined]
    return wrapped


def apply_flashqla() -> bool:
    """Replace Qwen3.5 GDN chunked prefill with FlashQLA. No-op if unavailable."""
    try:
        import flash_qla  # type: ignore
    except ImportError:
        return False
    fn = getattr(flash_qla, "chunk_gated_delta_rule", None)
    if fn is None:
        return False
    wrapped = wrap_flashqla_chunk(fn)
    patched = False
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as qwen35
    except ImportError:
        return False
    for name in ("torch_chunk_gated_delta_rule", "chunk_gated_delta_rule"):
        if hasattr(qwen35, name):
            setattr(qwen35, name, wrapped)
            patched = True
    if patched:
        ver = getattr(flash_qla, "__version__", "?")
        print(f"PATCH flash_qla={ver}", flush=True)
    return patched


def apply_accelerations(*, flashqla: bool = True) -> KernelStatus:
    """Enable every installed kernel. Safe to call more than once."""
    status = probe_kernels()
    if flashqla and status.flash_qla:
        status.flash_qla = apply_flashqla()
        if not status.flash_qla:
            status.notes.append("FlashQLA present but Qwen3.5 modeling module was not patched")
    if status.causal_conv1d:
        print(f"causal_conv1d {status.causal_conv1d_version}", flush=True)
    return status
