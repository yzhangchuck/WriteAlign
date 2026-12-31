"""CLI: python -m write_prediction compress | python -m write_prediction check-kernels"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_check(args: argparse.Namespace) -> int:
    from write_prediction.kernels import apply_accelerations, probe_kernels

    status = apply_accelerations() if args.apply else probe_kernels()
    print(json.dumps(status.as_dict(), indent=2))
    if args.require_qwen35 and not (status.flash_qla and status.causal_conv1d):
        print("missing Qwen3.5 kernels: need flash-qla and causal_conv1d", file=sys.stderr)
        return 1
    return 0


def _cmd_compress(args: argparse.Namespace) -> int:
    from write_prediction.compressor import Compressor

    context = args.context
    if args.context_file:
        context = Path(args.context_file).read_text(encoding="utf-8")
    if not context:
        print("pass --context or --context-file", file=sys.stderr)
        return 2
    device = args.device
    compressor = Compressor.from_pretrained(
        args.model,
        device=device,
        dtype=args.dtype,
        max_seq_len=args.max_seq_len,
    )
    budget_tok = None
    if args.budget_tokenizer:
        from transformers import AutoTokenizer

        budget_tok = AutoTokenizer.from_pretrained(args.budget_tokenizer, trust_remote_code=True)
    out = compressor.compress(
        context,
        args.question,
        budget=args.budget,
        budget_tokenizer=budget_tok,
        context_type=args.context_type,
    )
    payload = {
        "text": out.text,
        "n_tokens": out.n_tokens,
        "original_n_tokens": out.original_n_tokens,
        "kept_indices": out.kept_indices,
        "scored": out.scored,
        "compression_ms": round(out.compression_ms, 2),
        "n_sentences": len(out.scores),
        "kernels": compressor.kernels.as_dict(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m write_prediction", description="Write Prediction context compression")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check-kernels", help="report installed acceleration kernels")
    c.add_argument("--apply", action="store_true", help="also patch FlashQLA into transformers")
    c.add_argument("--require-qwen35", action="store_true")
    c.set_defaults(func=_cmd_check)

    z = sub.add_parser("compress", help="compress one document")
    z.add_argument("--model", required=True, help="compressor checkpoint, e.g. Qwen/Qwen2.5-0.5B-Instruct")
    z.add_argument("--question", required=True)
    z.add_argument("--context", default="")
    z.add_argument("--context-file")
    z.add_argument("--budget", type=int, default=1500)
    z.add_argument("--budget-tokenizer", help="defaults to --model; LongBench used Qwen2.5-7B-Instruct")
    z.add_argument("--context-type", choices=("english", "chinese", "code"))
    z.add_argument("--device", default=None)
    z.add_argument("--dtype", default="auto")
    z.add_argument("--max-seq-len", type=int, default=32768,
                   help="Deprecated and ignored. The full prompt must fit the model context window.")
    z.set_defaults(func=_cmd_compress)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
