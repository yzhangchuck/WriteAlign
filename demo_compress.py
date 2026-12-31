#!/usr/bin/env python3
"""Compress the Chinese Yao Ming article from Sentinel with WriteAlign.

Usage:
  python demo_compress.py --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from write_prediction import Compressor

CONTEXT_PATH = Path(__file__).resolve().parent / "examples" / "yao_ming.txt"
QUESTION = "姚明受过几次伤"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--budget", type=int, help="Maximum retained tokens (default: 20%% of the input)")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    if args.budget is not None and args.budget < 1:
        p.error("--budget must be a positive integer")
    context = CONTEXT_PATH.read_text(encoding="utf-8")
    compressor = Compressor.from_pretrained(args.model, device=args.device)
    budget = args.budget
    if budget is None:
        budget = max(1, len(compressor.tokenizer.encode(context, add_special_tokens=False)) // 5)
    out = compressor.compress(context, QUESTION, budget=budget, context_type="chinese")
    print(
        json.dumps(
            {
                "question": QUESTION,
                "budget": budget,
                "kept_indices": out.kept_indices,
                "n_tokens": out.n_tokens,
                "original_n_tokens": out.original_n_tokens,
                "scored": out.scored,
                "compression_ms": round(out.compression_ms, 2),
                "text": out.text,
                "kernels": compressor.kernels.as_dict(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
