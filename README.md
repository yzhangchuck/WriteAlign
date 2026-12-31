# WriteAlign

**Training-free context compression in one prefill per window.** WriteAlign uses a language model’s own next-token prediction to select sentences for a downstream reader. [Read the paper](https://arxiv.org/abs/2612.48986)

![LongBench score versus mean time to first token. Four WriteAlign models and Sentinel-8B form the speed–accuracy frontier.](assets/frontier.png)

- **WriteAlign-4B** reduces mean time to first token (TTFT) by **15%** (1,080.8 → 917.8 ms) and raises the LongBench macro score from **36.61 to 37.23**.
- **WriteAlign-2B** delivers a **2.13× speedup** (1,080.8 → 508.0 ms) with a **0.49-point** drop in macro score (36.61 → 36.12).

*Both comparisons use full context as the reference and Qwen2.5-7B-Instruct as the reader. Compressed documents have a 1,500-token budget. Scores cover 2,350 examples across 12 tasks. TTFT includes compression and reader inference on 300 inputs of 4K–32K tokens on one RTX 5090.*

## Quick start

Run the demo on CPU or GPU with Python 3.10+. The first run downloads Qwen2.5-0.5B-Instruct.

```bash
git clone https://github.com/yzhangchuck/WriteAlign.git
cd WriteAlign
python -m pip install -e .
python demo_compress.py
```

The demo asks **姚明受过几次伤** (How many times was Yao Ming injured?) about a [Chinese article](examples/yao_ming.txt). It sets a token budget of 20% of the input. Use `python demo_compress.py --budget 500` for a fixed limit.

*Text by [Chinese Wikipedia contributors](https://zh.wikipedia.org/wiki/姚明) ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), reproduced from the [Sentinel demo](https://github.com/yzhangchuck/Sentinel/blob/ed8677aeb8dee5b6cd7e3946f557f7a23282ab54/demo_attention_compression.py).*

### Python example

```python
from pathlib import Path
from write_prediction import Compressor

compressor = Compressor.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
context = Path("examples/yao_ming.txt").read_text(encoding="utf-8")
question = "姚明受过几次伤"
budget = max(1, len(compressor.tokenizer.encode(context, add_special_tokens=False)) // 5)
result = compressor.compress(context, question, budget=budget, context_type="chinese")

print(result.text)
print(result.original_n_tokens, result.n_tokens)
```

Pass `result.text` and the question to your reader. For the paper’s LongBench budgets, pass the Qwen2.5-7B-Instruct tokenizer as `budget_tokenizer` in `compress()` for all readers. The full prompt, including the question and chat template, must fit in the compressor’s context window. WriteAlign does not truncate it.

To try the 2B or 4B compressor, use `Qwen/Qwen3.5-2B` or `Qwen/Qwen3.5-4B` with Transformers 5.20.2. The timings above use [accelerated Qwen3.5 kernels](scripts/install_qwen35_kernels.sh).

## How it works

![WriteAlign scores each sentence by projecting its attention writes onto the model’s prediction direction.](assets/writealign.png)

In one forward pass, WriteAlign measures how strongly each sentence’s attention writes align with the model’s prediction for the first response token. It sums absolute projections across heads and layers so opposing contributions cannot cancel. It then selects high-scoring sentences under the token budget and restores their original order. No backpropagation or decoding is required.

## LongBench results

At a **1,500-token** document budget, WriteAlign-4B ranks first among compressors with two readers and second with Qwen2.5-7B-Instruct. Scores are unweighted averages across 12 tasks.

| Reader | Full context | Sentinel-8B | WriteAlign-4B |
| --- | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 36.61 | **37.64** | 37.23 |
| Qwen3.5-9B | 40.18 | 40.28 | **40.71** |
| DeepSeek-V4.1-Flash-1214 | 43.41 | 43.02 | **43.71** |

With Qwen2.5-7B-Instruct, WriteAlign-4B leads Sentinel-8B by **3.00 points at 500 tokens** and **2.06 points at 1,000 tokens**.

[Letting LLMs’ Own Predictions Guide Context Compression through Attention Write Projections](https://arxiv.org/pdf/2612.48986) · Figure 2 and Tables 1, 10, 13–14
