# LLM Inference Engine Comparison: vLLM vs. llama.cpp

A hands-on benchmark comparing two LLM serving stacks — **vLLM** (GPU, FP16, batched serving) and **llama.cpp** (CPU, quantized GGUF) — using Qwen2.5-1.5B-Instruct on a Colab T4 GPU. Also includes a standalone investigation into **KV-cache memory growth**, which explains why vLLM's PagedAttention exists in the first place.

## What's inside

- `llm_inference_comparison.ipynb` — the full notebook: setup, benchmarks, and analysis

## Setup

- **Model:** Qwen2.5-1.5B-Instruct
- **Hardware:** T4 GPU (Google Colab)
- **Stacks compared:**
  - vLLM — FP16, GPU, batched serving
  - llama.cpp — GGUF Q4_K_M, CPU, sequential

## Key findings

**Results**
| Engine | Hardware | Tokens/s (output) | Latency |
|---|---|---|---|
| vLLM (FP16), 20 prompts batched | T4 GPU | 338.08 | 10.03 s for the whole batch |
| vLLM (FP16), one prompt at a time | T4 GPU | ~27 | 6.46 s average per request (1.88–7.71 s) |
| llama.cpp (GGUF Q4_K_M) | CPU | not measured | not measured |

From the notebook outputs: up to 200 output tokens per request, one run each. The ~27 tokens/s comes from vLLM's progress bars (23–30 per request). The notebook has a llama.cpp timing cell, but it hasn't been run yet.

**Model size**
| | vLLM (FP16) | llama.cpp (GGUF Q4_K_M) |
|---|---|---|
| Size | ~3.09 GB | ~1.04 GB (~3x smaller) |

**Throughput ≠ latency**
vLLM batched (20 prompts at once) hit **338.08 tok/s** aggregate throughput. Sequential single-request latency ranged **1.88s–7.71s** per request. These are different measurements answering different questions — batching optimizes total system throughput, not the speed of any one request.

**Quantization's memory impact**
Loading the same model in FP16 vs. 4-bit directly (via Transformers/bitsandbytes) showed 4-bit cuts GPU memory to roughly a quarter of FP16 — independent of which inference engine is used downstream.

**KV-cache growth**
Cache memory scales with both sequence length *and* batch size, not just model weight size. In this test (1.5B params, ≤1000 tokens) the cache was tiny (~0.02–0.04 GB), but at scale — 70B models, 32K+ context windows, many concurrent users — KV-cache can balloon past the model weights themselves. This is the exact bottleneck vLLM's **PagedAttention** was designed to solve.

## When to use which

- **vLLM** — high-throughput serving, many concurrent users, GPU available, aggregate speed matters most
- **llama.cpp** — cheap CPU-only or edge deployment, offline/on-device apps, single-user scenarios where footprint and no-GPU-dependency matter more than raw speed

## Scope

Only vLLM and llama.cpp are implemented and benchmarked. TensorRT-LLM is not included yet.

## Run outside Colab

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt notebook
cp .env.example .env            # then put your Hugging Face token after HF_TOKEN=
set -a && source .env && set +a # export it into this shell
jupyter notebook llm_inference_comparison.ipynb
```

The token cell reads `HF_TOKEN` from Colab secrets when it runs in Colab, and from the environment everywhere else. Nothing loads `.env` automatically, so run the `source` line in the same shell before you start Jupyter. `.env` is gitignored; `.env.example` is the committed template. Skip the cell that reinstalls nightly `torch` for CUDA 13.0: it is a Colab-specific workaround. A normal `pip install -r requirements.txt` pulls a `torch` build that matches `vllm`.

**Hardware**

- **GPU (needed for vLLM, the FP16 vs. 4-bit memory test, and the KV-cache cells):** an NVIDIA GPU with CUDA, compute capability 7.0 or newer, and about 16 GB of VRAM (the results here come from a 16 GB T4). vLLM runs on Linux only, so on Windows use WSL2.
- **CPU (llama.cpp):** runs on any recent x86-64 or ARM machine with no GPU. Plan for at least 8 GB of RAM, and set `n_threads` in the llama.cpp cell to your physical core count.
- **Disk:** about 5 GB for the FP16 weights (~3.1 GB) and the GGUF file (~1 GB) in the Hugging Face cache.

On a CPU-only machine you can still run the llama.cpp cells; the vLLM, bitsandbytes and `torch.cuda` cells will fail.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for the full text.
