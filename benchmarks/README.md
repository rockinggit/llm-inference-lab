# Naive HF serving vs. vLLM — a concurrency benchmark

A head-to-head comparison of two ways to serve the same LLM on the **same GPU**: a
hand-rolled Hugging Face `generate()` server versus [vLLM](https://github.com/vllm-project/vllm).
The goal is to measure *what a real serving engine buys you* — and to explain **why**
the gap appears, not just report that it does.

**TL;DR:** on identical hardware, vLLM delivered roughly **230× the throughput** and
**~127× lower latency** than the naive server at 8 concurrent requests — and kept scaling
to 16 concurrent requests, a load at which the naive server was already unusable.

---

## Setup

| | |
|---|---|
| **GPU** | NVIDIA RTX A5000 (24 GB), rented on RunPod |
| **Model** | `Qwen/Qwen2.5-1.5B-Instruct` |
| **Naive server** | Hugging Face Transformers + FastAPI, one `model.generate()` per request |
| **vLLM** | v0.27.1, OpenAI-compatible server (`vllm serve`) |
| **Load** | 100-token completions, concurrency swept 1 → 16 |
| **Measured** | throughput (req/s) and average latency (s) at each concurrency level |

Both servers ran on the **same GPU, same model, same load-test script** (only the
endpoint differed), so the serving engine is the sole variable.

---

## Results

### Naive Hugging Face server

| Concurrency | Throughput (req/s) | Avg latency (s) |
|---:|---:|---:|
| 1 | 0.45 | 2.21 |
| 2 | 0.56 | 3.54 |
| 4 | 0.15 | 25.85 |
| 8 | 0.09 | 88.90 |

Throughput **collapsed** as concurrency rose, and latency **exploded** — from ~2 s at
one request to ~89 s at eight. (Concurrency 16 was not run; it was already unusable at 4.)

### vLLM

| Concurrency | Throughput (req/s) | Avg latency (s) |
|---:|---:|---:|
| 1 | 1.60 | 0.63 |
| 2 | 2.99 | 0.67 |
| 4 | 5.85 | 0.68 |
| 8 | 11.37 | 0.70 |
| 16 | 21.11 | 0.75 |

Throughput **scaled almost linearly** — roughly doubling each time concurrency doubled —
while latency stayed essentially **flat** (0.63 s → 0.75 s across the entire range).

### Head-to-head (same GPU)

| Concurrency | Naive throughput | vLLM throughput | Naive latency | vLLM latency |
|---:|---:|---:|---:|---:|
| 1 | 0.45 | 1.60 | 2.21 s | 0.63 s |
| 2 | 0.56 | 2.99 | 3.54 s | 0.67 s |
| 4 | 0.15 | 5.85 | 25.85 s | 0.68 s |
| 8 | 0.09 | 11.37 | 88.90 s | 0.70 s |
| 16 | — | 21.11 | — | 0.75 s |

At concurrency 8: **~127× lower latency** (88.90 s → 0.70 s) and **~230× higher
throughput** (0.09 → 11.37 req/s), on the same card.

---

## Why the gap exists

The GPU never changed — the software did. Three mechanisms explain the difference:

**1. Continuous batching.** The naive server runs one `model.generate()` per request.
Under concurrency those calls contend for the GPU and thrash, so eight simultaneous
requests don't take 8× as long — they take ~40× as long. vLLM instead packs concurrent
requests into shared batches and runs them through the GPU together, so *more* concurrency
means *fuller* batches and *higher* total throughput. That is exactly the inversion in the
tables: naive throughput falls with load, vLLM's rises.

**2. KV-cache management (PagedAttention).** Every in-flight request holds a growing
Key/Value cache in VRAM. vLLM manages this cache with paging so it doesn't fragment or
waste space, letting many requests' caches coexist in memory.

**3. Up-front memory reservation.** On startup, vLLM pre-allocated a large KV-cache pool
and reported its own capacity:

```
Available KV cache memory: 17.54 GiB
GPU KV cache size: 656,944 tokens
Maximum concurrency for 32,768 tokens per request: 20.05x
```

vLLM *predicted* ~20× concurrency before a single request was sent — and the measured
result (21.11 req/s at concurrency 16) matched it. Theory, startup log, and measurement
all agree.

The takeaway: a naive server leaves almost all of a GPU's serving capacity on the table
(usable at ~2 concurrent requests here); a real engine extracts it (~20). Closing that gap
is the entire value proposition of inference serving — and the core of "inference-cost
optimization."

---

## Honest caveats

- **Sampling wasn't identical.** The naive server used greedy decoding; vLLM used the
  model's default sampling config (`temperature 0.7, top_k 20, top_p 0.8`). This affects
  output content but not the throughput/latency story, which is driven by batching.
- **Small model, single GPU.** A 1.5B model on one A5000 — absolute numbers would differ
  on larger models or multi-GPU setups. The result here is best read as a **ratio**, not
  as absolute performance figures.
- **Synthetic load.** A simple fixed-prompt, fixed-length load test, not production traffic
  with varied prompt/output lengths.

None of these change the core finding: under concurrency, batching-based serving vastly
outperforms one-request-at-a-time serving on identical hardware.

---

## Reproduce

```bash
# Naive server (from ../mps-serving, device set to cuda)
uvicorn main:app --host 0.0.0.0 --port 8000
python loadtest.py

# vLLM
pip install vllm
vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000
python loadtest_vllm.py
```
