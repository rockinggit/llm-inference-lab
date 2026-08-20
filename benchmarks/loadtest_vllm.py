"""
Load test for the vLLM OpenAI-compatible server.

Identical to loadtest.py except it hits vLLM's /v1/completions endpoint
(needs a "model" field, uses "max_tokens" instead of "max_new_tokens"),
so the naive-vs-vLLM comparison is apples-to-apples: same concurrency
levels, same measurements, same GPU.

Usage:
    pip install aiohttp
    vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000
    python loadtest_vllm.py
"""
import asyncio
import time
import aiohttp

URL = "http://localhost:8000/v1/completions"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPT = "Write a short paragraph about the ocean."


async def one_request(session):
    t0 = time.time()
    payload = {"model": MODEL, "prompt": PROMPT, "max_tokens": 100}
    async with session.post(URL, json=payload) as r:
        await r.json()
    return time.time() - t0


async def run(concurrency, total):
    async with aiohttp.ClientSession() as session:
        t0 = time.time()
        results = []
        for i in range(0, total, concurrency):
            batch = [one_request(session) for _ in range(concurrency)]
            results += await asyncio.gather(*batch)
        wall = time.time() - t0
    print(
        f"concurrency={concurrency:3d} | requests={total} | "
        f"wall={wall:6.2f}s | throughput={total / wall:5.2f} req/s | "
        f"avg_latency={sum(results) / len(results):5.2f}s"
    )


async def main():
    for c in [1, 2, 4, 8, 16]:
        await run(c, total=c * 4)


asyncio.run(main())
