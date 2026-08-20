"""
Load test for the naive Hugging Face FastAPI server (../mps-serving).

Fires requests at rising concurrency levels and reports throughput (req/s)
and average latency (s) at each level. Hits the /generate endpoint.

Usage:
    pip install aiohttp
    python loadtest.py
"""
import asyncio
import time
import aiohttp

URL = "http://localhost:8000/generate"
PROMPT = "Write a short paragraph about the ocean."


async def one_request(session):
    t0 = time.time()
    async with session.post(URL, json={"prompt": PROMPT, "max_new_tokens": 100}) as r:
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
