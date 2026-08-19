# mps-serving

A from-scratch LLM inference service built to understand the serving stack from the ground up — no serving framework, just the raw pipeline wired by hand.

## What it does

Serves an open LLM (Qwen2.5-1.5B-Instruct) over HTTP with two endpoints:
- `POST /generate` — returns the full completion
- `POST /generate_stream` — streams tokens as they're generated (typewriter-style)

Built with Hugging Face Transformers, served via FastAPI, running on Apple Silicon's GPU (MPS), and packaged with Docker.

## Architecture

- **model.py** — loads the model/tokenizer onto the MPS device; `generate_reply` (blocking) and `generate_stream` (token-by-token via `TextIteratorStreamer` on a background thread).
- **main.py** — FastAPI wrapper exposing the endpoints. Pure plumbing; all inference logic lives in model.py.
- **Dockerfile** — containerizes the service for portability.

## Running it

```bash
uv sync
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

Then: `curl -X POST http://<host>:8000/generate -H "Content-Type: application/json" -d '{"prompt": "Hello"}'`

## Notes & tradeoffs

- **MPS vs CUDA**: runs on Apple Silicon's GPU natively, but inside Docker there's no GPU passthrough on Apple Silicon, so the containerized version falls back to CPU (slower). Uses `float32` for MPS stability.
- **Memory**: loading the model on CPU in a container needs enough RAM — undersized container memory triggers an OOM kill (exit 137). Fixed by raising Colima's VM memory allocation.
- **Next step**: replace the hand-rolled `generate()` loop with vLLM on a CUDA GPU, and benchmark the two.
