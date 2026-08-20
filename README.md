# llm-inference-lab

Hands-on experiments in LLM inference serving — from a from-scratch FastAPI server to production engines like vLLM.

## Projects

- **[mps-serving](./mps-serving)** — A from-scratch LLM inference service: FastAPI endpoints (standard + streaming), served with Hugging Face Transformers on Apple Silicon (MPS), and containerized with Docker.

- **[benchmarks](./benchmarks)** — naive HF serving vs vLLM under concurrency (~230× throughput difference, explained)


## Focus

Building and understanding the inference-serving stack from the ground up — serving, streaming, containerization, and (next) production engines and performance optimization.

