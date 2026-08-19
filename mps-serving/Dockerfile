FROM python:3.12-slim

WORKDIR /app

# Install uv
RUN pip install --no-cache-dir uv

# Copy dependency declarations first (better layer caching)
COPY pyproject.toml uv.lock* ./
RUN uv sync --no-dev

# Copy the application code
COPY model.py main.py ./

# The model downloads at runtime; expose the server port
EXPOSE 8000

# Start the server
CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
