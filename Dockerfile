# engram-cortex MCP server (stdio). Mirrors the Glama build spec:
# Debian-slim Python image, package install, stdio entry point.
# Memgraph and embeddings are external services (see docker-compose.yml);
# the server starts without them (lazy init) and retries on first query.
FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY engram_cortex ./engram_cortex
RUN pip install --no-cache-dir .

# BM25 cache lives outside the image; mount a volume if persisting.
ENV ENGRAM_BM25_CACHE_DIR=/data/bm25_cache
RUN mkdir -p /data/bm25_cache

CMD ["python", "-m", "engram_cortex.server"]
