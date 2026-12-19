#!/usr/bin/env python3
"""engram-cortex MCP server (stdio).

A synaptic memory cortex served over MCP: graph-native engrams in Memgraph,
typed synapses, hybrid recall (BM25 + vector fusion + a dedicated
BM25-seeded association channel), and Hebbian edge plasticity.

Configuration (env-driven; see .env.example):
  MEMGRAPH_URI            bolt://localhost:7687
  MEMGRAPH_USER           memgraph
  MEMGRAPH_PASSWORD       memgraph
  EMBEDDINGS_URL          http://localhost:8082   (OpenAI-compatible, llama.cpp)
  EMBEDDING_MODEL         qwen3-embedding
  EMBEDDINGS_API_KEY      (optional bearer token)
  ENGRAM_BM25_CACHE_DIR   .cache/bm25_cache
  KAFKA_ENABLED           false                   (optional event publishing)
  KAFKA_BOOTSTRAP_SERVERS localhost:9092
  ENGRAM_ENABLE_CROSS_ENCODER  false              (needs sentence-transformers)
  ENGRAM_CORTEX_PRESET    false                   (graduated association feature set)

Run:
  python -m engram_cortex.server
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Allow direct script execution (python engram_cortex/server.py) as well as
# module execution (python -m engram_cortex.server).
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "engram_cortex"

import mcp.server.stdio
import mcp.types as types
from mcp.server import Server

from . import registry, tools_graph, tools_search, tools_system, tools_write
from .db import MemgraphDatabase
from .search.enhanced_hybrid_search import EnhancedHybridSearchEngine, SearchConfig

# Max result size annotation for MCP clients that honor it.
_RESULT_META = {"anthropic/maxResultSizeChars": 200000}

# MAGMA multi-graph memory search (optional; needs httpx)
try:
    from .magma import magma_search as _magma_search

    MAGMA_AVAILABLE = True
except Exception:  # noqa: BLE001
    _magma_search = None
    MAGMA_AVAILABLE = False


def _on(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


async def main():
    """Main MCP server for the engram cortex."""
    memgraph_uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    memgraph_user = os.getenv("MEMGRAPH_USER", "memgraph")
    memgraph_password = os.getenv("MEMGRAPH_PASSWORD", "memgraph")
    enable_kafka = _on("KAFKA_ENABLED")

    db = MemgraphDatabase(memgraph_uri, username=memgraph_user, password=memgraph_password)

    # Hybrid recall engine. Cross-encoder re-ranking is opt-in (it needs
    # sentence-transformers and a model download); the association feature
    # set is opt-in via ENGRAM_CORTEX_PRESET or individual ENGRAM_* flags.
    enhanced_search = None
    try:
        search_config = SearchConfig(
            enable_cross_encoder=_on("ENGRAM_ENABLE_CROSS_ENCODER"),
            enable_llm_rerank=_on("ENGRAM_ENABLE_LLM_RERANK"),
            enable_importance_boost=True,
            enable_recency_boost=True,
        )
        enhanced_search = EnhancedHybridSearchEngine(
            embeddings_url=os.getenv("EMBEDDINGS_URL", "http://localhost:8082"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "qwen3-embedding"),
            cache_dir=os.getenv("ENGRAM_BM25_CACHE_DIR", ".cache/bm25_cache"),
            config=search_config,
        )
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ Hybrid search init failed: {e}", file=sys.stderr)
        enhanced_search = None

    # Optional Kafka producer (mock fallback when unavailable)
    kafka_producer = None
    if enable_kafka:
        try:
            from .events import EngramKafkaProducer

            kafka_producer = EngramKafkaProducer(
                bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ Kafka init failed: {e}", file=sys.stderr)
            enable_kafka = False

    async def publish_event(tool_name: str, arguments: dict, result: dict, duration_ms: float):
        """Lifecycle-event hook. No-op by default; wire a publisher here to
        fan tool calls out to external observers."""
        return None

    write_ctx = tools_write.WriteContext(
        db=db,
        kafka_producer=kafka_producer,
        enable_kafka=enable_kafka,
        publish_event=publish_event,
    )
    search_ctx = tools_search.SearchContext(
        db=db,
        enhanced_search=enhanced_search,
        magma_search=_magma_search,
        magma_available=MAGMA_AVAILABLE,
        kafka_producer=kafka_producer,
        enable_kafka=enable_kafka,
        publish_event=publish_event,
    )
    graph_ctx = tools_graph.GraphContext(
        db=db,
        publish_event=publish_event,
    )
    system_ctx = tools_system.SystemContext(
        kafka_producer=kafka_producer,
        enable_kafka=enable_kafka,
        memgraph_uri=memgraph_uri,
    )

    # Module -> context map for handler dispatch: each handler in
    # registry.HANDLERS belongs to the module it was defined in, and that
    # module's context is what it expects.
    ctx_by_module = {
        tools_write.__name__: write_ctx,
        tools_search.__name__: search_ctx,
        tools_graph.__name__: graph_ctx,
        tools_system.__name__: system_ctx,
    }

    server = Server("engram-cortex")

    @server.list_tools()
    async def handle_list_tools():
        return registry.TOOLS

    @server.call_tool()
    async def handle_call_tool(name: str, arguments: dict[str, Any] | None = None):
        start_time = time.time()
        try:
            handler = registry.HANDLERS.get(name)
            if handler is not None:
                return await handler(ctx_by_module[handler.__module__], arguments or {}, start_time)

            return types.CallToolResult(
                content=[
                    {
                        "type": "text",
                        "text": json.dumps({"success": False, "error": f"Unknown tool: {name}"}, indent=2),
                    }
                ],
                _meta=_RESULT_META,
            )
        except Exception as e:  # noqa: BLE001
            return types.CallToolResult(
                content=[
                    {"type": "text", "text": json.dumps({"success": False, "error": str(e), "tool": name}, indent=2)}
                ],
                _meta=_RESULT_META,
            )

    try:
        async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())
    finally:
        if kafka_producer:
            kafka_producer.close()
        if enhanced_search:
            enhanced_search.close()
        db.close()


def run():
    """Console-script entry point."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except Exception as e:  # noqa: BLE001
        import traceback

        print(f"FATAL ERROR: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    run()