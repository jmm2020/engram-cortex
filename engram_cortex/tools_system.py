"""
System tools for the engram-cortex MCP server: get_kafka_status.
"""

import json
import os

import mcp.types as types

# Max result size annotation for Claude Code v2.1.91+ (up to 500K allowed)
_RESULT_META = {"anthropic/maxResultSizeChars": 200000}


class SystemContext:
    """Per-launch dependencies for the system handlers (no closures).

    Bundles the per-launch dependencies: the Kafka producer (or None),
    whether Kafka is enabled, and the Memgraph URI the server was
    launched with.
    """

    def __init__(self, kafka_producer, enable_kafka, memgraph_uri):
        self.kafka_producer = kafka_producer
        self.enable_kafka = enable_kafka
        self.memgraph_uri = memgraph_uri


# Tool schemas

TOOLS = [
    types.Tool(
        name="get_kafka_status",
        description="""Report the live Kafka event-fan-out state of this engram cortex.

Purpose: introspection/diagnostic — confirms whether lifecycle events (from
create_memory / update_memory / search) are being published, and to where. It
never mutates memories and takes no arguments.

Use when: debugging why consumers see no events, verifying external wiring before
relying on Kafka-driven pipelines, or confirming the server's Memgraph/bootstrap
endpoints.

Returns (JSON text): {kafka_enabled: bool, producer_status:
"connected"|"disconnected", memgraph_uri: str, bootstrap_servers: str,
producer_metrics?: object (present only when connected)}. If kafka_enabled is
false, event fan-out is off and producer_status will be "disconnected".
If you need to search memories, use hybrid_search_memories instead — this tool
only reports integration health, not memory contents.""",
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
    ),
]


# Handlers


async def _get_kafka_status(ctx: SystemContext, arguments: dict, start_time: float) -> types.CallToolResult:
    status = {
        "kafka_enabled": ctx.enable_kafka,
        "producer_status": "connected" if ctx.kafka_producer else "disconnected",
        "memgraph_uri": ctx.memgraph_uri,
        "bootstrap_servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
    }

    if ctx.kafka_producer:
        status["producer_metrics"] = ctx.kafka_producer.get_metrics()

    return types.CallToolResult(
        content=[
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "success": True,
                        "tool": "get_kafka_status",
                        "status": status,
                        "note": "Kafka integration status",
                    },
                    indent=2,
                    default=str,
                ),
            }
        ],
        _meta=_RESULT_META,
    )



HANDLERS = {
    "get_kafka_status": _get_kafka_status,
}
