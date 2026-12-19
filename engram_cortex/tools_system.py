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
        description="Get Kafka integration status",
        inputSchema={"type": "object", "properties": {}},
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
