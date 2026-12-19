"""Optional Kafka event publishing for engram-cortex.

Kafka is OFF by default (KAFKA_ENABLED=false). When enabled, memory
lifecycle events (created / updated / retrieved) are published to a topic
so downstream consumers can react to graph activity. If confluent-kafka
is not installed or the broker is unreachable, a logging mock producer is
used — the memory graph never depends on Kafka being up.

Schemas are plain dataclasses (no pydantic requirement).
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)

try:
    from confluent_kafka import Producer

    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False


class EventType(StrEnum):
    """Memory lifecycle event types."""

    MEMORY_CREATED = "memory_created"
    MEMORY_UPDATED = "memory_updated"
    MEMORY_ENHANCED = "memory_enhanced"
    MEMORY_LINKED = "memory_linked"
    MEMORY_RETRIEVED = "memory_retrieved"


class DomainType(StrEnum):
    """Graph domains."""

    MEMORY = "memory"


@dataclass
class MemoryEvent:
    """A memory lifecycle event. ``content`` is truncated for transport."""

    memory_id: str
    content: str
    importance: float
    memory_type: str
    event_type: EventType = EventType.MEMORY_CREATED
    domain: DomainType = DomainType.MEMORY
    labels: list[str] = field(default_factory=list)
    pagerank_score: float | None = None
    context_tags: list[str] = field(default_factory=list)
    event_id: str = field(
        default_factory=lambda: f"evt_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}")
    timestamp: datetime = field(default_factory=datetime.now)
    source_service: str = "engram-cortex"
    correlation_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.content = (self.content or "")[:5000]
        self.importance = round(max(0.0, min(1.0, float(self.importance))), 3)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        d["event_type"] = str(self.event_type)
        d["domain"] = str(self.domain)
        return d


class _MockProducer:
    """Logging stand-in used when Kafka is unavailable."""

    def produce(self, topic: str, key: bytes, value: bytes, callback=None):
        logger.info("Mock publish to %s: %s...", topic, value[:100])
        if callback:
            msg = type("MockMessage", (), {"topic": lambda self: topic, "partition": lambda self: 0})()
            callback(None, msg)

    def poll(self, timeout: float):
        pass

    def flush(self, timeout: float = 10):
        return 0


class EngramKafkaProducer:
    """Async-friendly Kafka producer with graceful mock fallback."""

    def __init__(self, bootstrap_servers: str = "localhost:9092",
                 topic: str = "engram.memory.events", enable_mock: bool = False):
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.metrics = {"events_published": 0, "events_failed": 0, "last_error": None}
        config = {
            "bootstrap.servers": bootstrap_servers,
            "client.id": "engram-cortex",
            "compression.type": "lz4",
            "batch.size": 16384,
            "linger.ms": 10,
            "acks": "all",
            "retries": 3,
            "retry.backoff.ms": 100,
            "enable.idempotence": True,
            "socket.keepalive.enable": True,
        }
        if enable_mock or not KAFKA_AVAILABLE:
            self.producer = _MockProducer()
            self.is_mock = True
        else:
            try:
                self.producer = Producer(config)
                self.is_mock = False
                logger.info("Kafka producer initialized: %s", bootstrap_servers)
            except Exception as e:  # noqa: BLE001
                logger.warning("Kafka connect failed (%s); using mock producer", e)
                self.producer = _MockProducer()
                self.is_mock = True

    async def publish_event(self, topic: str, event: MemoryEvent) -> bool:
        try:
            value = json.dumps(event.to_dict(), default=str).encode()
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                lambda: self.producer.produce(topic, key=event.memory_id.encode(), value=value),
            )
            self.producer.poll(0)
            self.metrics["events_published"] += 1
            return True
        except Exception as e:  # noqa: BLE001
            self.metrics["events_failed"] += 1
            self.metrics["last_error"] = str(e)
            logger.warning("Kafka publish failed: %s", e)
            return False

    async def publish_memory_event(self, event: MemoryEvent) -> bool:
        return await self.publish_event(self.topic, event)

    def get_metrics(self) -> dict[str, Any]:
        return {**self.metrics, "is_mock": self.is_mock, "bootstrap_servers": self.bootstrap_servers}

    def close(self):
        try:
            self.producer.flush(5)
        except Exception:  # noqa: BLE001
            pass