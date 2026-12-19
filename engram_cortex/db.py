"""
Shared database layer for the engram-cortex MCP server.

MemgraphDatabase (a thin neo4j-driver wrapper that speaks Bolt to Memgraph),
ParamCoercer (robust MCP argument coercion), and MEMORY_TYPE_LABELS.
"""

import json
from typing import Any

from neo4j import GraphDatabase

# Memory type -> node labels. Every engram carries :Memory so default recall sees it.
MEMORY_TYPE_LABELS = {
    "milestone": ["Memory", "Milestone", "Engram"],
    "technical": ["Memory", "Technical", "Engram"],
    "knowledge_reference": ["Memory", "KnowledgeReference", "Engram"],
    "solution": ["Memory", "Solution", "Engram"],
    "insight": ["Memory", "Insight", "Engram"],
    "breakthrough": ["Memory", "Breakthrough", "Engram"],
    "execution": ["Memory", "Execution", "Engram"],
    "general": ["Memory", "Engram"],
    "problem": ["Memory", "Problem", "Engram"],
    "feedback": ["Memory", "Feedback", "Engram"],
    "session": ["Memory", "SessionSummary", "Engram"],
    "operational": ["Memory", "Operational", "Engram"],
    "decision": ["Memory", "Decision", "Engram"],
    "notification": ["Memory", "Notification", "Engram"],
    # Verbatim conversation records: one per message, ordered by (seq, part)
    # per session. The Memory label includes these in default hybrid search.
    "conversation_message": ["Memory", "ConversationMessage", "Engram"],
    # Graph-native ledger items and distilled wisdom (see ledger.py / eval/consolidate.py)
    "action_item": ["Memory", "ActionItem", "Engram"],
    "observation": ["Memory", "Observation", "Engram"],
    "wisdom": ["Memory", "Wisdom", "Engram"],
    "technical_insight": ["Memory", "Insight", "Engram"],
    # Legacy aliases — map to canonical on write
    "technical_solution": ["Memory", "Solution", "Engram"],
    "knowledge_gap": ["Memory", "Engram"],
    "reflection": ["Memory", "Insight", "Engram"],
    "operational_lesson": ["Memory", "Operational", "Engram"],
}


class ParamCoercer:
    """
    Robust parameter coercion for MCP tool arguments.

    Handles MCP clients that serialize typed parameters (numbers, arrays,
    booleans) as strings. Also handles None, missing values, and edge cases.

    Strategies:
    1. Type detection - check if already correct type
    2. String coercion - parse strings to target type
    3. JSON parsing - handle stringified arrays/objects
    4. Default fallback - use safe defaults on failure
    """

    @staticmethod
    def to_number(value: Any, default: float = 0.0, min_val: float = None, max_val: float = None) -> float:
        """Coerce value to number with optional bounds."""
        if value is None:
            return default
        if isinstance(value, (int, float)):
            result = float(value)
        elif isinstance(value, str):
            try:
                # Handle common string formats
                cleaned = value.strip().lower()
                if cleaned in ("", "none", "null"):
                    return default
                result = float(cleaned)
            except (ValueError, TypeError):
                return default
        else:
            return default

        # Apply bounds
        if min_val is not None:
            result = max(result, min_val)
        if max_val is not None:
            result = min(result, max_val)
        return result

    @staticmethod
    def to_int(value: Any, default: int = 0, min_val: int = None, max_val: int = None) -> int:
        """Coerce value to integer with optional bounds."""
        return int(
            ParamCoercer.to_number(
                value,
                float(default),
                float(min_val) if min_val is not None else None,
                float(max_val) if max_val is not None else None,
            )
        )

    @staticmethod
    def to_bool(value: Any, default: bool = False) -> bool:
        """Coerce value to boolean."""
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            cleaned = value.strip().lower()
            if cleaned in ("true", "1", "yes", "on", "enabled"):
                return True
            if cleaned in ("false", "0", "no", "off", "disabled", "", "none", "null"):
                return False
        return default

    @staticmethod
    def to_list(value: Any, default: list = None) -> list:
        """Coerce value to list, parsing JSON strings if needed."""
        if default is None:
            default = []
        if value is None:
            return default
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned or cleaned.lower() in ("none", "null", "[]"):
                return default
            # Try JSON parsing
            if cleaned.startswith("["):
                try:
                    parsed = json.loads(cleaned)
                    if isinstance(parsed, list):
                        return parsed
                except (json.JSONDecodeError, TypeError):
                    pass
            # Single value -> list
            return [cleaned]
        # Try converting iterables
        try:
            return list(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def to_string(value: Any, default: str = "") -> str:
        """Coerce value to string."""
        if value is None:
            return default
        if isinstance(value, str):
            return value
        return str(value)

    @staticmethod
    def to_dict(value: Any, default: dict = None) -> dict:
        """Coerce value to dict, parsing JSON strings if needed."""
        if default is None:
            default = {}
        if value is None:
            return default
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned or cleaned.lower() in ("none", "null", "{}"):
                return default
            if cleaned.startswith("{"):
                try:
                    parsed = json.loads(cleaned)
                    if isinstance(parsed, dict):
                        return parsed
                except (json.JSONDecodeError, TypeError):
                    pass
        return default


class MemgraphDatabase:
    """Simple Memgraph connection manager"""

    def __init__(self, uri: str, username: str = "memgraph", password: str = "memgraph"):
        self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self.uri = uri
        # Test connection (non-blocking - will retry on first query if failed)
        try:
            with self.driver.session() as session:
                session.run("RETURN 1")
            # Suppress logging that may interfere with MCP protocol
            # print(f"✅ Connected to Memgraph at {uri}", file=sys.stderr)
        except Exception:
            # Suppress logging that may interfere with MCP protocol
            # print(f"⚠️ Initial Memgraph connection failed at {uri}: {e}", file=sys.stderr)
            # print(f"   Server will continue - connection will be retried on first query", file=sys.stderr)
            pass

    def close(self):
        if self.driver:
            self.driver.close()

    def execute_query(self, query: str, **params) -> list[dict[str, Any]]:
        """Execute Memgraph query and return results"""
        with self.driver.session() as session:
            result = session.run(query, **params)
            return [self._serialize_record(dict(record)) for record in result]

    def _serialize_record(self, record: dict[str, Any]) -> dict[str, Any]:
        """Convert Neo4j/Memgraph types to JSON-serializable types"""
        from datetime import datetime as dt

        from neo4j.time import DateTime as Neo4jDateTime

        def convert_value(val):
            if val is None:
                return None
            # Handle Neo4j DateTime
            if hasattr(val, "to_native"):
                return val.to_native().isoformat()
            # Handle Neo4j DateTime directly
            if isinstance(val, Neo4jDateTime):
                return val.isoformat()
            # Handle Python datetime
            if isinstance(val, dt):
                return val.isoformat()
            # Handle dicts recursively
            if isinstance(val, dict):
                return {k: convert_value(v) for k, v in val.items()}
            # Handle lists recursively
            if isinstance(val, list):
                return [convert_value(item) for item in val]
            return val

        return {k: convert_value(v) for k, v in record.items()}
