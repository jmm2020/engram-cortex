"""Shared helpers for the engram-cortex eval/learning scripts.

All graph access goes through here. Defaults point at MEMGRAPH_URI
(bolt://localhost:7687) and every query issued by these scripts is
read-only until a stage explicitly applies writes (marker-tagged).
"""

from __future__ import annotations

import os

from neo4j import GraphDatabase

DEFAULT_URI = os.environ.get("MEMGRAPH_URI", "bolt://localhost:7687")
DEFAULT_USER = os.environ.get("MEMGRAPH_USER", "memgraph")
DEFAULT_PASS = os.environ.get("MEMGRAPH_PASSWORD", "memgraph")


def connect(uri: str | None = None):
    """Bolt driver to the memory store. Callers must state intent; nothing here writes."""
    return GraphDatabase.driver(uri or DEFAULT_URI, auth=(DEFAULT_USER, DEFAULT_PASS))


def run_ro(driver, query: str, **params) -> list[dict]:
    """Run a read-only query, return list of dicts. Enforced via session(default_access_mode='READ')."""
    with driver.session(default_access_mode="READ") as s:
        return [dict(r) for r in s.run(query, **params)]
