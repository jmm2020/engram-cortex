"""engram-cortex — a synaptic memory cortex.

Graph-native engrams, typed synapses, hybrid recall, and Hebbian
plasticity, served over MCP.
"""

__version__ = "0.3.0"

from .db import MEMORY_TYPE_LABELS, MemgraphDatabase, ParamCoercer
from .search.enhanced_hybrid_search import EnhancedHybridSearchEngine, SearchConfig
from .search.hybrid_search import HybridSearchEngine

__all__ = [
    "MemgraphDatabase",
    "ParamCoercer",
    "MEMORY_TYPE_LABELS",
    "HybridSearchEngine",
    "EnhancedHybridSearchEngine",
    "SearchConfig",
    "__version__",
]