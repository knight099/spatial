"""A signpost. The desk's memory moved to `core.agent.memory` in Stage 9.

This package held `SpatialMemory` — a dict of `datetime`-stamped records, no port, no bounds,
no attribution and no way to forget anything. Stage 9 needed all four, so rather than build a
second store beside it, its one concept became `MemoryKind.spatial` on
`core.agent.memory.MemoryRecord` and the module was deleted. Nothing imported it but this file.

The re-export stays so that `from core.memory import MemoryStore` reaches the one store rather
than a stale one. `tests/test_stage9_memory.py::test_the_legacy_spatial_memory_is_resolved`
asserts both halves: the old module is gone, and this name resolves to the new store.
"""

from core.agent.memory import Authorship, MemoryKind, MemoryRecord, MemoryStore

__all__ = ["Authorship", "MemoryKind", "MemoryRecord", "MemoryStore"]
