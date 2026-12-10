"""Read-through store for index counters.

Contract
--------
``Cache(index, capacity=64)``
    Front store of per-key counters with least-recently-used eviction.
    ``capacity`` is clamped to at least one.

``lookup(family, value, meter=None) -> {"n": int, "f": int} | None``
    Cached counters, or ``None`` when the entry is absent.  One
    ``query_ops`` unit per call plus ``cache_hits`` / ``cache_misses``.

``store(family, value, stat, meter=None) -> None``
    Puts ``stat`` under the key, evicting the oldest resident when the
    capacity is exceeded.

``peek(family, value) -> dict | None``
    Reads without touching counters, recency or metrics.

``entries() -> [(family, value, n, f), ...]``
    Current residents, sorted by key.

``dump() -> bytes``
    Encoding of the residents.

The cache tracks :attr:`cscan.index.Index.version`: once the index grows,
every resident is stale, so the store is dropped instead of serving
counters that no longer match the index.
"""

from __future__ import annotations

import json
from collections import OrderedDict

from .ingest import bump

DEFAULT_CAPACITY = 64
HEADER = b"CNC2"
FAMILIES = ("image", "cve", "severity", "distro", "band")


class Cache:
    """Front store of per-key counters."""

    def __init__(self, index, capacity=DEFAULT_CAPACITY):
        self._index = index
        self._capacity = max(1, int(capacity))
        self._items = OrderedDict()
        self._version = getattr(index, "version", 0)

    def _sync(self):
        """Drop every resident when the index moved underneath us."""
        version = getattr(self._index, "version", 0)
        if version != self._version:
            self._items.clear()
            self._version = version

    def lookup(self, family, value, meter=None):
        self._sync()
        bump(meter, "query_ops")
        key = (family, value)
        slot = self._items.get(key)
        if slot is None:
            bump(meter, "cache_misses")
            return None
        self._items.move_to_end(key)
        bump(meter, "cache_hits")
        return slot

    def store(self, family, value, stat, meter=None):
        self._sync()
        key = (family, value)
        self._items[key] = {"n": int(stat["n"]), "f": int(stat["f"])}
        self._items.move_to_end(key)
        while len(self._items) > self._capacity:
            self._items.popitem(last=False)

    def peek(self, family, value):
        self._sync()
        return self._items.get((family, value))

    def clear(self):
        self._items.clear()
        self._version = getattr(self._index, "version", 0)

    def entries(self):
        self._sync()
        return [(family, value, slot["n"], slot["f"])
                for (family, value), slot in sorted(self._items.items())]

    def dump(self, meter=None):
        payload = [list(row) for row in self.entries()]
        return HEADER + json.dumps(payload, separators=(",", ":")).encode("utf-8")

    @classmethod
    def load(cls, index, data, capacity=DEFAULT_CAPACITY):
        if not data.startswith(HEADER):
            raise ValueError("bad cache header")
        payload = json.loads(data[len(HEADER):].decode("utf-8"))
        instance = cls(index, capacity)
        for family, value, n, f in payload:
            instance._items[(family, value)] = {"n": int(n), "f": int(f)}
        return instance
