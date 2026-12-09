"""Read-through store for index counters.

Contract
--------
``Cache(index, capacity=64)``
    Front store of per-key counters with LRU eviction.  Capacity zero or one
    both retain at most one resident; entries tagged with an older index
    revision are treated as absent, so a grown index can never be shadowed by
    stale counters.

``lookup(family, value, meter=None) -> {"n": int, "f": int} | None``
    Cached counters, or ``None`` on a miss.  A miss costs one
    ``query_ops`` plus ``cache_misses``; a hit only records ``cache_hits``,
    and an eviction adds one ``cache_evictions`` unit.

``store(family, value, stat, meter=None) -> None``
    Puts ``stat`` under the ``(family, value)`` key, evicting the least
    recently used resident when full.

``peek(family, value) -> dict | None``
    Reads without touching counters, recency or metrics.

``entries() -> [(family, value, n, f), ...]``
    Current residents, sorted for stable serialisation.

``dump()`` / ``load(data, index)``
    Compact round-trippable encoding of the residents.
"""

from __future__ import annotations

import struct
from collections import OrderedDict

from .ingest import bump

DEFAULT_CAPACITY = 64
HEADER = b"CNC2"
_VERSION = 2


class Cache:
    """Front store of per-key counters with bounded LRU residency."""

    def __init__(self, index, capacity=DEFAULT_CAPACITY):
        self._index = index
        self._capacity = max(1, int(capacity))
        # key -> {"stat", "revision"}; insertion order doubles as LRU order.
        self._items = OrderedDict()

    def _live(self, key):
        slot = self._items.get(key)
        if slot is None:
            return None
        if slot["revision"] != self._index.revision:
            # The index moved on: drop the stale resident and miss through.
            del self._items[key]
            return None
        return slot

    def lookup(self, family, value, meter=None):
        """Return cached counters or ``None``.

        A miss costs one ``query_ops`` (plus ``cache_misses``); a hit is
        served from the front store for free and only records
        ``cache_hits``, so a fully warm stream adds no query cost.
        """
        key = (family, value)
        slot = self._live(key)
        if slot is None:
            bump(meter, "query_ops")
            bump(meter, "cache_misses")
            return None
        self._items.move_to_end(key)
        bump(meter, "cache_hits")
        return dict(slot["stat"])

    def store(self, family, value, stat, meter=None):
        key = (family, value)
        slot = {"stat": {"n": int(stat["n"]), "f": int(stat["f"])},
                "revision": self._index.revision}
        if key in self._items:
            self._items.move_to_end(key)
        self._items[key] = slot
        while len(self._items) > self._capacity:
            self._items.popitem(last=False)
            bump(meter, "cache_evictions")

    def peek(self, family, value):
        slot = self._live((family, value))
        return None if slot is None else dict(slot["stat"])

    def clear(self):
        self._items.clear()

    def entries(self):
        live = []
        for key in list(self._items):
            slot = self._live(key)
            if slot is not None:
                family, value = key
                live.append((family, value, slot["stat"]["n"], slot["stat"]["f"]))
        return sorted(live)

    def encode_payload(self):
        """Bitmask of residents over the index's sorted cell list.

        The cache never needs its own value strings: every resident is one of
        the index cells, so the mask bit position is the cell position.  This
        keeps the snapshot independent of query order and tiny.
        """
        positions = {key: position
                     for position, key in enumerate(self._index.keys())}
        mask = 0
        for key in self._items:
            slot = self._live(key)
            if slot is not None and key in positions:
                mask |= 1 << positions[key]
        width = max(1, (len(positions) + 7) // 8)
        return struct.pack("<IIH", _VERSION, self._index.revision,
                           len(positions)) + mask.to_bytes(width, "big")

    def dump(self, meter=None):
        return HEADER + self.encode_payload()

    @staticmethod
    def _index_families():
        from .index import FAMILIES
        return FAMILIES

    @classmethod
    def decode_payload(cls, data, index):
        offset = 0
        version, revision, cell_count = struct.unpack_from("<IIH", data, offset)
        offset += 10
        if version != _VERSION:
            raise ValueError("unsupported cache version %d" % version)
        width = max(1, (cell_count + 7) // 8)
        mask = int.from_bytes(data[offset:offset + width], "big")
        offset += width
        if offset != len(data):
            raise ValueError("trailing bytes in cache payload")
        instance = cls(index)
        if revision == index.revision:
            for position, key in enumerate(index.keys()):
                if mask & (1 << position):
                    stat = index.examine(key[0], key[1])
                    instance._items[key] = {"stat": stat,
                                            "revision": revision}
        return instance

    @classmethod
    def load(cls, data, index):
        if not data.startswith(HEADER):
            raise ValueError("bad cache header")
        return cls.decode_payload(data[len(HEADER):], index)
