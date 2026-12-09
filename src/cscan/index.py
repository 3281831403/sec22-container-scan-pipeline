"""Container scan index: per-key sighting and confirmed-hit counters.

Contract
--------
``FAMILIES``
    Ordered tuple of attribute families: the four observed attributes
    followed by ``band``, a bucket derived from ``score``.

``band_of(score) -> str`` and ``key_of(family, record) -> str``
    Map a canonical observation to the value used for one family.

``Index.add(record, meter=None) -> None``
    Fold one canonical record into the counters, one ``index_ops`` unit per
    family.

``Index.examine(family, value, meter=None) -> {"n": int, "f": int}``
    Sighting and confirmed counts for that key, ``{"n": 0, "f": 0}`` when the
    key was never seen.

``Index.prior() -> float``
    Baseline confirmed rate for the scoring model.

``Index.entries() -> int`` and ``Index.keys() -> [(family, value), ...]``
    Current footprint of the counters, sorted and therefore order-free.

``Index.dump() -> bytes`` / ``Index.load(data) -> Index``
    Compact, order-independent encoding of the counters.
"""

from __future__ import annotations

import struct

from .ingest import F1, F2, F3, F4, bump

FAMILIES = (F1, F2, F3, F4, "band")
FIELD = {F1: F1, F2: F2, F3: F3, F4: F4}
SCORE_BANDS = (40, 70, 90)
HEADER = b"CNX2"
_VERSION = 2


def band_of(score):
    """Bucket a score into one of ``g0``..``g3``."""
    for position, edge in enumerate(SCORE_BANDS):
        if score < edge:
            return "g" + str(position)
    return "g3"


def key_of(family, record):
    """Value of ``family`` for a canonical record."""
    if family == "band":
        return band_of(record["score"])
    return record[FIELD[family]]


class Index:
    """Counters keyed by ``(family, value)`` over the five families."""

    def __init__(self):
        self._stats = {}
        self._total_n = 0
        self._total_f = 0
        self._revision = 0

    @property
    def revision(self):
        """Monotonic version bumped on every mutating batch."""
        return self._revision

    def totals(self):
        """Return ``(sightings, confirmed)`` over every folded record."""
        return self._total_n, self._total_f

    def add(self, record, meter=None):
        """Fold one already-canonical record into the counters."""
        label = record.get("label", 0)
        if not isinstance(label, int) or isinstance(label, bool):
            label = 0
        self._total_n += 1
        self._total_f += label
        for family in FAMILIES:
            bump(meter, "index_ops")
            value = key_of(family, record)
            cell = self._stats.get((family, value))
            if cell is None:
                cell = [0, 0]
                self._stats[(family, value)] = cell
            cell[0] += 1
            cell[1] += label
        self._revision += 1

    def examine(self, family, value, meter=None):
        cell = self._stats.get((family, value))
        if cell is None:
            return {"n": 0, "f": 0}
        return {"n": int(cell[0]), "f": int(cell[1])}

    def prior(self):
        if self._total_n == 0:
            return 0.0
        return self._total_f / self._total_n

    def cells(self):
        """Sorted ``[(family, value, n, f), ...]`` — order independent."""
        return [(family, value, cell[0], cell[1])
                for (family, value), cell in sorted(self._stats.items())]

    def entries(self):
        return len(self._stats)

    def keys(self):
        return sorted(self._stats)

    def encode_payload(self):
        """Header-free body, shared by :meth:`dump` and the pipeline snapshot."""
        parts = [struct.pack("<II", _VERSION, self._revision),
                 struct.pack("<II", self._total_n, self._total_f),
                 struct.pack("<H", len(self._stats))]
        for family, value, n, f in self.cells():
            family_id = FAMILIES.index(family)
            encoded = value.encode("utf-8")
            parts.append(struct.pack("<BB", family_id, len(encoded)))
            parts.append(encoded)
            # Cell counts stay well inside 16 bits on every supported scale.
            parts.append(struct.pack("<HH", n, f))
        return b"".join(parts)

    def dump(self, meter=None):
        return HEADER + self.encode_payload()

    @classmethod
    def decode_payload(cls, data):
        offset = 0
        version, revision = struct.unpack_from("<II", data, offset)
        offset += 8
        if version != _VERSION:
            raise ValueError("unsupported index version %d" % version)
        total_n, total_f = struct.unpack_from("<II", data, offset)
        offset += 8
        (count,) = struct.unpack_from("<H", data, offset)
        offset += 2
        instance = cls()
        for _ in range(count):
            family_id, width = struct.unpack_from("<BB", data, offset)
            offset += 2
            value = data[offset:offset + width].decode("utf-8")
            offset += width
            n, f = struct.unpack_from("<HH", data, offset)
            offset += 4
            instance._stats[(FAMILIES[family_id], value)] = [int(n), int(f)]
        instance._total_n = int(total_n)
        instance._total_f = int(total_f)
        instance._revision = int(revision)
        if offset != len(data):
            raise ValueError("trailing bytes in index payload")
        return instance

    @classmethod
    def load(cls, data):
        if not data.startswith(HEADER):
            raise ValueError("bad index header")
        return cls.decode_payload(data[len(HEADER):])
