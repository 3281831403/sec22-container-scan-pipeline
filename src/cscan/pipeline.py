"""Pipeline: the entry point that wires intake, index, cache, query, report.

Contract
--------
``Pipeline()``
    Empty model.

``Pipeline.ingest(rows) -> {"accepted": int, "rejected": int}``
    Normalises a batch once and folds the accepted observations into the
    index.  Refused rows never touch the index or the snapshot.

``Pipeline.query(rows) -> [hit, ...]``
    Returns one decision per valid query row; malformed query rows are
    skipped and counted as ``queries_rejected``.

``Pipeline.snapshot() -> bytes``
    One compact, order-independent byte string for the whole model state.

``Pipeline.metrics() -> dict``
    Counter mapping.

``Pipeline.report(truth=None) -> dict``
    :func:`cscan.report.build` over the last decisions.

``run(rows, queries, truth=None) -> {"decisions", "report", "snapshot",
"bytes"}``
    One-shot helper used by the checks and by ``tools/bench.py``.
"""

from __future__ import annotations

import struct

from . import cache as cache_module
from . import index as index_module
from . import ingest
from . import query as query_module
from . import report as report_module

HEADER = b"CNP1"
_VERSION = 2


class Pipeline:
    """Model state for one container-scan corpus."""

    def __init__(self):
        self._index = index_module.Index()
        self._cache = cache_module.Cache(self._index)
        self._meter = {}
        self._hits = []

    @property
    def index(self):
        return self._index

    @property
    def cache(self):
        return self._cache

    def ingest(self, rows):
        rows = list(rows)
        batch = ingest.ingest_batch(rows, self._meter)
        # The index is about to grow: every cached counter would go stale.
        self._cache.clear()
        for record in batch["accepted"]:
            self._index.add(record, self._meter)
        ingest.bump(self._meter, "rows_seen", len(rows))
        ingest.bump(self._meter, "accepted", len(batch["accepted"]))
        ingest.bump(self._meter, "rejected", len(batch["rejected"]))
        return {"accepted": len(batch["accepted"]),
                "rejected": len(batch["rejected"])}

    def query(self, rows):
        rows = list(rows)
        self._hits = query_module.decide(self._index, self._cache,
                                         rows, self._meter)
        answered = len(self._hits)
        ingest.bump(self._meter, "queries_seen", len(rows))
        ingest.bump(self._meter, "queries_answered", answered)
        return self._hits

    def metrics(self):
        return dict(self._meter)

    def snapshot(self):
        """Index cells plus the cache residents, both order independent."""
        index_blob = self._index.encode_payload()
        cache_blob = self._cache.encode_payload()
        return HEADER + struct.pack(
            "<III", _VERSION, len(index_blob), len(cache_blob)
        ) + index_blob + cache_blob

    @classmethod
    def restore(cls, data):
        """Inverse of :meth:`snapshot`; returns an empty-history pipeline."""
        if not data.startswith(HEADER):
            raise ValueError("bad snapshot header")
        offset = len(HEADER)
        version, index_len, cache_len = struct.unpack_from("<III", data, offset)
        offset += 12
        if version != _VERSION:
            raise ValueError("unsupported snapshot version %d" % version)
        index_blob = data[offset:offset + index_len]
        offset += index_len
        cache_blob = data[offset:offset + cache_len]
        if offset + cache_len != len(data):
            raise ValueError("trailing bytes in snapshot")
        pipe = cls()
        pipe._index = index_module.Index.decode_payload(index_blob)
        pipe._cache = cache_module.Cache.decode_payload(cache_blob, pipe._index)
        return pipe

    def report(self, truth=None):
        return report_module.build(self._hits, truth, self._meter,
                                   entries=self._index.entries(),
                                   snapshot=self.snapshot())


def run(rows, queries, truth=None):
    """Ingest a batch, answer the queries and summarise one run."""
    pipe = Pipeline()
    pipe.ingest(rows)
    hits = pipe.query(queries)
    snapshot = pipe.snapshot()
    summary = report_module.build(hits, truth, pipe.metrics(),
                                  entries=pipe.index.entries(),
                                  snapshot=snapshot)
    return {"decisions": hits, "report": summary,
            "snapshot": snapshot, "bytes": len(snapshot)}
