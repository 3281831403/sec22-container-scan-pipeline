"""Pipeline: the entry point that wires intake, index, cache, query, report.

Contract
--------
``Pipeline()``
    Empty model.

``Pipeline.ingest(rows) -> {"accepted": int, "rejected": int}``
    Normalises a batch once and folds the accepted observations into the
    index.  Refused rows are counted and leave no state behind.

``Pipeline.query(rows) -> [hit, ...]``
    Returns one decision per well-formed query row.

``Pipeline.snapshot() -> bytes``
    One byte string for the whole model state.  The snapshot only depends
    on the counters, not on the order the rows arrived in.

``Pipeline.metrics() -> dict``
    Counter mapping.

``Pipeline.report(truth=None) -> dict``
    :func:`cscan.report.build` over the last decisions.

``run(rows, queries, truth=None) -> {"decisions", "report", "snapshot"}``
    One-shot helper used by the checks and by ``tools/bench.py``.
"""

from __future__ import annotations

from . import cache as cache_module
from . import index as index_module
from . import ingest
from . import query as query_module
from . import report as report_module

HEADER = b"CNP1"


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
        for record in batch["accepted"]:
            self._index.add(record, self._meter)
        ingest.bump(self._meter, "rows_seen", len(rows))
        ingest.bump(self._meter, "accepted", len(batch["accepted"]))
        ingest.bump(self._meter, "rejected", len(batch["rejected"]))
        return {"accepted": len(batch["accepted"]), "rejected": len(batch["rejected"])}

    def query(self, rows):
        rows = list(rows)
        self._hits = query_module.decide(self._index, self._cache, rows, self._meter)
        ingest.bump(self._meter, "queries_seen", len(rows))
        ingest.bump(self._meter, "queries_answered", len(self._hits))
        return self._hits

    def metrics(self):
        return dict(self._meter)

    def snapshot(self):
        return HEADER + self._index.dump()

    def report(self, truth=None):
        metrics = self.metrics()
        metrics["entries"] = self._index.entries()
        metrics["bytes"] = len(self.snapshot())
        return report_module.build(self._hits, truth, metrics)


def run(rows, queries, truth=None):
    """Ingest a batch, answer the queries and summarise one run."""
    pipe = Pipeline()
    pipe.ingest(rows)
    hits = pipe.query(queries)
    summary = pipe.report(truth)
    return {"decisions": hits, "report": summary, "snapshot": pipe.snapshot()}
