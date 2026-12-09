"""Reporting: fold decisions and counters into one summary mapping.

Contract
--------
``FIELDS``
    Every name :func:`build` is expected to carry.

``build(hits, truth=None, metrics=None, entries=None) -> dict``
    ``truth`` maps ``cid`` to ``0``/``1``; ``metrics`` is the pipeline
    counter mapping; ``entries`` is the current index footprint.  All 22
    fields are always present, defaulting to zero when unknown.

``render(summary) -> str``
    One line per field, in field order, stable given the same mapping.
"""

from __future__ import annotations

import hashlib

FIELDS = (
    "rows_seen", "accepted", "rejected",
    "queries_seen", "queries_answered", "queries_rejected",
    "flagged", "true_positives", "false_positives", "false_negatives",
    "true_negatives", "recall", "precision", "f1",
    "ingest_ops", "index_ops", "query_ops",
    "cache_hits", "cache_misses", "index_probes",
    "entries", "digest",
)


def build(hits, truth=None, metrics=None, entries=0, snapshot=b""):
    """Build the operational summary for ``hits``.

    The 22 :data:`FIELDS` are always present.  When ``snapshot`` is supplied
    the mapping also carries ``bytes``, the on-wire model size.
    """
    metrics = metrics or {}
    truth = truth or {}
    digest = hashlib.sha256(
        "|".join("%s:%d" % (hit["cid"], 1 if hit.get("flag") else 0)
                 for hit in hits).encode("utf-8")
    ).hexdigest()

    flagged = true_positives = false_positives = 0
    false_negatives = true_negatives = 0
    for hit in hits:
        is_flagged = bool(hit.get("flag"))
        wanted = int(truth.get(hit["cid"], 0))
        if is_flagged:
            flagged += 1
        if is_flagged and wanted:
            true_positives += 1
        elif is_flagged:
            false_positives += 1
        elif wanted:
            false_negatives += 1
        else:
            true_negatives += 1

    recall = (true_positives / (true_positives + false_negatives)
              if true_positives + false_negatives else 0.0)
    precision = (true_positives / (true_positives + false_positives)
                 if true_positives + false_positives else 0.0)
    f1 = (0.0 if recall + precision == 0.0
          else 2.0 * recall * precision / (recall + precision))

    values = {
        "rows_seen": metrics.get("rows_seen", 0),
        "accepted": metrics.get("accepted", 0),
        "rejected": metrics.get("rejected", 0),
        "queries_seen": metrics.get("queries_seen", 0),
        "queries_answered": metrics.get("queries_answered", 0),
        "queries_rejected": metrics.get("queries_rejected", 0),
        "flagged": flagged,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_negatives": true_negatives,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "ingest_ops": metrics.get("ingest_ops", 0),
        "index_ops": metrics.get("index_ops", 0),
        "query_ops": metrics.get("query_ops", 0),
        "cache_hits": metrics.get("cache_hits", 0),
        "cache_misses": metrics.get("cache_misses", 0),
        "index_probes": metrics.get("index_probes", 0),
        "entries": entries,
        "digest": digest,
    }
    summary = {name: values[name] for name in FIELDS}
    if snapshot:
        summary["bytes"] = len(snapshot)
    return summary


def render(summary):
    """Render a summary as text, one stable line per field."""
    return "\n".join("%s=%s" % (name, summary.get(name)) for name in FIELDS)
