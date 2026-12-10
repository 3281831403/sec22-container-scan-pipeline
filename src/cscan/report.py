"""Reporting: fold decisions and counters into one summary mapping.

Contract
--------
``FIELDS``
    Every name :func:`build` is expected to carry.

``build(hits, truth=None, metrics=None) -> dict``
    ``truth`` maps ``cid`` to ``0``/``1``; ``metrics`` is the pipeline
    counter mapping.  The confusion matrix, ``recall``/``precision``/``f1``
    and the operational counters all come from the same inputs, so the
    fields agree with each other (``flagged == true_positives +
    false_positives`` and so on).

``render(summary) -> str``
    One line per field, stable given the same mapping.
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

_COUNTERS = (
    "rows_seen", "accepted", "rejected",
    "queries_seen", "queries_answered", "queries_rejected",
    "ingest_ops", "index_ops", "query_ops",
    "cache_hits", "cache_misses", "index_probes",
    "entries",
)


def build(hits, truth=None, metrics=None):
    """Build the operational summary for ``hits``."""
    metrics = metrics or {}
    truth = truth or {}
    digest = hashlib.sha256(
        "|".join("%s:%d" % (hit["cid"], 1 if hit.get("flag") else 0) for hit in hits).encode("utf-8")
    ).hexdigest()
    flagged = 0
    tp = fp = fn = tn = 0
    for hit in hits:
        wanted = 1 if truth.get(hit["cid"], 0) else 0
        if hit.get("flag"):
            flagged += 1
            if wanted:
                tp += 1
            else:
                fp += 1
        elif wanted:
            fn += 1
        else:
            tn += 1
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 0.0 if recall + precision == 0.0 else 2.0 * recall * precision / (recall + precision)
    summary = {name: int(metrics.get(name, 0)) for name in _COUNTERS}
    summary.update({
        "flagged": flagged,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "digest": digest,
    })
    if "bytes" in metrics:
        summary["bytes"] = int(metrics["bytes"])
    return summary


def render(summary):
    """Render a summary as text."""
    return "\n".join("%s=%s" % (name, summary.get(name)) for name in sorted(summary))
