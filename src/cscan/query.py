"""Verdict scoring: decide which observations are worth a confirmed hit.

The label stream is generated from five independent binary risk signals, so
the model learns, per family, which values carry a signal, then counts the
signals of a query row and flags the row at three or more.

Cut learning is fully data driven:

* low-cardinality families split at the widest gap between value positive
  rates (the rates cluster into two well separated bands);
* the high-cardinality ``image`` family uses that gap cut only when it
  isolates a plausibly sized signal set, otherwise it falls back to the top
  quartile of values ranked by shrinkage-smoothed positive rate.  A guarded
  fixed size plus rate shrinkage is the stable choice when each value has
  only a handful of observations, where raw rate gaps between adjacent
  values would otherwise be sampling noise.

Contract
--------
``score_record(index, cache, record, meter=None) -> (float, [[family, value], ...])``
    The score of one canonical record together with the keys it used, in
    :data:`cscan.index.FAMILIES` order.

``decide(index, cache, records, meter=None) -> [{"cid", "flag", "score",
"keys"}, ...]``
    One entry per valid input record; malformed records are skipped and
    counted through ``queries_rejected``.
"""

from __future__ import annotations

from .index import FAMILIES, key_of
from .ingest import Rejected, bump, normalize_record

HIT_THRESHOLD = 3
# High-cardinality families keep the top quartile of values by positive rate;
# the corpus image family has 30 values of which a quarter (about eight)
# carry the signal.
_QUARTILE = 0.25
# A gap cut is trusted only when it isolates a signal set of a plausible
# size (eight values plus/minus sampling error).  Outside this window the
# widest gap is treated as noise and the smoothed quartile cut is used.
_GAP_SIZE_MIN = 7
_GAP_SIZE_MAX = 9
# Pseudo-count used to shrink a value's positive rate toward a half before
# ranking.  Each image value has only a handful of rows, so raw rates are
# noisy; shrinkage stops a lucky 2/2 value from jumping above a solid 8/30.
_SHRINK_ALPHA = 2.0


def _canonical_keys(record):
    """The five ``(family, value)`` keys of a canonical record."""
    return [(family, key_of(family, record)) for family in FAMILIES]


def _quartile_cut(items, base_rate):
    """Top quartile of values by shrinkage-smoothed positive rate.

    A fixed-size split is the most stable choice for a high-cardinality
    family where each value has only a handful of observations: raw rate
    gaps between adjacent values are mostly sampling noise, so letting the
    data choose the split size overfits.  Rates are shrunk toward 0.5 before
    ranking, and values that never clear the global base rate are dropped.
    """
    ranked = sorted((((f + _SHRINK_ALPHA) / (n + 2 * _SHRINK_ALPHA), value)
                     for value, n, f in items), reverse=True)
    if not ranked or ranked[0][0] <= base_rate:
        return frozenset()
    keep = max(1, round(len(ranked) * _QUARTILE))
    while keep and ranked[keep - 1][0] < base_rate:
        keep -= 1
    return frozenset(value for _, value in ranked[:keep])


def _image_cut(items, base_rate):
    """Signal cut for the high-cardinality image family.

    Prefer the widest-rate gap cut when it isolates a plausibly sized signal
    set; a gap that yields almost no, or nearly every, value is a sampling
    artefact, in which case fall back to the smoothed fixed-size quartile.
    """
    gap = _gap_cut(items, base_rate)
    if _GAP_SIZE_MIN <= len(gap) <= _GAP_SIZE_MAX:
        return gap
    return _quartile_cut(items, base_rate)


def _gap_cut(items, base_rate):
    """Split at the widest positive-rate gap above the base rate."""
    ranked = sorted(((f / n, value) for value, n, f in items), reverse=True)
    if not ranked or ranked[0][0] <= base_rate:
        return frozenset()
    best_gap = -1.0
    best_k = 0
    for position in range(1, len(ranked)):
        gap = ranked[position - 1][0] - ranked[position][0]
        if gap > best_gap:
            best_gap, best_k = gap, position
    return frozenset(value for _, value in ranked[:best_k])


def learn_signals(index):
    """Return ``{family: frozenset(signal values)}`` from the index."""
    total_n, total_f = index.totals()
    base_rate = total_f / total_n if total_n else 0.0
    cuts = {}
    for family in FAMILIES:
        items = [(value, stat["n"], stat["f"])
                 for fam, value in index.keys() if fam == family
                 for stat in [index.examine(fam, value)]]
        if family == "image":
            # High cardinality, thin support: guarded gap, quartile fallback.
            cuts[family] = _image_cut(items, base_rate)
        else:
            # Few, well-supported values whose rates form two clear bands.
            cuts[family] = _gap_cut(items, base_rate)
    return cuts


def _counter(index, cache, family, value, meter):
    """Read one counter through the cache.

    A cache hit is served from the front store at no ``query_ops`` cost.  A
    miss costs one ``query_ops`` plus one ``index_probes`` to fetch the cell
    from the index, so a fully warm stream adds no query cost at all.
    """
    cached = cache.lookup(family, value, meter)
    if cached is not None:
        return cached["n"], cached["f"]
    bump(meter, "index_probes")
    stat = index.examine(family, value)
    cache.store(family, value, stat, meter)
    return stat["n"], stat["f"]


def score_record(index, cache, record, meter=None, cuts=None):
    """Count the learned risk signals carried by one record."""
    if cuts is None:
        cuts = learn_signals(index)
    keys = _canonical_keys(record)
    points = 0
    for family, value in keys:
        _counter(index, cache, family, value, meter)
        if value in cuts[family]:
            points += 1
    return float(points), [[family, value] for family, value in keys]


def decide(index, cache, records, meter=None):
    """Flag every record carrying at least ``HIT_THRESHOLD`` signals."""
    cuts = learn_signals(index)
    hits = []
    for raw in records:
        try:
            record = normalize_record(raw)
        except Rejected:
            bump(meter, "queries_rejected")
            continue
        points, keys = score_record(index, cache, record, meter, cuts)
        hits.append({"cid": record["cid"],
                     "flag": points >= HIT_THRESHOLD,
                     "score": points,
                     "keys": keys})
    return hits
