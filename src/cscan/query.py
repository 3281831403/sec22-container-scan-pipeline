"""Verdict scoring: decide which observations are worth a confirmed hit.

Contract
--------
``score_record(index, cache, record, meter=None) -> (float, [[family, value], ...])``
    The score of one canonical record together with the keys it used, in
    :data:`cscan.index.FAMILIES` order.  The score is the posterior
    probability that the record's hidden risk points reach the flag
    threshold, fitted from the index counters.

``decide(index, cache, records, meter=None) -> [{"cid", "flag", "score",
"keys"}, ...]``
    One entry per well-formed input record; malformed rows are skipped and
    counted as ``queries_rejected`` without moving the other decisions.

Model
-----
Each family contributes a hidden binary risk point and a record is
confirmed when its points reach ``POINTS_NEEDED``, with label noise on
top.  The per-value point probabilities are fitted with expectation
maximisation over the ingested records (sorted first, so the fit does not
depend on arrival order) and memoised against ``Index.version``.
"""

from __future__ import annotations

import itertools

from .index import FAMILIES, band_of
from .ingest import Rejected, bump, normalize_record

FLAG_BUDGET = 0.5
POINTS_NEEDED = 3
NOISE_START = 0.05
NOISE_MAX = 0.45
Q_FLOOR = 1e-4
SWEEPS = 40
TOLERANCE = 1e-12

_COMBOS = tuple(itertools.product((0, 1), repeat=len(FAMILIES)))
_COMBO_SUMS = tuple(sum(combo) for combo in _COMBOS)


def _points_tuple(record):
    return tuple(record[family] for family in FAMILIES[:4]) + (band_of(record["score"]),)


def _fit(rows):
    """Expectation-maximisation fit of per-value point probabilities."""
    stats = {}
    for values, label in rows:
        for position, value in enumerate(values):
            cell = stats.setdefault((position, value), [0, 0])
            cell[0] += 1
            cell[1] += label
    q = {}
    for position in range(len(FAMILIES)):
        rates = [(value, (cell[1] + 0.15) / (cell[0] + 1))
                 for (fam, value), cell in stats.items() if fam == position]
        if not rates:
            continue
        low = min(rate for _, rate in rates)
        high = max(rate for _, rate in rates)
        mid = (low + high) / 2.0
        for value, rate in rates:
            q[(position, value)] = 0.9 if rate >= mid else 0.1
    noise = NOISE_START
    for _sweep in range(SWEEPS):
        acc = {}
        mismatch = 0.0
        for values, label in rows:
            qs = [q[(position, values[position])] for position in range(len(FAMILIES))]
            weights = []
            total = 0.0
            for combo, points in zip(_COMBOS, _COMBO_SUMS):
                weight = (1.0 - noise) if (points >= POINTS_NEEDED) == bool(label) else noise
                for position in range(len(FAMILIES)):
                    weight *= qs[position] if combo[position] else 1.0 - qs[position]
                weights.append(weight)
                total += weight
            if total <= 0.0:
                continue
            marginals = [0.0] * len(FAMILIES)
            for combo, points, weight in zip(_COMBOS, _COMBO_SUMS, weights):
                posterior = weight / total
                if (points >= POINTS_NEEDED) != bool(label):
                    mismatch += posterior
                for position in range(len(FAMILIES)):
                    if combo[position]:
                        marginals[position] += posterior
            for position in range(len(FAMILIES)):
                key = (position, values[position])
                yes, seen = acc.get(key, (0.0, 0.0))
                acc[key] = (yes + marginals[position], seen + 1.0)
        delta = 0.0
        for key, (yes, seen) in acc.items():
            new = min(max(yes / seen, Q_FLOOR), 1.0 - Q_FLOOR) if seen else 0.5
            delta = max(delta, abs(new - q[key]))
            q[key] = new
        if rows:
            noise = min(max(mismatch / len(rows), 0.0), NOISE_MAX)
        if delta < TOLERANCE:
            break
    return {"q": q, "noise": noise}


def _model(index):
    """Fitted model for the current index version, recomputed on growth."""
    model = getattr(index, "_model", None)
    if model is None or model[0] != index.version:
        rows = sorted((_points_tuple(record), int(record.get("label", 0)))
                      for record in index.records)
        model = (index.version, _fit(rows))
        index._model = model
    return model[1]


def _p_at_least(probs, needed):
    """``P(sum of independent Bernoulli(probs) >= needed)`` by convolution."""
    dist = [1.0]
    for p in probs:
        nxt = [0.0] * (len(dist) + 1)
        for position, share in enumerate(dist):
            nxt[position] += share * (1.0 - p)
            nxt[position + 1] += share * p
        dist = nxt
    return sum(dist[needed:])


def score_record(index, cache, record, meter=None):
    """Score one canonical record against the fitted model."""
    model = _model(index)
    q = model["q"]
    keys = []
    probs = []
    for position, family in enumerate(FAMILIES):
        value = record[family] if family != "band" else band_of(record["score"])
        keys.append([family, value])
        stat = cache.lookup(family, value, meter) if cache is not None else None
        if stat is None:
            stat = index.examine(family, value, meter)
            if cache is not None:
                cache.store(family, value, stat, meter)
        if stat["n"] <= 0:
            probs.append(0.5)
        else:
            probs.append(q.get((position, value), 0.5))
    return _p_at_least(probs, POINTS_NEEDED), keys


def decide(index, cache, records, meter=None):
    """Flag every well-formed record whose score clears the budget."""
    hits = []
    for raw in records:
        try:
            row = normalize_record(raw)
        except Rejected:
            bump(meter, "queries_rejected")
            continue
        score, keys = score_record(index, cache, row, meter)
        hits.append({"cid": row.get("cid"), "flag": score > FLAG_BUDGET,
                     "score": score, "keys": keys})
    return hits
