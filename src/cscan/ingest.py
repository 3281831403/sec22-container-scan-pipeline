"""Intake: turn raw rows into canonical container-scan observations.

Contract
--------
``SCHEMA``
    The canonical key tuple, in order: ``cid`` (str), ``seen`` (int
    seconds), ``image`` (str), ``cve`` (str), ``severity`` (str),
    ``distro`` (str), ``score`` (int 0..100), ``label`` (int 0/1).
    ``CODES2``, ``CODES3`` and ``CODES4`` are the accepted code sets for the
    three coded fields.

``normalize_record(raw, meter=None) -> dict``
    Validates one raw row and returns its canonical form: strings are
    stripped, ``image``/``distro`` are lower-cased, ``cve``/``severity``
    are upper-cased, coded fields must belong to their code set, ``seen``
    must lie in ``1..MAX_SEEN``, ``score`` in ``0..MAX_SCORE`` and
    ``label`` must be ``0`` or ``1``.  Raises :class:`Rejected` with a
    reason that names the failing category.  Costs one ``ingest_ops`` unit
    per field inspected.

``ingest_batch(rows, meter=None) -> {"accepted": [record, ...],
"rejected": [{"index": int, "reason": str}, ...]}``
    Normalises every row once and keeps the ones that parse.
"""

from __future__ import annotations

SCHEMA = ("cid", "seen", "image", "cve", "severity", "distro", "score", "label")
ID_FIELD = "cid"
F1, F2, F3, F4 = "image", "cve", "severity", "distro"
CODES2 = frozenset({"CVE-2024-3094", "CVE-2023-44487", "CVE-2022-22965", "CVE-2021-44228", "CVE-2024-21626"})
CODES3 = frozenset({"CRITICAL", "HIGH", "MEDIUM", "LOW"})
CODES4 = frozenset({"alpine", "debian", "ubuntu", "distroless"})
MAX_SCORE = 100
MAX_SEEN = 4_102_444_800
MAX_TEXT = 64


class Rejected(ValueError):
    """Raised when a raw row cannot be turned into a canonical observation."""


def bump(meter, key, n=1):
    """Add ``n`` to ``meter[key]`` when a meter is supplied."""
    if meter is not None:
        meter[key] = meter.get(key, 0) + n


def _clean_text(name, value):
    if not value:
        raise Rejected("empty:" + name)
    if len(value) > MAX_TEXT:
        raise Rejected("long:" + name)
    return value


def _clean(name, value):
    """Canonicalise one field or raise :class:`Rejected`."""
    if isinstance(value, bool):
        raise Rejected("type:" + name)
    if isinstance(value, int):
        if name == "seen":
            if not 1 <= value <= MAX_SEEN:
                raise Rejected("range:seen")
        elif name == "score":
            if not 0 <= value <= MAX_SCORE:
                raise Rejected("range:score")
        elif name == "label":
            if value not in (0, 1):
                raise Rejected("value:label")
        else:
            raise Rejected("type:" + name)
        return value
    if isinstance(value, str):
        value = value.strip()
        if name in ("seen", "score", "label"):
            raise Rejected("type:" + name)
        value = _clean_text(name, value)
        if name == "image":
            return value.lower()
        if name == "cve":
            value = value.upper()
            if value not in CODES2:
                raise Rejected("code:cve")
            return value
        if name == "severity":
            value = value.upper()
            if value not in CODES3:
                raise Rejected("code:severity")
            return value
        if name == "distro":
            value = value.lower()
            if value not in CODES4:
                raise Rejected("code:distro")
            return value
        return value
    raise Rejected("type:" + name)


def normalize_record(raw, meter=None):
    """Check one raw row and return its canonical form."""
    if not isinstance(raw, dict):
        bump(meter, "ingest_ops")
        raise Rejected("not-a-mapping")
    out = {}
    for name in SCHEMA:
        bump(meter, "ingest_ops")
        if name not in raw:
            raise Rejected("missing:" + name)
        out[name] = _clean(name, raw[name])
    return out


def ingest_batch(rows, meter=None):
    """Normalise a batch of raw rows, keeping the ones that parse."""
    accepted = []
    rejected = []
    for position, raw in enumerate(rows):
        try:
            accepted.append(normalize_record(raw, meter))
        except Rejected as exc:
            rejected.append({"index": position, "reason": str(exc)})
    return {"accepted": accepted, "rejected": rejected}
