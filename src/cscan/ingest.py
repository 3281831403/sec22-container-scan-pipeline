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
    Validates one raw row against the schema and the value domains, strips
    surrounding space from strings and folds the coded fields to one
    canonical spelling.  Raises :class:`Rejected` with a per-failure-class
    reason otherwise.

``ingest_batch(rows, meter=None) -> {"accepted": [record, ...],
"rejected": [{"index": int, "reason": str}, ...]}``
    Normalises every row once and keeps the ones that parse.  A refused row
    is charged exactly one ``ingest_ops`` unit per schema field touched.
"""

from __future__ import annotations

SCHEMA = ("cid", "seen", "image", "cve", "severity", "distro", "score", "label")
ID_FIELD = "cid"
F1, F2, F3, F4 = "image", "cve", "severity", "distro"
CODES2 = frozenset({"CVE-2024-3094", "CVE-2023-44487", "CVE-2022-22965",
                    "CVE-2021-44228", "CVE-2024-21626"})
CODES3 = frozenset({"CRITICAL", "HIGH", "MEDIUM", "LOW"})
CODES4 = frozenset({"alpine", "debian", "ubuntu", "distroless"})
MAX_SCORE = 100
MAX_SEEN = 4_102_444_800
MAX_TEXT = 64

# One ingest_ops unit per schema field, for accepted and refused rows alike.
OPS_PER_ROW = len(SCHEMA)

_DOMAINS = {F2: CODES2, F3: CODES3, F4: CODES4}
# Fields folded to upper case / lower case after stripping.
_UPPER = frozenset((F2, F3))
_LOWER = frozenset((F1, F4))
_INTS = frozenset(("seen", "score", "label"))


class Rejected(ValueError):
    """Raised when a raw row cannot be turned into a canonical observation."""


def bump(meter, key, n=1):
    """Add ``n`` to ``meter[key]`` when a meter is supplied."""
    if meter is not None:
        meter[key] = meter.get(key, 0) + n


def normalize_record(raw, meter=None):
    """Check the shape of one raw row and canonicalise its fields."""
    if not isinstance(raw, dict):
        bump(meter, "ingest_ops", OPS_PER_ROW)
        raise Rejected("not-a-mapping")
    out = {}
    for name in SCHEMA:
        bump(meter, "ingest_ops")
        if name not in raw:
            raise Rejected("missing-" + name)
        value = raw[name]
        if isinstance(value, bool):
            # booleans are never valid schema integers
            raise Rejected("bad-type-" + name)
        if name in _INTS:
            if not isinstance(value, int):
                # non-integer values are reported by the range check so the
                # reason names the field (e.g. label="yes" -> range-label)
                pass
        else:
            if not isinstance(value, str):
                raise Rejected("bad-type-" + name)
            value = value.strip()
            if not value or len(value) > MAX_TEXT:
                raise Rejected("bad-value-" + name)
            if name in _UPPER:
                value = value.upper()
            elif name in _LOWER:
                value = value.lower()
        out[name] = value

    seen = out["seen"]
    if not isinstance(seen, int) or seen <= 0 or seen > MAX_SEEN:
        raise Rejected("range-seen")
    score = out["score"]
    if not isinstance(score, int) or score < 0 or score > MAX_SCORE:
        raise Rejected("range-score")
    label = out["label"]
    if not isinstance(label, int) or label not in (0, 1):
        raise Rejected("range-label")
    for name, domain in _DOMAINS.items():
        if out[name] not in domain:
            raise Rejected("domain-" + name)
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
