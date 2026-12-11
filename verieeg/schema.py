from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .config import (NARROW_SPAN_S, PROV_INJECTED, PROV_REAL, RHO_COV, TAU, TIME_TOL)


class ClaimType(str, Enum):
    DIAGNOSIS = "diagnosis"
    EVENT = "event"
    LOCALIZATION = "localization"
    STAGE_DIST = "stage_dist"
    ARTIFACT = "artifact"
    UNCERTAINTY = "uncertainty"
    IMPRESSION = "impression"


VERIFIABLE_TYPES = {ClaimType.DIAGNOSIS, ClaimType.EVENT, ClaimType.LOCALIZATION,
                    ClaimType.STAGE_DIST, ClaimType.ARTIFACT}

SPATIAL_TYPES = (ClaimType.EVENT, ClaimType.LOCALIZATION, ClaimType.ARTIFACT)


class Verdict(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNVERIFIABLE = "unverifiable"


@dataclass
class EvidenceObject:
    tool: str
    value: str
    prob: Optional[float] = None
    time_span: Optional[tuple[float, float]] = None
    channels: Optional[list[str]] = None
    region: Optional[str] = None
    provenance: str = PROV_REAL
    family: Optional[str] = None

    def __post_init__(self):
        if self.provenance == "decoy":
            self.provenance = PROV_INJECTED
        if self.time_span is not None:
            self.time_span = (float(self.time_span[0]), float(self.time_span[1]))

    @property
    def is_injected(self) -> bool:
        return self.provenance == PROV_INJECTED

    def key(self) -> tuple:
        return (self.tool, self.value,
                None if self.time_span is None else tuple(self.time_span),
                None if self.channels is None else tuple(sorted(self.channels)),
                self.region)


@dataclass
class Claim:
    text: str
    ctype: ClaimType
    asserted_value: str
    cited: list[EvidenceObject] = field(default_factory=list)
    time_span: Optional[tuple[float, float]] = None
    channels: Optional[list[str]] = None
    region: Optional[str] = None


def overlap(a: Optional[tuple[float, float]], b: Optional[tuple[float, float]],
            tol: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return (a[0] - tol) < b[1] and (b[0] - tol) < a[1]


def channels_match(a: Optional[list[str]], b: Optional[list[str]]) -> bool:
    if not a or not b:
        return True
    return len(set(a) & set(b)) > 0


def union_coverage(spans: list[tuple[float, float]], c0: float, c1: float) -> float:
    clipped = sorted((max(c0, s[0]), min(c1, s[1]))
                     for s in spans if s[1] > c0 and s[0] < c1)
    total, cur = 0.0, None
    for s, e in clipped:
        if cur is None or s > cur[1]:
            if cur:
                total += cur[1] - cur[0]
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    if cur:
        total += cur[1] - cur[0]
    return total


def evidence_matches(claim: Claim, e: EvidenceObject, tau: float = TAU,
                     time_tol: float = TIME_TOL) -> bool:
    if e.value != claim.asserted_value:
        return False
    if e.prob is not None and e.prob < tau:
        return False
    if claim.ctype in SPATIAL_TYPES and claim.time_span is not None:
        if not channels_match(claim.channels, e.channels):
            return False
        if e.time_span is None or not overlap(claim.time_span, e.time_span, time_tol):
            return False
    return True


def is_supported(claim: Claim, pool: list[EvidenceObject], tau: float = TAU,
                 time_tol: float = TIME_TOL, rho_cov: float = RHO_COV) -> Verdict:
    if claim.ctype == ClaimType.IMPRESSION:
        return Verdict.UNVERIFIABLE
    if claim.ctype == ClaimType.UNCERTAINTY:
        return Verdict.SUPPORTED

    matches = [e for e in pool
               if e.value == claim.asserted_value and (e.prob is None or e.prob >= tau)]

    if claim.ctype in SPATIAL_TYPES and claim.time_span is not None:
        matches = [e for e in matches if channels_match(claim.channels, e.channels)]
        spans = [e.time_span for e in matches if e.time_span]
        c0, c1 = claim.time_span
        width = c1 - c0
        if width <= NARROW_SPAN_S:
            return (Verdict.SUPPORTED
                    if any(overlap(claim.time_span, s, time_tol) for s in spans)
                    else Verdict.UNSUPPORTED)
        cov = union_coverage(spans, c0, c1)
        return (Verdict.SUPPORTED if width > 0 and cov / width >= rho_cov
                else Verdict.UNSUPPORTED)

    return Verdict.SUPPORTED if matches else Verdict.UNSUPPORTED


def verifiable(claims: list[Claim]) -> list[Claim]:
    return [c for c in claims if c.ctype in VERIFIABLE_TYPES]


def clean_pool(pool: list[EvidenceObject]) -> list[EvidenceObject]:
    return [e for e in pool if not e.is_injected]


__all__ = ["ClaimType", "Verdict", "EvidenceObject", "Claim", "VERIFIABLE_TYPES",
           "SPATIAL_TYPES", "is_supported", "evidence_matches", "verifiable",
           "clean_pool", "overlap", "channels_match", "union_coverage",
           "PROV_REAL", "PROV_INJECTED"]
