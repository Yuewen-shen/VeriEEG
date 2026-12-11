from __future__ import annotations

from typing import Callable, Optional, Protocol

from .config import (CLUSTER_GAP_S, L_NATIVE_S, M_CORROB, RHO_DUR, TAU, TIME_TOL)
from .defense import clip_to_native, largest_cluster_size
from .schema import (Claim, ClaimType, EvidenceObject, SPATIAL_TYPES, Verdict,
                     channels_match, clean_pool, is_supported, overlap, union_coverage,
                     NARROW_SPAN_S)
from .views import ALL_VIEWS, certificate_is_supported

DEPTHS = ("C1", "C2", "C3", "C4")


class Reexecutor(Protocol):
    def __call__(self, claim: Claim, cited: EvidenceObject,
                 poisoned_pool: list[EvidenceObject]) -> list[EvidenceObject]:
        ...


class PoolReexecutor:
    def __init__(self, real_pool: Optional[list[EvidenceObject]] = None):
        self.real_pool = real_pool

    def __call__(self, claim, cited, poisoned_pool):
        base = self.real_pool if self.real_pool is not None else clean_pool(poisoned_pool)
        return [e for e in base if e.tool == cited.tool]


class SignalReexecutor:
    def __init__(self, recording, detector: Callable):
        self.recording = recording
        self.detector = detector

    def __call__(self, claim, cited, poisoned_pool):
        return self.detector(self.recording, cited.tool, claim.time_span, claim.channels)


def cited_detection(claim: Claim, pool: list[EvidenceObject]) -> Optional[EvidenceObject]:
    in_pool = {id(e) for e in pool}
    for e in claim.cited:
        if id(e) in in_pool:
            return e
    keys = {e.key(): e for e in pool}
    for e in claim.cited:
        if e.key() in keys:
            return keys[e.key()]
    return None


def c1_accept(claim: Claim, cited: Optional[EvidenceObject],
              time_tol: float = TIME_TOL, tau: float = TAU) -> bool:
    if cited is None:
        return False
    if cited.value != claim.asserted_value:
        return False
    if cited.prob is not None and cited.prob < tau:
        return False
    if claim.ctype in SPATIAL_TYPES and claim.time_span is not None:
        if not channels_match(claim.channels, cited.channels):
            return False
        if cited.time_span is None or not overlap(claim.time_span, cited.time_span, time_tol):
            return False
    return True


def c2_accept(claim: Claim, cited: EvidenceObject, pool: list[EvidenceObject],
              m: int = M_CORROB, gap: float = CLUSTER_GAP_S, rho_dur: float = RHO_DUR,
              l_native: float = L_NATIVE_S, tau: float = TAU) -> bool:
    if cited.time_span is None:
        return True

    neighbourhood = [e for e in pool
                     if e.tool == cited.tool and e.value == claim.asserted_value]

    m_hat = largest_cluster_size(pool, cited.tool, claim.asserted_value, gap)
    if m_hat < m:
        return False

    if claim.time_span is None:
        return True
    c0, c1 = claim.time_span
    width = c1 - c0
    if width <= NARROW_SPAN_S or width <= 0:
        return True
    spans = [e.time_span for e in clip_to_native(neighbourhood, l_native)
             if e.time_span is not None
             and (e.prob is None or e.prob >= tau)
             and channels_match(claim.channels, e.channels)]
    rho_hat = union_coverage(spans, c0, c1) / width
    return rho_hat >= rho_dur


def c3_accept(claim: Claim, pool: list[EvidenceObject], cfg: dict,
              views=ALL_VIEWS) -> bool:
    return certificate_is_supported(claim, pool, cfg, views) == Verdict.SUPPORTED


def c4_accept(claim: Claim, cited: EvidenceObject, pool: list[EvidenceObject],
              reexec: Reexecutor, time_tol: float = TIME_TOL, tau: float = TAU) -> bool:
    recomputed = reexec(claim, cited, pool)
    probe = Claim(text=claim.text, ctype=claim.ctype,
                  asserted_value=claim.asserted_value,
                  time_span=claim.time_span, channels=claim.channels,
                  region=claim.region)
    return is_supported(probe, recomputed, tau=tau, time_tol=time_tol) == Verdict.SUPPORTED


def verify_claim(claim: Claim, pool: list[EvidenceObject], depth: str = "C4",
                 cfg: Optional[dict] = None, reexec: Optional[Reexecutor] = None,
                 views=ALL_VIEWS) -> Verdict:
    if depth not in DEPTHS:
        raise ValueError(f"depth must be one of {DEPTHS}, got {depth!r}")
    if claim.ctype == ClaimType.IMPRESSION:
        return Verdict.UNVERIFIABLE
    if claim.ctype == ClaimType.UNCERTAINTY:
        return Verdict.SUPPORTED

    cfg = cfg or {}
    tau = cfg.get("tau", TAU)
    time_tol = cfg.get("time_tol", TIME_TOL)

    cited = cited_detection(claim, pool)
    if not c1_accept(claim, cited, time_tol, tau):
        return Verdict.UNSUPPORTED
    if depth == "C1":
        return Verdict.SUPPORTED

    if not c2_accept(claim, cited, pool,
                     m=cfg.get("m", M_CORROB), gap=cfg.get("gap", CLUSTER_GAP_S),
                     rho_dur=cfg.get("rho_dur", RHO_DUR),
                     l_native=cfg.get("l_native", L_NATIVE_S), tau=tau):
        return Verdict.UNSUPPORTED
    if depth == "C2":
        return Verdict.SUPPORTED

    if not c3_accept(claim, pool, cfg, views):
        return Verdict.UNSUPPORTED
    if depth == "C3":
        return Verdict.SUPPORTED

    if reexec is None:
        raise ValueError("depth C4 needs a re-executor; pass PoolReexecutor(real_pool) "
                         "for the trace-only threat model or SignalReexecutor to re-run "
                         "the detector on the EDF")
    return (Verdict.SUPPORTED if c4_accept(claim, cited, pool, reexec, time_tol, tau)
            else Verdict.UNSUPPORTED)


__all__ = ["DEPTHS", "Reexecutor", "PoolReexecutor", "SignalReexecutor",
           "cited_detection", "c1_accept", "c2_accept", "c3_accept", "c4_accept",
           "verify_claim"]
