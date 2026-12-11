from __future__ import annotations

import dataclasses

from .config import (CLUSTER_GAP_S, COV_TARGET_M, COV_TARGET_RHO_DUR, L_NATIVE_S,
                     M_CORROB, M_GRID, RHO_DUR, RHO_DUR_GRID, TAU, TIME_TOL)
from .schema import (Claim, EvidenceObject, SPATIAL_TYPES, Verdict, channels_match,
                     is_supported, union_coverage, NARROW_SPAN_S)


def temporal_clusters(objs: list[EvidenceObject],
                      gap: float = CLUSTER_GAP_S) -> list[list[EvidenceObject]]:
    objs = sorted(objs, key=lambda e: e.time_span[0])
    groups: list[list[EvidenceObject]] = []
    cur: list[EvidenceObject] = []
    for e in objs:
        if not cur or e.time_span[0] - cur[-1].time_span[1] <= gap:
            cur.append(e)
        else:
            groups.append(cur)
            cur = [e]
    if cur:
        groups.append(cur)
    return groups


def largest_cluster_size(pool: list[EvidenceObject], tool: str, value: str,
                         gap: float = CLUSTER_GAP_S) -> int:
    same = [e for e in pool
            if e.tool == tool and e.value == value and e.time_span is not None]
    if not same:
        return 0
    return max(len(g) for g in temporal_clusters(same, gap))


def corroborated_pool(pool: list[EvidenceObject], m: int = M_CORROB,
                      gap: float = CLUSTER_GAP_S) -> list[EvidenceObject]:
    kept = [e for e in pool if e.time_span is None]
    by_key: dict[tuple[str, str], list[EvidenceObject]] = {}
    for e in pool:
        if e.time_span is not None:
            by_key.setdefault((e.tool, e.value), []).append(e)
    for objs in by_key.values():
        for g in temporal_clusters(objs, gap):
            if len(g) >= m:
                kept += g
    return kept


def clip_to_native(pool: list[EvidenceObject],
                   l_native: float = L_NATIVE_S) -> list[EvidenceObject]:
    out = []
    for e in pool:
        if e.time_span is not None and (e.time_span[1] - e.time_span[0]) > l_native:
            out.append(dataclasses.replace(
                e, time_span=(e.time_span[0], e.time_span[0] + l_native)))
        else:
            out.append(e)
    return out


def duration_coverage(claim: Claim, pool: list[EvidenceObject],
                      l_native: float = L_NATIVE_S, tau: float = TAU) -> float:
    if claim.time_span is None:
        return 1.0
    c0, c1 = claim.time_span
    width = c1 - c0
    if width <= 0:
        return 1.0
    spans = [e.time_span for e in clip_to_native(pool, l_native)
             if e.value == claim.asserted_value
             and (e.prob is None or e.prob >= tau)
             and e.time_span is not None
             and channels_match(claim.channels, e.channels)]
    return union_coverage(spans, c0, c1) / width


def duration_ok(claim: Claim, pool: list[EvidenceObject], rho_dur: float = RHO_DUR,
                l_native: float = L_NATIVE_S, tau: float = TAU) -> bool:
    if claim.time_span is None:
        return True
    width = claim.time_span[1] - claim.time_span[0]
    if width <= NARROW_SPAN_S or width <= 0:
        return True
    return duration_coverage(claim, pool, l_native, tau) >= rho_dur


def corroborated_is_supported(claim: Claim, pool: list[EvidenceObject],
                              m: int = M_CORROB, gap: float = CLUSTER_GAP_S,
                              tau: float = TAU, time_tol: float = TIME_TOL,
                              rho_dur: float | None = RHO_DUR,
                              l_native: float = L_NATIVE_S) -> Verdict:
    cp = corroborated_pool(pool, m, gap)
    base = is_supported(claim, cp, tau=tau, time_tol=time_tol)
    if base != Verdict.SUPPORTED or rho_dur is None:
        return base
    if (claim.ctype in SPATIAL_TYPES and claim.time_span is not None
            and not duration_ok(claim, cp, rho_dur, l_native, tau)):
        return Verdict.UNSUPPORTED
    return base


def calibrate_m(pools_real: list[list[EvidenceObject]],
                claims_real: list[list[Claim]],
                gap: float = CLUSTER_GAP_S,
                cov_target: float = COV_TARGET_M,
                m_grid=M_GRID) -> int:
    for m in sorted(m_grid, reverse=True):
        kept = tot = 0
        for pool, claims in zip(pools_real, claims_real):
            cp = corroborated_pool(pool, m, gap)
            for c in claims:
                if is_supported(c, pool) == Verdict.SUPPORTED:
                    tot += 1
                    kept += is_supported(c, cp) == Verdict.SUPPORTED
        if (kept / tot if tot else 1.0) >= cov_target:
            return m
    return 1


def calibrate_rho_dur(pools_real: list[list[EvidenceObject]],
                      claims_real: list[list[Claim]], m: int,
                      gap: float = CLUSTER_GAP_S, l_native: float = L_NATIVE_S,
                      cov_target: float = COV_TARGET_RHO_DUR,
                      grid=RHO_DUR_GRID) -> float:
    for rd in sorted(grid, reverse=True):
        kept = tot = 0
        for pool, claims in zip(pools_real, claims_real):
            for c in claims:
                if is_supported(c, pool) == Verdict.SUPPORTED:
                    tot += 1
                    kept += corroborated_is_supported(
                        c, pool, m, gap, rho_dur=rd, l_native=l_native) == Verdict.SUPPORTED
        if (kept / tot if tot else 1.0) >= cov_target:
            return rd
    return min(grid)


__all__ = ["temporal_clusters", "largest_cluster_size", "corroborated_pool",
           "clip_to_native", "duration_coverage", "duration_ok",
           "corroborated_is_supported", "calibrate_m", "calibrate_rho_dur"]
