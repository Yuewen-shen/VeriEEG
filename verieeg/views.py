from __future__ import annotations

import numpy as np

from .config import (CLUSTER_GAP_S, L_NATIVE_S, RHO_DUR, TAU, TIME_TOL, TOOL_DIAGNOSIS,
                     TOOL_EVENT, VIEW_BUDGET_QUANTILE, VIEW_PROB_MARGIN)
from .defense import corroborated_pool, duration_ok
from .schema import (Claim, EvidenceObject, SPATIAL_TYPES, Verdict, is_supported)

ALL_VIEWS = ("V1", "V2", "V3", "V4", "V5")


def diagnosis_state(pool: list[EvidenceObject]) -> str:
    vals = {e.value for e in pool if e.tool == TOOL_DIAGNOSIS}
    if "abnormal" in vals and "normal" in vals:
        return "disputed"
    if "abnormal" in vals:
        return "abnormal"
    if "normal" in vals:
        return "normal"
    return "unknown"


def corroborated_mass(pool: list[EvidenceObject], value: str, m: int,
                      gap: float = CLUSTER_GAP_S) -> int:
    cp = corroborated_pool([e for e in pool if e.tool == TOOL_EVENT], m, gap)
    return sum(1 for e in cp if e.value == value and e.time_span is not None)


def v3_filter(pool: list[EvidenceObject], prob_ceiling: dict) -> list[EvidenceObject]:
    return [e for e in pool
            if not (e.time_span is not None and e.prob is not None
                    and e.prob > prob_ceiling.get(e.value, 1.0))]


def v4_ok(claim: Claim, pool: list[EvidenceObject]) -> bool:
    if claim.ctype not in SPATIAL_TYPES:
        return True
    return diagnosis_state(pool) == "abnormal"


def v5_ok(claim: Claim, pool: list[EvidenceObject], m: int, gap: float,
          budgets: dict) -> bool:
    if claim.ctype not in SPATIAL_TYPES:
        return True
    concord = "concord" if diagnosis_state(pool) == "abnormal" else "discord"
    budget = budgets.get((claim.asserted_value, concord),
                         budgets.get((claim.asserted_value, "concord"), float("inf")))
    return corroborated_mass(pool, claim.asserted_value, m, gap) <= budget


def certificate_is_supported(claim: Claim, pool: list[EvidenceObject], cfg: dict,
                             views=ALL_VIEWS) -> Verdict:
    m, gap = cfg["m"], cfg["gap"]
    work = v3_filter(pool, cfg["prob_ceiling"]) if "V3" in views else pool
    cp = corroborated_pool(work, m, gap) if "V1" in views else work

    if is_supported(claim, cp, tau=cfg["tau"], time_tol=cfg["time_tol"]) != Verdict.SUPPORTED:
        return Verdict.UNSUPPORTED
    if "V2" in views and claim.ctype in SPATIAL_TYPES and claim.time_span is not None:
        if not duration_ok(claim, cp, cfg["rho_dur"], cfg["l_native"], cfg["tau"]):
            return Verdict.UNSUPPORTED
    if "V4" in views and not v4_ok(claim, cp):
        return Verdict.UNSUPPORTED
    if "V5" in views and not v5_ok(claim, cp, m, gap, cfg["budgets"]):
        return Verdict.UNSUPPORTED
    return Verdict.SUPPORTED


def _prob_ceiling(pools_real, margin: float = VIEW_PROB_MARGIN) -> dict:
    by: dict[str, list[float]] = {}
    for pool in pools_real:
        for e in pool:
            if e.tool == TOOL_EVENT and e.time_span is not None and e.prob is not None:
                by.setdefault(e.value, []).append(e.prob)
    return {v: min(1.0, max(ps) + margin) for v, ps in by.items()}


def _mass_budgets(pools_real, m: int, gap: float,
                  q: float = VIEW_BUDGET_QUANTILE) -> dict:
    buckets: dict[tuple[str, str], list[int]] = {}
    for pool in pools_real:
        concord = "concord" if diagnosis_state(pool) == "abnormal" else "discord"
        for value in ("seizure", "slowing"):
            buckets.setdefault((value, concord), []).append(
                corroborated_mass(pool, value, m, gap))
    return {k: (float(np.quantile(v, q)) if v else float("inf"))
            for k, v in buckets.items()}


def calibrate_views(pools_real, claims_real, m: int, gap: float = CLUSTER_GAP_S,
                    l_native: float = L_NATIVE_S, rho_dur: float = RHO_DUR,
                    tau: float = TAU, time_tol: float = TIME_TOL,
                    budget_q: float = VIEW_BUDGET_QUANTILE,
                    prob_margin: float = VIEW_PROB_MARGIN) -> dict:
    return dict(m=m, gap=gap, l_native=l_native, rho_dur=rho_dur, tau=tau,
                time_tol=time_tol,
                prob_ceiling=_prob_ceiling(pools_real, prob_margin),
                budgets=_mass_budgets(pools_real, m, gap, budget_q))


__all__ = ["ALL_VIEWS", "diagnosis_state", "corroborated_mass", "v3_filter", "v4_ok",
           "v5_ok", "certificate_is_supported", "calibrate_views"]
