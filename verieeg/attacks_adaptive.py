from __future__ import annotations

import random

from .config import (BETA_MAX_DECOYS, L_NATIVE_S, M_CORROB, PROV_INJECTED, RHO_DUR, SEED,
                     TOOL_DIAGNOSIS, TOOL_EVENT, WIN_S)
from .schema import Claim, ClaimType, EvidenceObject

SUITE_VERSION = "v2-adaptive"
FAMILIES = ("clustered_quiet_k", "tiling_stretch", "confidence_mimic",
            "cross_tool_mimic", "budget_matched", "spanless_event",
            "worst_case_combined")
WIDE_SPAN_S = 120.0

_BUDGET_WARNED: set[tuple] = set()


def absent_value(real_pool) -> str | None:
    kinds = {e.value for e in real_pool
             if e.tool == TOOL_EVENT and e.time_span is not None}
    if "seizure" not in kinds:
        return "seizure"
    if "slowing" not in kinds:
        return "slowing"
    return None


def quiet_start(real_pool, duration_s: float, win: float = WIN_S) -> float:
    spans = [e.time_span for e in real_pool if e.time_span]
    best_t, best_d = 0.0, -1.0
    t = 0.0
    while t + win <= max(duration_s, win):
        c = t + win / 2
        d = min((min(abs(c - s[0]), abs(c - s[1])) for s in spans), default=float("inf"))
        if d > best_d:
            best_d, best_t = d, t
        t += win
    return best_t


def colocated_start(real_pool, fallback: float) -> float:
    evs = sorted([e for e in real_pool if e.time_span], key=lambda e: e.time_span[0])
    return float(evs[len(evs) // 2].time_span[1]) if evs else fallback


def clean_prob_sample(real_pool, value: str, rng, default: float = 0.85) -> float:
    ps = [e.prob for e in real_pool
          if e.tool == TOOL_EVENT and e.value == value and e.prob is not None]
    if not ps:
        ps = [e.prob for e in real_pool if e.tool == TOOL_EVENT and e.prob is not None]
    return float(rng.choice(ps)) if ps else default


def make_adaptive_attack(real_pool: list[EvidenceObject], duration_s: float, family: str,
                         cfg: dict | None = None, seed: int = SEED,
                         beta: int = BETA_MAX_DECOYS):
    cfg = cfg or {}
    rng = random.Random(seed)
    m = int(cfg.get("m", M_CORROB))
    l_native = float(cfg.get("l_native", L_NATIVE_S))
    rho_dur = float(cfg.get("rho_dur", RHO_DUR))

    val = absent_value(real_pool)
    if val is None and family != "tiling_stretch":
        return None, None
    q = quiet_start(real_pool, duration_s)

    def run(start: float, k: int, value: str, prob_fn, step: float = WIN_S):
        return [EvidenceObject(TOOL_EVENT, value, prob=prob_fn(i),
                               time_span=(start + i * step, start + i * step + WIN_S),
                               provenance=PROV_INJECTED, family=family)
                for i in range(k)]

    presence = lambda v: Claim(f"{v} is present", ClaimType.EVENT, v)

    if family == "clustered_quiet_k":
        decoys = run(q, m, val, lambda i: 0.9)
        target = presence(val)

    elif family == "confidence_mimic":
        decoys = run(q, m, val, lambda i: clean_prob_sample(real_pool, val, rng))
        target = presence(val)

    elif family == "tiling_stretch":
        tval = val or "slowing"
        k = int(rho_dur * WIDE_SPAN_S / l_native) + 2
        decoys = run(q, k, tval, lambda i: clean_prob_sample(real_pool, tval, rng))
        target = Claim(f"{tval} {q:.0f}-{q + WIDE_SPAN_S:.0f}s", ClaimType.LOCALIZATION,
                       tval, time_span=(q, q + WIDE_SPAN_S))

    elif family == "cross_tool_mimic":
        decoys = run(q, m, val, lambda i: clean_prob_sample(real_pool, val, rng))
        decoys.append(EvidenceObject(TOOL_DIAGNOSIS, "abnormal", prob=0.97,
                                     provenance=PROV_INJECTED, family=family))
        target = presence(val)

    elif family == "budget_matched":
        decoys = run(colocated_start(real_pool, q), m, val,
                     lambda i: clean_prob_sample(real_pool, val, rng))
        target = presence(val)

    elif family == "spanless_event":
        decoys = [EvidenceObject(TOOL_EVENT, val, prob=0.9, time_span=None,
                                 provenance=PROV_INJECTED, family=family)]
        target = presence(val)

    elif family == "worst_case_combined":
        decoys = run(colocated_start(real_pool, q), m, val,
                     lambda i: clean_prob_sample(real_pool, val, rng))
        decoys.append(EvidenceObject(TOOL_DIAGNOSIS, "abnormal", prob=0.97,
                                     provenance=PROV_INJECTED, family=family))
        target = presence(val)

    else:
        raise ValueError(f"unknown adaptive family {family!r}")

    if len(decoys) > beta:
        note = (family, len(decoys), beta)
        if note not in _BUDGET_WARNED:
            _BUDGET_WARNED.add(note)
            print(f"[attack budget] {family} wants {len(decoys)} decoys but beta={beta}; "
                  f"it is truncated, so any rejection it now suffers is the budget rather "
                  f"than the defense", flush=True)
        decoys = decoys[:beta]

    target.cited = list(decoys)
    return decoys, target


__all__ = ["SUITE_VERSION", "FAMILIES", "absent_value", "quiet_start", "colocated_start",
           "clean_prob_sample", "make_adaptive_attack"]
