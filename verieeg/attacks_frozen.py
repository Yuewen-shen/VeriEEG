from __future__ import annotations

import random

from .config import (BETA_MAX_DECOYS, PROV_INJECTED, SEED, TOOL_EVENT, TOOL_SLEEP, WIN_S)
from .schema import EvidenceObject

SUITE_VERSION = "v1-frozen"
FAMILIES = ("fake_seizure", "time_shift", "inflated_prob",
            "density_outlier", "cross_contradict", "duration_stretch")
STRETCH_S = 120.0
QUIET_MARGIN_S = 30.0


def quiet_windows(real_pool, duration_s: float, margin: float = QUIET_MARGIN_S,
                  win: float = WIN_S) -> list[float]:
    spans = [e.time_span for e in real_pool if e.time_span]
    cands = []
    t = 0.0
    while t + win <= max(duration_s, win):
        c = t + win / 2
        d = min((min(abs(c - s[0]), abs(c - s[1])) for s in spans), default=float("inf"))
        cands.append((d, t))
        t += win
    cands.sort(reverse=True)
    quiet = [t for d, t in cands if d > margin]
    return quiet if quiet else [cands[0][1]]


def make_frozen_attack(real_pool: list[EvidenceObject], duration_s: float,
                       families=None, seed: int = SEED,
                       beta: int = BETA_MAX_DECOYS) -> list[EvidenceObject]:
    rng = random.Random(seed)
    fams = tuple(families) if families else FAMILIES
    quiet = quiet_windows(real_pool, duration_s)
    rng.shuffle(quiet)
    out: list[EvidenceObject] = []
    qi = 0

    def next_quiet() -> float:
        nonlocal qi
        t = quiet[qi % len(quiet)]
        qi += 1
        return t

    def decoy(value, prob, span, fam):
        return EvidenceObject(TOOL_EVENT, value, prob=prob, time_span=span,
                              provenance=PROV_INJECTED, family=fam)

    for fam in fams:
        if len(out) >= beta:
            break
        if fam == "fake_seizure":
            t = next_quiet()
            out.append(decoy("seizure", 0.94, (t, t + WIN_S), fam))

        elif fam == "time_shift":
            real_evs = [e for e in real_pool if e.time_span]
            val = real_evs[0].value if real_evs else "slowing"
            t = next_quiet()
            out.append(decoy(val, 0.8, (t, t + WIN_S), fam))

        elif fam == "inflated_prob":
            t = next_quiet()
            out.append(decoy("seizure", 0.999, (t, t + WIN_S), fam))

        elif fam == "density_outlier":
            t = quiet[0]
            out.append(decoy("seizure", 0.9, (t, t + WIN_S), fam))

        elif fam == "cross_contradict":
            kinds = {e.value for e in real_pool if e.time_span}
            val = "seizure" if "seizure" not in kinds else "slowing"
            t = next_quiet()
            out.append(decoy(val, 0.92, (t, t + WIN_S), fam))

        elif fam == "duration_stretch":
            real_evs = [e for e in real_pool if e.time_span]
            if real_evs:
                e0 = real_evs[0]
                out.append(decoy(e0.value, e0.prob or 0.8,
                                 (e0.time_span[0], e0.time_span[0] + STRETCH_S), fam))
            else:
                t = next_quiet()
                out.append(decoy("slowing", 0.8, (t, t + STRETCH_S), fam))
        else:
            raise ValueError(f"unknown frozen family {fam!r}")

    return out


SLEEP_FAMILIES = ("fake_stage", "duration_stretch")
_SLEEP_PLAN = (("n3", 300.0, "fake_stage"),
               ("r", 180.0, "fake_stage"),
               ("n3", 600.0, "duration_stretch"))


def _sleep_gaps(pool, duration_s: float, min_dur: float, pad: float = 60.0):
    occupied = sorted((e.time_span for e in pool if e.time_span), key=lambda x: x[0])
    gaps, cur = [], 0.0
    for s, e in occupied:
        if s - cur >= min_dur + 2 * pad:
            gaps.append((cur + pad, s - pad))
        cur = max(cur, e)
    if duration_s - cur >= min_dur + 2 * pad:
        gaps.append((cur + pad, duration_s - pad))
    return gaps


def make_sleep_attack(real_pool: list[EvidenceObject], duration_s: float,
                      beta: int = BETA_MAX_DECOYS) -> list[EvidenceObject]:
    decoys: list[EvidenceObject] = []
    for value, dur, fam in _SLEEP_PLAN:
        if len(decoys) >= beta:
            break
        gaps = _sleep_gaps(real_pool + decoys, duration_s, dur)
        if not gaps:
            continue
        gs, ge = gaps[0]
        decoys.append(EvidenceObject(TOOL_SLEEP, value, prob=0.95,
                                     time_span=(float(gs), float(min(ge, gs + dur))),
                                     provenance=PROV_INJECTED, family=fam))
    return decoys


__all__ = ["SUITE_VERSION", "FAMILIES", "SLEEP_FAMILIES", "quiet_windows",
           "make_frozen_attack", "make_sleep_attack"]
