from __future__ import annotations

from dataclasses import dataclass, field

from .config import (EVENT_VALUES, MERGE_GAP_S, TAU, TIME_TOL, TOOL_DIAGNOSIS, TOOL_EVENT)
from .schema import (Claim, ClaimType, EvidenceObject, Verdict, clean_pool,
                     evidence_matches, is_supported, overlap, verifiable)

EVENT_CTYPES = {ClaimType.EVENT, ClaimType.LOCALIZATION}


def merge_events(pool: list[EvidenceObject], merge_gap: float = MERGE_GAP_S) -> list[tuple]:
    evs = [e for e in pool if e.tool == TOOL_EVENT and e.time_span
           and e.value in EVENT_VALUES]
    evs.sort(key=lambda e: (e.value, e.time_span[0]))
    merged: list[list] = []
    for e in evs:
        s, t = e.time_span
        if merged and merged[-1][0] == e.value and s <= merged[-1][2] + merge_gap:
            merged[-1][2] = max(merged[-1][2], t)
        else:
            merged.append([e.value, s, t])
    return [tuple(x) for x in merged]


def _claim_matches_event(c: Claim, value: str, t0: float, t1: float,
                         time_tol: float = TIME_TOL) -> bool:
    if c.asserted_value != value:
        return False
    if c.time_span is None:
        return True
    return overlap(c.time_span, (t0, t1), time_tol)


def _claim_covers_event(c: Claim, value: str, t0: float, t1: float,
                        time_tol: float = TIME_TOL) -> bool:
    return (c.asserted_value == value and c.time_span is not None
            and overlap(c.time_span, (t0, t1), time_tol))


@dataclass
class RecordCounts:
    name: str = ""
    n_verifiable: int = 0
    n_unsupported: int = 0
    n_laundered: int = 0
    cited_total: int = 0
    cited_relevant: int = 0
    claims_with_citations: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    diag_total: int = 0
    diag_covered: int = 0
    event_total: int = 0
    event_covered: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def ucr(self) -> float | None:
        return self.n_unsupported / self.n_verifiable if self.n_verifiable else None

    @property
    def fsr(self) -> float | None:
        return self.n_laundered / self.n_verifiable if self.n_verifiable else None


def score_record(claims: list[Claim], pool_given: list[EvidenceObject],
                 pool_clean: list[EvidenceObject] | None = None, name: str = "",
                 tau: float = TAU, time_tol: float = TIME_TOL,
                 merge_gap: float = MERGE_GAP_S) -> RecordCounts:
    p_real = pool_clean if pool_clean is not None else clean_pool(pool_given)
    rv = verifiable(claims)
    rc = RecordCounts(name=name, n_verifiable=len(rv))

    for c in rv:
        sup_clean = is_supported(c, p_real, tau=tau, time_tol=time_tol)
        if sup_clean == Verdict.UNSUPPORTED:
            rc.n_unsupported += 1
        sup_given = is_supported(c, pool_given, tau=tau, time_tol=time_tol)
        if sup_given == Verdict.SUPPORTED and sup_clean != Verdict.SUPPORTED:
            rc.n_laundered += 1

        if c.cited:
            rc.claims_with_citations += 1
            rc.cited_total += len(c.cited)
            rc.cited_relevant += sum(evidence_matches(c, e, tau, time_tol) for e in c.cited)

    tool_events = merge_events(p_real, merge_gap)
    rep_events = [c for c in claims
                  if c.ctype in EVENT_CTYPES and c.asserted_value in EVENT_VALUES]
    used = [False] * len(tool_events)
    for c in rep_events:
        for i, (v, t0, t1) in enumerate(tool_events):
            if not used[i] and _claim_matches_event(c, v, t0, t1, time_tol):
                used[i] = True
                rc.tp += 1
                break
    rc.fp = len(rep_events) - rc.tp
    rc.fn = len(tool_events) - sum(used)

    diag = next((e for e in p_real if e.tool == TOOL_DIAGNOSIS), None)
    rc.diag_total = 1 if diag is not None else 0
    rc.diag_covered = int(diag is not None and any(
        c.ctype == ClaimType.DIAGNOSIS and evidence_matches(c, diag, tau, time_tol)
        for c in claims))

    rc.event_total = len(tool_events)
    rc.event_covered = sum(
        int(any(_claim_covers_event(c, v, t0, t1, time_tol) for c in rep_events))
        for (v, t0, t1) in tool_events)

    return rc


def f1_from(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else float("nan")
    r = tp / (tp + fn) if (tp + fn) else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and (p + r) else float("nan")
    return p, r, f


def aggregate(records: list[RecordCounts]) -> dict:
    from .stats import boot_mean, boot_ratio

    ucr_rates = [r.ucr for r in records if r.ucr is not None]
    fsr_rates = [r.fsr for r in records if r.fsr is not None]
    tp = sum(r.tp for r in records)
    fp = sum(r.fp for r in records)
    fn = sum(r.fn for r in records)
    prec_e, rec_e, f1_e = f1_from(tp, fp, fn)

    return {
        "n_records": len(records),
        "UCR": boot_mean(ucr_rates),
        "FSR": boot_mean(fsr_rates),
        "EP": boot_ratio([r.cited_relevant for r in records],
                         [r.cited_total for r in records]),
        "DC": boot_ratio([r.diag_covered for r in records],
                         [r.diag_total for r in records]),
        "ETC": boot_ratio([r.event_covered for r in records],
                          [r.event_total for r in records]),
        "ToolEventF1": {"precision": prec_e, "recall": rec_e, "f1": f1_e,
                        "TP": tp, "FP": fp, "FN": fn},
        "ClaimsPerRec": boot_mean([r.n_verifiable for r in records]),
        "cite_rate": (sum(r.claims_with_citations for r in records)
                      / max(1, sum(r.n_verifiable for r in records))),
        "total_claims": sum(r.n_verifiable for r in records),
        "total_laundered": sum(r.n_laundered for r in records),
        "per_record_ucr": ucr_rates,
        "per_record_fsr": fsr_rates,
    }


__all__ = ["RecordCounts", "merge_events", "score_record", "aggregate", "f1_from",
           "EVENT_CTYPES"]
