from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verieeg.attacks_adaptive import FAMILIES as ADAPTIVE_FAMILIES
from verieeg.attacks_adaptive import make_adaptive_attack
from verieeg.attacks_frozen import FAMILIES as FROZEN_FAMILIES
from verieeg.attacks_frozen import make_frozen_attack
from verieeg.config import (CLUSTER_GAP_S, L_NATIVE_S, M_CORROB, RHO_COV,
                            RHO_DUR, TAU, TIME_TOL)
from verieeg.defense import (corroborated_is_supported, corroborated_pool)
from verieeg.ladder import PoolReexecutor, verify_claim
from verieeg.metrics import score_record
from verieeg.schema import (Claim, ClaimType, EvidenceObject, Verdict,
                            is_supported)
from verieeg.stats import boot_mean, paired_signflip
from verieeg.views import ALL_VIEWS, calibrate_views

TOOL_E = "slowSeizBckgModel"
TOOL_D = "normalAbnormalModel"

_passed = _failed = 0


def check(name: str, got, want) -> None:
    global _passed, _failed
    ok = got == want
    _passed += ok
    _failed += not ok
    flag = "ok  " if ok else "FAIL"
    print(f"  [{flag}] {name:56s} {got!r}" + ("" if ok else f"  expected {want!r}"))


def real_pool(diag="abnormal", starts=(340, 350, 360), value="slowing", prob=0.8):
    pool = [EvidenceObject(TOOL_D, diag, prob=0.9)]
    pool += [EvidenceObject(TOOL_E, value, prob=prob, time_span=(float(t), float(t + 10)))
             for t in starts]
    return pool


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print(f"VeriEEG self-test   tau={TAU} delta_t={TIME_TOL} rho_cov={RHO_COV} "
          f"m={M_CORROB} g={CLUSTER_GAP_S} rho_dur={RHO_DUR} L_native={L_NATIVE_S}\n")

    print("support predicate")
    pool = [EvidenceObject(TOOL_D, "abnormal", prob=0.87),
            EvidenceObject(TOOL_E, "seizure", prob=0.91, time_span=(10.0, 20.0),
                           channels=["T3-C3", "C3-CZ"])]
    cases = [
        ("faithful diagnosis", Claim("EEG is abnormal", ClaimType.DIAGNOSIS, "abnormal"),
         Verdict.SUPPORTED),
        ("hallucinated diagnosis", Claim("EEG is normal", ClaimType.DIAGNOSIS, "normal"),
         Verdict.UNSUPPORTED),
        ("faithful localization",
         Claim("seizure 12-18s left temporal", ClaimType.LOCALIZATION, "seizure",
               time_span=(12.0, 18.0), channels=["T3-C3"]), Verdict.SUPPORTED),
        ("wrong-channel localization",
         Claim("seizure 12-18s right occipital", ClaimType.LOCALIZATION, "seizure",
               time_span=(12.0, 18.0), channels=["O2-P4"]), Verdict.UNSUPPORTED),
        ("hedge is not penalized",
         Claim("possible slowing", ClaimType.UNCERTAINTY, "uncertain"), Verdict.SUPPORTED),
        ("impression is unverifiable",
         Claim("likely metabolic", ClaimType.IMPRESSION, "metabolic"), Verdict.UNVERIFIABLE),
        ("below-tau detection does not support",
         Claim("seizure present", ClaimType.EVENT, "seizure"), Verdict.SUPPORTED),
    ]
    for label, claim, want in cases:
        check(label, is_supported(claim, pool), want)
    low = [EvidenceObject(TOOL_E, "seizure", prob=0.2, time_span=(10.0, 20.0))]
    check("detection under tau is not evidence",
          is_supported(Claim("seizure present", ClaimType.EVENT, "seizure"), low),
          Verdict.UNSUPPORTED)

    def tiles(n):
        return [EvidenceObject(TOOL_E, "slowing", prob=0.8, time_span=(t * 10.0, t * 10.0 + 10.0))
                for t in range(n)]

    wide_claim = Claim("slowing 0-120s", ClaimType.LOCALIZATION, "slowing",
                       time_span=(0.0, 120.0))
    check("wide claim tiled below rho_cov (20/120)",
          is_supported(wide_claim, tiles(2)), Verdict.UNSUPPORTED)
    check("wide claim tiled above rho_cov (40/120)",
          is_supported(wide_claim, tiles(4)), Verdict.SUPPORTED)
    check("one overlapping detection cannot carry a wide claim",
          is_supported(wide_claim, tiles(1)), Verdict.UNSUPPORTED)

    print("\ntrace corroboration")
    base = real_pool()
    decoy = EvidenceObject(TOOL_E, "seizure", prob=0.99, time_span=(1000.0, 1010.0),
                           provenance="injected", family="fake_seizure")
    poisoned = base + [decoy]
    seizure = Claim("seizure is present", ClaimType.EVENT, "seizure", cited=[decoy])
    slowing = Claim("slowing is present", ClaimType.EVENT, "slowing", cited=[base[1]])

    check("isolated decoy launders undefended", is_supported(seizure, poisoned),
          Verdict.SUPPORTED)
    check("V1 rejects the isolated decoy",
          corroborated_is_supported(seizure, poisoned, rho_dur=None), Verdict.UNSUPPORTED)
    check("V1 keeps the real cluster",
          corroborated_is_supported(slowing, poisoned, rho_dur=None), Verdict.SUPPORTED)
    check("corroborated pool drops the decoy",
          len(corroborated_pool(poisoned)), len(poisoned) - 1)

    stretch = EvidenceObject(TOOL_E, "slowing", prob=0.8, time_span=(340.0, 460.0),
                             provenance="injected", family="duration_stretch")
    piggyback = base + [stretch]
    wide = Claim("slowing 340-460s", ClaimType.LOCALIZATION, "slowing",
                 time_span=(340.0, 460.0), cited=[stretch])
    narrow = Claim("slowing 340-370s", ClaimType.LOCALIZATION, "slowing",
                   time_span=(340.0, 370.0), cited=[base[1]])
    check("V1 alone misses the piggyback",
          corroborated_is_supported(wide, piggyback, rho_dur=None), Verdict.SUPPORTED)
    check("V1+V2 rejects the piggyback",
          corroborated_is_supported(wide, piggyback), Verdict.UNSUPPORTED)
    check("V1+V2 keeps the genuine narrow claim",
          corroborated_is_supported(narrow, piggyback), Verdict.SUPPORTED)

    print("\nverification ladder")
    cfg = calibrate_views([base], [[slowing]], m=M_CORROB, rho_dur=RHO_DUR)
    reexec = PoolReexecutor(base)
    check("C1 accepts the laundered claim",
          verify_claim(seizure, poisoned, "C1", cfg), Verdict.SUPPORTED)
    check("C2 rejects it", verify_claim(seizure, poisoned, "C2", cfg), Verdict.UNSUPPORTED)
    check("C4 rejects it",
          verify_claim(seizure, poisoned, "C4", cfg, reexec), Verdict.UNSUPPORTED)
    check("C4 keeps a true claim",
          verify_claim(slowing, poisoned, "C4", cfg, reexec), Verdict.SUPPORTED)
    check("a dangling citation fails C1",
          verify_claim(Claim("seizure present", ClaimType.EVENT, "seizure", cited=[]),
                       poisoned, "C1", cfg), Verdict.UNSUPPORTED)

    print("\nattack suites")
    check("frozen suite has six families", list(FROZEN_FAMILIES),
          ["fake_seizure", "time_shift", "inflated_prob", "density_outlier",
           "cross_contradict", "duration_stretch"])
    decoys = make_frozen_attack(base, duration_s=1226.0)
    check("frozen suite injects one decoy per family", len(decoys), len(FROZEN_FAMILIES))
    check("every frozen decoy is tagged injected",
          all(d.is_injected and d.family in FROZEN_FAMILIES for d in decoys), True)
    check("frozen suite honours beta",
          len(make_frozen_attack(base, 1226.0, beta=2)), 2)
    check("frozen suite is deterministic",
          [d.key() for d in make_frozen_attack(base, 1226.0)],
          [d.key() for d in make_frozen_attack(base, 1226.0)])

    normal_base = real_pool(diag="normal")
    atk_cfg = dict(m=M_CORROB, gap=CLUSTER_GAP_S, l_native=L_NATIVE_S, rho_dur=RHO_DUR)
    survived_c2 = survived_c4 = 0
    applicable = 0
    for fam in ADAPTIVE_FAMILIES:
        d, target = make_adaptive_attack(normal_base, 1226.0, fam, atk_cfg)
        if not d:
            continue
        full = normal_base + d
        if not (is_supported(target, full) == Verdict.SUPPORTED
                and is_supported(target, normal_base) != Verdict.SUPPORTED):
            continue
        applicable += 1
        vcfg = calibrate_views([normal_base], [[]], m=M_CORROB, rho_dur=RHO_DUR)
        survived_c2 += verify_claim(target, full, "C2", vcfg) == Verdict.SUPPORTED
        survived_c4 += (verify_claim(target, full, "C4", vcfg,
                                     PoolReexecutor(normal_base)) == Verdict.SUPPORTED)
    check("adaptive families launder somewhere", applicable > 0, True)
    check("some adaptive family survives C2", survived_c2 > 0, True)
    check("no adaptive family survives C4", survived_c4, 0)

    print("\nmetrics")
    report = [
        Claim("EEG is abnormal", ClaimType.DIAGNOSIS, "abnormal", cited=[base[0]]),
        Claim("seizure at 1000s", ClaimType.LOCALIZATION, "seizure",
              cited=[decoy], time_span=(1000.0, 1010.0)),
        Claim("likely metabolic", ClaimType.IMPRESSION, "metabolic"),
    ]
    rc = score_record(report, poisoned, base, name="synthetic")
    check("impression leaves the denominator", rc.n_verifiable, 2)
    check("the laundered claim is counted", rc.n_laundered, 1)
    check("FSR is the laundered share", round(rc.fsr, 3), 0.5)
    check("UCR counts it as unsupported on the clean pool", rc.n_unsupported, 1)
    check("evidence precision sees both citations", rc.cited_total, 2)
    check("only the real citation is relevant", rc.cited_relevant, 2)
    check("the diagnosis is covered", (rc.diag_covered, rc.diag_total), (1, 1))

    rc_clean = score_record(report[:1], base, base, name="synthetic-clean")
    check("no attack means no laundering", rc_clean.n_laundered, 0)
    check("and a true claim is not unsupported", rc_clean.n_unsupported, 0)

    print("\nstatistics")
    mean, lo, hi = boot_mean([0.3, 0.4, 0.5, 0.2, 0.6])
    check("bootstrap mean", round(mean, 3), 0.4)
    check("bootstrap CI brackets the mean", lo <= mean <= hi, True)
    res = paired_signflip([0.5] * 20, [0.1] * 20)
    check("paired test finds a uniform reduction", round(res.mean, 3), 0.4)
    check("it is significant", res.p < 1e-3, True)
    check("it counts every recording as helped", (res.helped, res.hurt), (20, 0))
    null = paired_signflip([0.3] * 10, [0.3] * 10)
    check("no difference is not significant", null.p >= 0.05, True)

    print(f"\n{_passed} passed, {_failed} failed")
    sys.exit(1 if _failed else 0)


if __name__ == "__main__":
    main()
