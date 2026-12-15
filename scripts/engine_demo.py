"""Phase 2 smoke test: print every engine quantity for the Afternoon-Doomscroller chain.

Run with `make engine` (or `python scripts/engine_demo.py`). Uses only driftoff.markov, so this is what the UI and
report will see. The pi and |lambda_2| here must match the Phase-1 numbers from `make demo`.
"""

import numpy as np

from driftoff import markov as m
from driftoff.config import SLOT_MINUTES, STATES, WAKING_HOURS
from pf_demo import P_DOOMSCROLLER


def main():
    P = P_DOOMSCROLLER
    np.set_printoptions(linewidth=120, precision=4, suppress=True)

    print("=== Model health (hypotheses checked at runtime)")
    for name, ok in m.check_hypotheses(P).items():
        print(f"  {name:12s} {'yes' if ok else 'NO'}")

    pi = m.stationary(P)
    hours = m.hours_per_day(pi)
    dwell = m.slots_to_minutes(m.expected_dwell(P))
    ret = m.slots_to_minutes(m.mean_return_time(P))
    print(f"\n=== Long-run day ({WAKING_HOURS} waking hours, {SLOT_MINUTES}-min slots)")
    print(f"  {'state':16s} {'share':>6s} {'h/day':>6s} {'dwell/visit':>12s} {'back every':>11s}")
    for s, p, h, d, r in zip(STATES, pi, hours, dwell, ret):
        print(f"  {s:16s} {p:6.1%} {h:6.2f} {d:9.1f} min {r:7.1f} min")

    lam2, gap, relax = m.second_eigenvalue(P), m.spectral_gap(P), m.relaxation_time(P)
    print("\n=== Recovery speed")
    print(f"  |lambda_2| = {lam2:.4f}   gap = {gap:.4f}   relaxation ~ {relax:.1f} slots "
          f"(~{m.slots_to_minutes(relax):.0f} min)")

    target = STATES.index("Deep Work")
    M = m.slots_to_minutes(m.mean_first_passage(P)[:, target])
    print(f"\n=== Bounce-back: average time to reach '{STATES[target]}'")
    for i, s in enumerate(STATES):
        if i != target:
            print(f"  from {s:16s} {M[i]:7.1f} min  (~{M[i] / 60:.1f} h)")


if __name__ == "__main__":
    main()
