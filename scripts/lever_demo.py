"""Phase 4: rank every single-habit tweak for the Afternoon Doomscroller and check the sensitivity formula.

Run with `make levers` (or `python scripts/lever_demo.py`). Prints the top levers in plain English, then compares the
first-order prediction d pi^T ~= pi^T E Z with the exact recompute for two levers over a range of delta, and saves
docs/figs/lever_first_order.png.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from driftoff import levers as lv
from driftoff import markov as m
from driftoff.config import FOCUS_STATE, STATES
from driftoff.synthetic import AFTERNOON_DOOMSCROLLER

FIG_DIR = Path(__file__).resolve().parent.parent / "docs" / "figs"


def sweep(P, i, src, dst, target, deltas):
    """Exact and first-order change of pi[target] for each delta of one lever."""
    pi = m.stationary(P)
    exact = [m.stationary(lv.perturb(P, i, src, dst, d))[target] - pi[target] for d in deltas]
    first = [lv.first_order_change(P, lv.perturbation_matrix(len(P), i, src, dst, d))[target] for d in deltas]
    return np.array(exact), np.array(first)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the sentences contain '→'; Windows consoles default to cp1252
    P = AFTERNOON_DOOMSCROLLER
    target = STATES.index(FOCUS_STATE)
    pi = m.stationary(P)
    print(f"Afternoon Doomscroller: {FOCUS_STATE} share now {pi[target]:.1%} "
          f"(~{lv.share_to_minutes(pi[target]):.0f} min/day)\n")

    ranked = lv.rank_levers(P, target=target, delta=0.05)
    print(f"Top 10 of {len(ranked)} single tweaks (each moves 5 points of probability):")
    print(f"  {'#':>2s} {'exact gain':>10s} {'1st order':>9s}  sentence")
    for k, lever in enumerate(ranked[:10], 1):
        print(f"  {k:2d} {lever.gain_share:+10.4f} {lever.first_order:+9.4f}  {lv.describe_lever(lever, STATES)}")

    qc, sf, dl = (STATES.index(s) for s in ("Quick Check", "Social Feed", "Doomscroll Loop"))
    deltas = np.linspace(0.0, 0.15, 31)
    cases = {
        "Quick Check: Social Feed -> Deep Work": (qc, sf, target),
        "Doomscroll Loop: stay -> Deep Work": (dl, dl, target),
    }
    print("\nFirst-order (pi^T E Z) vs exact, delta = 0.05:")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for label, (i, src, dst) in cases.items():
        exact, first = sweep(P, i, src, dst, target, deltas)
        k = int(np.argmin(np.abs(deltas - 0.05)))
        print(f"  {label:40s} first-order {first[k]:+.4f}   exact {exact[k]:+.4f}   "
              f"(~{lv.share_to_minutes(exact[k]):+.0f} min/day)")
        line, = ax.plot(deltas, exact, "-", label=f"{label} (exact)")
        ax.plot(deltas, first, "--", color=line.get_color(), label="first order")
    ax.set_xlabel("probability moved, delta")
    ax.set_ylabel(f"change in long-run {FOCUS_STATE} share")
    ax.set_title(r"Sensitivity $d\pi^T \approx \pi^T E Z$ vs exact recompute")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "lever_first_order.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
