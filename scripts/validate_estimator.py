"""Phase 3d: does the estimator recover a known chain, and how much data does it need?

Run with `make validate` (or `python scripts/validate_estimator.py`). For each archetype and N logged slots we simulate
a timeline from the TRUE P, estimate P_hat with Laplace smoothing, and measure

    max |P_hat - P|          (worst single transition probability)
    ||pi_hat - pi||_1        (long-run time mix)
    | |lam2_hat| - |lam2| |  (recovery speed)

Saves docs/figs/estimator_error.png (error vs N) and docs/figs/alpha_bias.png (effect of the smoothing strength alpha
when data is thin). A real user logs ~192 slots/day, so N = 500 is ~2.5 days.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from driftoff import markov as m
from driftoff.config import DEFAULT_ALPHA, SLOTS_PER_DAY
from driftoff.estimation import estimate_P
from driftoff.synthetic import ARCHETYPES, simulate

FIG_DIR = Path(__file__).resolve().parent.parent / "docs" / "figs"
NS = [500, 5_000, 50_000, 500_000]
ALPHAS = [0.01, 0.5, 2.0, 5.0]
SEEDS = [0, 1, 2]
METRICS = ["max|P_hat-P|", "L1(pi_hat-pi)", "|lam2 error|"]


def errors(P, P_hat):
    """The three error measures between the true and the estimated chain."""
    return (
        float(np.abs(P_hat - P).max()),
        float(np.abs(m.stationary(P_hat) - m.stationary(P)).sum()),
        abs(m.second_eigenvalue(P_hat) - m.second_eigenvalue(P)),
    )


def error_vs_n(P, ns=NS, seeds=SEEDS, alpha=DEFAULT_ALPHA):
    """Mean (over seeds) of each error measure for every N. Shape (len(ns), 3)."""
    out = np.zeros((len(ns), 3))
    for k, n_steps in enumerate(ns):
        out[k] = np.mean([errors(P, estimate_P(simulate(P, n_steps, rng=seed), len(P), alpha)) for seed in seeds],
                         axis=0)
    return out


def error_vs_alpha(P, n_steps, alphas=ALPHAS, seeds=range(20)):
    """Mean L1 error of pi_hat for each alpha at a fixed (small) N."""
    paths = [simulate(P, n_steps, rng=100 + s) for s in seeds]
    return np.array([np.mean([errors(P, estimate_P(p, len(P), a))[1] for p in paths]) for a in alphas])


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    print(f"Estimator error vs number of logged slots N (alpha = {DEFAULT_ALPHA}, mean of {len(SEEDS)} seeds)\n")
    for name, P in ARCHETYPES.items():
        results[name] = err = error_vs_n(P)
        print(f"== {name}  (true |lambda_2| = {m.second_eigenvalue(P):.3f})")
        print(f"   {'N':>8s} {'days':>7s} " + " ".join(f"{h:>15s}" for h in METRICS))
        for n_steps, row in zip(NS, err):
            print(f"   {n_steps:8d} {n_steps / SLOTS_PER_DAY:7.1f} " + " ".join(f"{v:15.4f}" for v in row))
        print()

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    for ax, k, title in zip(axes, range(3), METRICS):
        for name, err in results.items():
            ax.loglog(NS, err[:, k], "o-", label=name)
        ax.loglog(NS, err[0, k] * np.sqrt(NS[0] / np.array(NS)), "k--", lw=0.8, label=r"$\propto 1/\sqrt{N}$")
        ax.set_title(title)
        ax.set_xlabel("logged slots N")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("mean error")
    axes[0].legend(fontsize=8)
    fig.suptitle("Estimating P from a simulated log: error shrinks like 1/sqrt(N)")
    fig.tight_layout()
    out = FIG_DIR / "estimator_error.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)

    small_ns = [200, 500, 2_000]
    print("\nEffect of smoothing alpha on L1(pi_hat - pi), Afternoon Doomscroller, mean of 20 seeds")
    print(f"   {'N':>6s} " + " ".join(f"{'a=' + str(a):>9s}" for a in ALPHAS))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    P = ARCHETYPES["Afternoon Doomscroller"]
    for n_steps in small_ns:
        e = error_vs_alpha(P, n_steps)
        print(f"   {n_steps:6d} " + " ".join(f"{v:9.4f}" for v in e))
        ax.semilogx(ALPHAS, e, "o-", label=f"N = {n_steps} (~{n_steps / SLOTS_PER_DAY:.1f} days)")
    ax.set_xlabel("smoothing strength alpha")
    ax.set_ylabel(r"mean $\|\hat\pi-\pi\|_1$")
    ax.set_title("Smoothing: a little stabilises, a lot biases towards uniform")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = FIG_DIR / "alpha_bias.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
