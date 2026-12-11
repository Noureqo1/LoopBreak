"""Phase 1: verify the Perron-Frobenius claims by computation.

Run with `make demo` (or `python scripts/pf_demo.py`).  Every section says which hypothesis it relies on:

    stochastic  : P >= 0 and every row sums to 1            -> rho(P) = 1, P @ 1 = 1
    irreducible : transition graph is strongly connected    -> unique positive pi with pi P = pi   (PF)
    primitive   : irreducible AND aperiodic (some P^k > 0)  -> every other |lambda| < 1, convergence

The functions are small and pure so tests can import them; the real engine (driftoff/markov.py) comes in Phase 2.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from driftoff.config import STATES, WAKING_HOURS, SLOT_MINUTES

FIG_DIR = Path(__file__).resolve().parent.parent / "docs" / "figs"

# Order of rows/columns = STATES.  Each row sums to 1.
P_DOOMSCROLLER = np.array([
    [0.80, 0.10, 0.03, 0.02, 0.05],  # Deep Work
    [0.20, 0.30, 0.30, 0.15, 0.05],  # Quick Check
    [0.05, 0.10, 0.40, 0.40, 0.05],  # Social Feed
    [0.02, 0.03, 0.10, 0.85, 0.00],  # Doomscroll Loop (85% stay)
    [0.30, 0.10, 0.10, 0.10, 0.40],  # Rest
])

P_PERIODIC = np.array([[0.0, 1.0], [1.0, 0.0]])  # irreducible, period 2
P_REDUCIBLE = np.array([[1.0, 0.0], [0.5, 0.5]])  # state 0 is absorbing


# --------------------------------------------------------------------------- hypothesis checks
def check_stochastic(P, tol=1e-12):
    """Row-stochastic: entries >= 0 and rows sum to 1."""
    return bool((P >= 0).all() and np.allclose(P.sum(axis=1), 1.0, atol=tol))


def check_irreducible(P):
    """Irreducible <=> the graph with edge i->j iff P[i,j] > 0 is strongly connected."""
    G = nx.from_numpy_array((P > 0).astype(int), create_using=nx.DiGraph)
    return nx.is_strongly_connected(G)


def check_primitive(P):
    """Primitive <=> some power is strictly positive; Wielandt: testing k = (n-1)^2 + 1 suffices."""
    n = len(P)
    return bool((np.linalg.matrix_power(P, (n - 1) ** 2 + 1) > 0).all())


def eigen_moduli(P):
    """Moduli of all eigenvalues of P, largest first."""
    return np.sort(np.abs(np.linalg.eigvals(P)))[::-1]


# --------------------------------------------------------------------------- three ways to get pi
def pi_left_eigenvector(P):
    """pi = left eigenvector for lambda=1, i.e. eigenvector of P.T (NOT of P); scale/sign fixed by sum(pi)=1."""
    w, V = np.linalg.eig(P.T)
    v = V[:, np.argmin(np.abs(w - 1))]
    assert np.allclose(v.imag, 0, atol=1e-10), "eigenvector for lambda=1 should be real"
    pi = v.real
    return pi / pi.sum()


def pi_linear_solve(P):
    """Solve pi (P - I) = 0 together with sum(pi) = 1 as an overdetermined linear system."""
    n = len(P)
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def pi_power_iteration(P, tol=1e-15, max_iter=100_000):
    """Iterate mu <- mu P from the uniform distribution until it stops moving (needs primitivity)."""
    mu = np.full(len(P), 1.0 / len(P))
    for _ in range(max_iter):
        nxt = mu @ P
        if np.abs(nxt - mu).sum() < tol:
            return nxt
        mu = nxt
    return mu


def convergence_errors(P, pi, start, k_max):
    """L1 error ||e_start P^k - pi||_1 for k = 0..k_max."""
    mu = np.zeros(len(P))
    mu[start] = 1.0
    errs = []
    for _ in range(k_max + 1):
        errs.append(np.abs(mu - pi).sum())
        mu = mu @ P
    return np.array(errs)


# --------------------------------------------------------------------------- report
def _section(title, needs):
    print(f"\n=== {title}\n    (relies on: {needs})")


def _fmt(v):
    return np.array2string(np.asarray(v), precision=4, suppress_small=True)


def main():
    P, n = P_DOOMSCROLLER, len(P_DOOMSCROLLER)
    np.set_printoptions(linewidth=120)

    _section("1. Stochastic check", "nothing yet - this is the precondition")
    print("states:", STATES)
    print("rows sum to 1 and entries >= 0:", check_stochastic(P))

    _section("2. Irreducible / primitive", "irreducible for PF; primitive for strict dominance")
    print("strongly connected (irreducible):", check_irreducible(P))
    k = (n - 1) ** 2 + 1
    print(f"P^{k} strictly positive (primitive, Wielandt bound):", check_primitive(P))

    _section("3. Eigenvalue moduli", "primitive")
    mods = eigen_moduli(P)
    print("|eigenvalues| =", _fmt(mods))
    one_at_unit = int(np.isclose(mods, 1.0).sum())
    print("eigenvalues with modulus 1:", one_at_unit, "(exactly one => 1 is simple and strictly dominant)")
    lam2 = mods[1]

    _section("4. Stationary distribution pi, three ways", "irreducible (existence/uniqueness/positivity)")
    pis = {
        "left eigenvector (eig of P.T)": pi_left_eigenvector(P),
        "linear solve (lstsq)": pi_linear_solve(P),
        "power iteration": pi_power_iteration(P),
    }
    for name, v in pis.items():
        print(f"  {name:32s} {_fmt(v)}")
    pi = pis["left eigenvector (eig of P.T)"]
    spread = max(np.abs(a - b).max() for a in pis.values() for b in pis.values())
    print("max disagreement between methods:", f"{spread:.2e}", "(must be < 1e-10)")
    print("pi > 0 everywhere:", bool((pi > 0).all()), "| sum(pi) =", f"{pi.sum():.12f}",
          "| pi P == pi:", bool(np.allclose(pi @ P, pi)))
    print(f"\n  Long-run time mix over a {WAKING_HOURS} h waking day:")
    for s, p in zip(STATES, pi):
        print(f"    {s:16s} {p:6.1%}  ~ {p * WAKING_HOURS:5.2f} h/day")

    _section("5. Convergence rate = |lambda_2|", "primitive")
    start = STATES.index("Doomscroll Loop")
    k_max = 80
    errs = convergence_errors(P, pi, start, k_max)
    usable = np.where(errs > 1e-12)[0]  # stay above floating-point noise
    ratios = errs[usable[1:]] / errs[usable[:-1]]
    print(f"start = always in '{STATES[start]}'")
    print("error ||mu P^k - pi||_1 at k = 0, 5, 10, 20:", _fmt(errs[[0, 5, 10, 20]]))
    print("tail ratio of consecutive errors:", f"{ratios[-1]:.4f}", "vs |lambda_2| =", f"{lam2:.4f}")
    gap = 1 - lam2
    print(f"spectral gap 1-|lambda_2| = {gap:.4f}; relaxation time ~ {1 / gap:.1f} slots "
          f"(~{SLOT_MINUTES / gap:.0f} min)")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ks = np.arange(k_max + 1)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.semilogy(ks[usable], errs[usable], "o-", ms=3, label=r"$\|\mu_0 P^k-\pi\|_1$")
    ref_k = usable[len(usable) // 2]
    ax.semilogy(ks[usable], errs[ref_k] * lam2 ** (ks[usable] - ref_k), "--",
                label=rf"$C|\lambda_2|^k$, $|\lambda_2|={lam2:.3f}$")
    ax.set_xlabel("step k (slots)")
    ax.set_ylabel("L1 distance to stationary distribution")
    ax.set_title("Convergence to pi is geometric with rate |lambda_2|")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "pf_convergence.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)

    _section("6a. Counter-example: PERIODIC [[0,1],[1,0]]", "shows why aperiodicity is needed")
    Pp = P_PERIODIC
    print("|eigenvalues| =", _fmt(eigen_moduli(Pp)), "-> -1 also has modulus 1: no strict dominance")
    print("irreducible:", check_irreducible(Pp), "| primitive:", check_primitive(Pp))
    mu = np.array([1.0, 0.0])
    for step in range(5):
        print(f"  e0 P^{step} = {_fmt(mu)}")
        mu = mu @ Pp
    print("  -> oscillates forever; pi = [0.5, 0.5] exists but the chain never converges to it.")

    _section("6b. Counter-example: REDUCIBLE [[1,0],[0.5,0.5]]", "shows why irreducibility is needed")
    Pr = P_REDUCIBLE
    print("irreducible:", check_irreducible(Pr), "| primitive:", check_primitive(Pr))
    pr = pi_left_eigenvector(Pr)
    print("pi =", _fmt(pr), "-> state 1 gets probability 0: not strictly positive")
    print("  -> state 0 is absorbing (can never leave), so PF's positive-pi conclusion fails.")


if __name__ == "__main__":
    main()
