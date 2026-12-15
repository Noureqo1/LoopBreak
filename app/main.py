"""DriftOff — Streamlit UI (Module 4). Presentation only: every number comes from the driftoff engine at runtime.

Run with `make app` (or `.venv/Scripts/python -m streamlit run app/main.py`).
Flow: pick a profile or upload a log -> see your pattern -> drag sliders -> see the payoff.
Main view copy has no math words; the theory lives in the "Show the math" tab.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from driftoff import io as dio
from driftoff import levers as lv
from driftoff import markov as m
from driftoff.config import (DEFAULT_ALPHA, DISTRACTION_STATES, FOCUS_STATE, MAX_GAP_HOURS, MIN_TRANSITIONS_PER_ROW,
                             SLOT_MINUTES, STATES, WAKING_HOURS)
from driftoff.estimation import count_transitions, data_health, estimate_P
from driftoff.synthetic import ARCHETYPES

ROOT = Path(__file__).resolve().parent.parent
PRESET_DIR = ROOT / "data" / "presets"
MY_LOG = Path(os.environ.get("DRIFTOFF_LOG", ROOT / "data" / "my_log.csv"))
SOURCES = ["A demo profile", "Upload a log", "My check-in log"]

# Reference palette (dataviz skill): one hue for magnitude, gray for "context", blue ramp for the heat-map.
BLUE, GRAY = "#257de0", "#b4b4b4"
BLUES = [[0.0, "#f4f8fd"], [0.15, "#cce3fd"], [0.35, "#84b9f3"], [0.6, "#338ced"], [0.8, "#1b64be"], [1.0, "#0e3d7e"]]
N = len(STATES)


# --------------------------------------------------------------------------- formatting helpers
def fmt_minutes(minutes):
    """Plain duration: '35 min' or '2.4 h'."""
    if not np.isfinite(minutes):
        return "never"
    return f"{minutes:.0f} min" if minutes < 90 else f"{minutes / 60:.1f} h"


def preset_path(name):
    return PRESET_DIR / f"{name.lower().replace('-', '_').replace(' ', '_')}.csv"


# --------------------------------------------------------------------------- data + engine (cached)
@st.cache_data(show_spinner=False)
def load_file(path, mtime):
    """Read a log from disk. ``mtime`` is part of the cache key, so a new check-in refreshes the result."""
    df, issues = dio.read_log(path)
    return df, issues


@st.cache_data(show_spinner=False)
def load_upload(name, data):
    import io as _io
    df, issues = dio.read_log(_io.BytesIO(data), fmt="json" if name.lower().endswith(".json") else "csv")
    return df, issues


@st.cache_data(show_spinner=False)
def analyse(df, alpha):
    """Log -> slots -> counts -> P -> everything the pages show. Raises HypothesisError if PF does not apply."""
    segments = dio.to_slots(df)
    counts = count_transitions(segments, N)
    health = data_health(counts, alpha)
    P = estimate_P(segments, N, alpha)
    pi = m.stationary(P)  # checks irreducibility
    return {
        "counts": counts, "health": health, "P": P, "pi": pi,
        "hours": m.hours_per_day(pi), "dwell_min": m.slots_to_minutes(m.expected_dwell(P)),
        "passage_min": m.slots_to_minutes(m.mean_first_passage(P)),
        "relax_min": float(m.slots_to_minutes(m.relaxation_time(P))),
        "moduli": m.eigenvalue_moduli(P), "first": df["timestamp"].min(), "last": df["timestamp"].max(),
    }


# --------------------------------------------------------------------------- charts
def hours_chart(hours, highlight=None):
    colors = [BLUE if highlight is None or s == highlight else "#84b9f3" for s in STATES]
    fig = go.Figure(go.Bar(
        x=hours, y=STATES, orientation="h", marker_color=colors, marker_line_width=0,
        text=[f"{h:.1f} h" for h in hours], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.2f} h/day<extra></extra>"))
    fig.update_layout(height=260, margin=dict(l=10, r=40, t=10, b=30), bargap=0.35,
                      xaxis_title=f"hours per {WAKING_HOURS}-hour waking day", yaxis=dict(autorange="reversed"))
    return fig


def switch_heatmap(P):
    pct = P * 100
    fig = go.Figure(go.Heatmap(
        z=pct, x=STATES, y=STATES, colorscale=BLUES, zmin=0, zmax=100, xgap=2, ygap=2,
        text=[[f"{v:.0f}%" for v in row] for row in pct], texttemplate="%{text}", showscale=False,
        hovertemplate="right now: %{y}<br>next 5 min: %{x}<br>chance: %{z:.1f}%<extra></extra>"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(title="what you do next", side="top"),
                      yaxis=dict(title="what you're doing now", autorange="reversed"))
    return fig


def before_after_chart(h_before, h_after):
    fig = go.Figure([
        go.Bar(name="Now", x=STATES, y=h_before, marker_color=GRAY, marker_line_width=0,
               hovertemplate="%{x}: %{y:.2f} h/day now<extra></extra>"),
        go.Bar(name="With your changes", x=STATES, y=h_after, marker_color=BLUE, marker_line_width=0,
               hovertemplate="%{x}: %{y:.2f} h/day with changes<extra></extra>"),
    ])
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06, height=320,
                      margin=dict(l=10, r=10, t=30, b=10), yaxis_title="hours per day",
                      legend=dict(orientation="h", y=1.12, x=0))
    return fig


def bounce_chart(minutes, focus):
    others = [s for s in STATES if s != focus]
    vals = [minutes[STATES.index(s)] for s in others]
    fig = go.Figure(go.Bar(
        x=vals, y=others, orientation="h", marker_color=BLUE, marker_line_width=0,
        text=[f"{v:.0f} min" for v in vals], textposition="outside", cliponaxis=False,
        hovertemplate="from %{y}: %{x:.0f} min<extra></extra>"))
    fig.update_layout(height=230, margin=dict(l=10, r=60, t=10, b=30), bargap=0.35,
                      xaxis_title=f"average minutes until you're back in {focus}", yaxis=dict(autorange="reversed"))
    return fig


# --------------------------------------------------------------------------- page sections
def health_badge(h, issues):
    days, thin = h["days"], [STATES[i] for i in h["thin_states"]]
    if not h["primitive"]:
        st.error("**Model health: can't trust the long-run picture yet.** Some activities never lead to others in "
                 "this log, so there is no single long-run pattern. Log more, or raise the smoothing in *Advanced*.")
    elif thin or days < 3:
        why = f"few switches seen out of: {', '.join(thin)}" if thin else "less than 3 days logged"
        st.warning(f"**Model health: early estimate.** {days:.1f} days of data, {h['transitions']} switches; {why}. "
                   "The numbers will move as you log more.")
    else:
        st.success(f"**Model health: good.** {days:.1f} days of data, {h['transitions']} switches, every activity "
                   f"seen at least {MIN_TRANSITIONS_PER_ROW} times.")
    if issues:
        with st.expander(f"Import notes ({len(issues)})"):
            for note in issues:
                st.write("• " + note)


def pattern_tab(r, focus):
    P, pi, hours = r["P"], r["pi"], r["hours"]
    f = STATES.index(focus)
    distractions = [STATES.index(s) for s in DISTRACTION_STATES if s != focus]
    worst = max(distractions, key=lambda i: hours[i])
    sticky = max(distractions, key=lambda i: r["dwell_min"][i])

    st.subheader("Your day, as it is now")
    st.markdown(f"If nothing changes, you'll spend about **{hours[worst]:.1f} h** of a {WAKING_HOURS}-hour waking day "
                f"in **{STATES[worst]}** and **{hours[f]:.1f} h** in **{focus}**.")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{focus} per day", f"{hours[f]:.1f} h")
    c2.metric(f"{STATES[worst]} per day", f"{hours[worst]:.1f} h")
    c3.metric("All distractions per day", f"{sum(hours[i] for i in distractions):.1f} h")
    st.plotly_chart(hours_chart(hours, highlight=focus), width="stretch")

    st.subheader("Where you get pulled in")
    flow = pi[:, None] * P  # long-run share of all 5-minute steps that go i -> j
    into = [(flow[i, sticky], i) for i in range(N) if i != sticky]
    gate_share, gate = max(into)
    total_in = sum(v for v, _ in into)
    st.markdown(
        f"- **Stickiest loop: {STATES[sticky]}.** Each time you land there you stay about "
        f"**{fmt_minutes(r['dwell_min'][sticky])}** ({P[sticky, sticky]:.0%} chance of still being there "
        f"{SLOT_MINUTES} minutes later).\n"
        f"- **Main way in: {STATES[gate]}.** {gate_share / total_in:.0%} of the times you enter {STATES[sticky]}, "
        f"you came straight from {STATES[gate]}.")
    st.caption("Each square: if you're doing the row activity now, the chance you're doing the column activity "
               f"{SLOT_MINUTES} minutes later. The diagonal is how sticky each activity is.")
    st.plotly_chart(switch_heatmap(P), width="stretch")

    st.subheader("Bounce-back")
    back = r["passage_min"][:, f]
    st.markdown(f"After you slip into **{STATES[sticky]}**, it takes on average **{fmt_minutes(back[sticky])}** to "
                f"get back to {focus}. After any disruption, your day settles back into its usual rhythm in about "
                f"**{fmt_minutes(r['relax_min'])}**.")
    st.plotly_chart(bounce_chart(back, focus), width="stretch")


def lever_label(lever):
    row, src, dst = STATES[lever.row], STATES[lever.src], STATES[lever.dst]
    if lever.src == lever.row:
        return f"In {row}: switch to {dst} instead of staying"
    if lever.dst == lever.row:
        return f"In {row}: stay instead of drifting to {src}"
    return f"In {row}: go to {dst} instead of {src}"


def pct_slider(label, available, key):
    """Slider in percentage points from 0 to the probability that is available to move (as a float)."""
    most = float(np.floor(available * 1000) / 10)  # one decimal, never above what is there
    if most < 0.1:
        st.slider(label, 0.0, 1.0, 0.0, key=key, disabled=True, format="%.1f%%",
                  help="Nothing to move: this almost never happens.")
        return 0.0
    step = 0.5 if most >= 5 else 0.1
    return st.slider(label, 0.0, most, 0.0, step, key=key, format="%.1f%%")


def fixes_tab(r, focus):
    P, pi = r["P"], r["pi"]
    f = STATES.index(focus)
    ranked = lv.rank_levers(P, target=f, delta=0.05)
    top = ranked[:3]

    st.subheader("Top 3 fixes")
    st.caption(f"We tried every single habit change of 5% and ranked them by how much {focus} time they buy back.")
    for k, lever in enumerate(top, 1):
        st.markdown(f"**{k}.** {lv.describe_lever(lever, STATES)}")

    st.subheader("What if…")
    st.caption("Drag a slider to make that change bigger. Changes add up.")
    changes = []
    for k, lever in enumerate(top):
        pts = pct_slider(f"{lever_label(lever)} (extra % of the time)", P[lever.row, lever.src], f"lever_{k}")
        changes.append((lever.row, lever.src, lever.dst, pts / 100))

    with st.expander("Try your own change"):
        a, b, c = st.columns(3)
        row = a.selectbox("When I'm in", STATES, index=STATES.index("Quick Check"), key="own_row")
        src = b.selectbox("instead of", STATES, index=STATES.index("Social Feed"), key="own_src")
        dst = c.selectbox("I'll go to", STATES, index=f, key="own_dst")
        i, s, d = STATES.index(row), STATES.index(src), STATES.index(dst)
        if s == d:
            st.info("Pick two different activities.")
        else:
            pts = pct_slider(f"How often (% of the time; {row} → {src} happens {P[i, s]:.0%} now)", P[i, s],
                             "own_pts")
            changes.append((i, s, d, pts / 100))

    P2 = lv.apply_changes(P, changes)
    try:
        pi2 = m.stationary(P2)
    except m.HypothesisError:
        st.error("That change would cut an activity off completely, so there is no long-run pattern to show. "
                 "Try a smaller change.")
        return
    gain = lv.share_to_minutes(pi2[f] - pi[f])
    sticky = max((STATES.index(s) for s in DISTRACTION_STATES if s != focus), key=lambda i: r["dwell_min"][i])
    back_before = r["passage_min"][sticky, f]
    back_after = float(m.slots_to_minutes(m.mean_first_passage(P2)[sticky, f]))
    c1, c2 = st.columns(2)
    faster = back_after - back_before
    c1.metric(f"{focus} per day", f"{pi2[f] * WAKING_HOURS:.1f} h",
              f"{gain:+.0f} min/day" if abs(gain) >= 0.5 else None)
    c2.metric(f"Back to {focus} after {STATES[sticky]}", fmt_minutes(back_after),
              f"{faster:+.0f} min" if abs(faster) >= 0.5 else None, delta_color="inverse")
    st.plotly_chart(before_after_chart(r["hours"], m.hours_per_day(pi2)), width="stretch")


def checkin_tab():
    st.subheader("What are you doing right now?")
    st.caption(f"Tap whenever you switch. Saved only on this computer ({MY_LOG.name}). A gap of more than "
               f"{MAX_GAP_HOURS} hours between check-ins counts as a break (sleep, away), not a switch.")
    cols = st.columns(N)
    for col, state in zip(cols, STATES):
        if col.button(state, key=f"checkin_{state}", width="stretch"):
            dio.append_checkin(MY_LOG, state)
            st.success(f"Logged: {state}")
    if MY_LOG.exists():
        df, _ = dio.read_log(MY_LOG)
        st.write(f"{len(df)} check-ins so far. Latest:")
        st.dataframe(df.tail(10).iloc[::-1], hide_index=True, width="stretch")


def math_tab(r, focus):
    P, pi, h = r["P"], r["pi"], r["health"]
    f = STATES.index(focus)
    st.markdown("Everything above is computed from the estimated transition matrix $P$ "
                r"($P_{ij} = \Pr(\text{next}=j \mid \text{now}=i)$, one step = "
                f"{SLOT_MINUTES} min) using the Perron–Frobenius theorem.")
    st.markdown("**Hypotheses (checked at runtime)**")
    st.table(pd.DataFrame({
        "check": ["stochastic (rows sum to 1)", "irreducible (strongly connected)", "primitive (some Pᵏ > 0)",
                  "enough data per row"],
        "result": ["yes" if h[k] else "NO" for k in ("stochastic", "irreducible", "primitive")]
                  + ["yes" if h["enough_data"] else f"no (< {MIN_TRANSITIONS_PER_ROW}: "
                     + ", ".join(STATES[i] for i in h["thin_states"]) + ")"],
    }))
    st.markdown(f"Additive (Laplace) smoothing: $\\alpha = {h['alpha']}$, "
                r"$P_{ij} = (c_{ij}+\alpha)/(\sum_j c_{ij} + n\alpha)$ — makes $P$ primitive but biases it "
                "towards uniform rows.")
    st.markdown("**Estimated transition matrix $P$**")
    st.dataframe(pd.DataFrame(P, index=STATES, columns=STATES).style.format("{:.3f}"), width="stretch")
    st.markdown(r"**Stationary distribution** $\pi$ (left eigenvector for $\lambda_1 = 1$, $\pi^T P = \pi^T$, "
                r"$\sum \pi_i = 1$) and the quantities derived from it")
    st.dataframe(pd.DataFrame({
        "π": pi, "hours/day = π·" + str(WAKING_HOURS): r["hours"],
        "dwell 1/(1−P_ii) [min]": r["dwell_min"], "return time 1/π [min]": m.slots_to_minutes(1 / pi),
        f"first passage to {focus} [min]": r["passage_min"][:, f],
    }, index=STATES).style.format("{:.3f}"), width="stretch")
    mods = r["moduli"]
    st.markdown(f"**Eigenvalue moduli** |λ|: {', '.join(f'{v:.4f}' for v in mods)}  \n"
                f"|λ₂| = {mods[1]:.4f} · spectral gap 1 − |λ₂| = {1 - mods[1]:.4f} · relaxation time "
                f"1/(1 − |λ₂|) ≈ {r['relax_min'] / SLOT_MINUTES:.1f} steps ({r['relax_min']:.0f} min). "
                r"Convergence: $\|\mu_0^T P^k - \pi^T\| = O(|\lambda_2|^k)$.")
    st.markdown(r"First passage: $m_{ij} = (Z_{jj} - Z_{ij})/\pi_j$ with fundamental matrix "
                r"$Z = (I - P + \mathbf{1}\pi^T)^{-1}$.")
    top = lv.rank_levers(P, target=f)[0]
    st.markdown(rf"**Sensitivity of the top fix** ($E$ moves {top.delta:.2f} in row {STATES[top.row]}): "
                rf"first order $\pi^T E Z$ gives {top.first_order:+.4f}, exact recompute of $\tilde\pi$ gives "
                rf"{top.gain_share:+.4f} in the {focus} share.")
    st.caption("Caveat: the model assumes the next activity depends only on the current one (memoryless). Real "
               "attention also depends on the time of day and on what happened earlier.")


# --------------------------------------------------------------------------- page
def main():
    st.set_page_config(page_title="DriftOff", layout="wide")
    st.title("DriftOff")
    st.caption("Where your time really goes, how sticky your distraction loops are, and which one habit change "
               "buys back the most focus time. Everything stays on this computer.")

    with st.sidebar:
        st.header("Whose day?")
        source = st.radio("Data", SOURCES, key="source", label_visibility="collapsed")
        df, issues = None, []
        try:
            if source == SOURCES[0]:
                name = st.selectbox("Profile", list(ARCHETYPES), index=1, key="preset")
                path = preset_path(name)
                if path.exists():
                    df, issues = load_file(str(path), path.stat().st_mtime)
                else:
                    st.error("Demo profiles are missing. Run `make presets` first.")
            elif source == SOURCES[1]:
                up = st.file_uploader("CSV or JSON with columns timestamp, state", type=["csv", "json"])
                if up is not None:
                    df, issues = load_upload(up.name, up.getvalue())
            elif MY_LOG.exists():
                df, issues = load_file(str(MY_LOG), MY_LOG.stat().st_mtime)
        except ValueError as err:
            st.error(f"Couldn't read that log: {err}")
        focus = st.selectbox("What counts as focus time?", STATES, index=STATES.index(FOCUS_STATE), key="focus")
        with st.expander("Advanced"):
            alpha = st.slider("Smoothing", 0.0, 5.0, float(DEFAULT_ALPHA), 0.1, key="alpha",
                              help="Adds a small imaginary count to every possible switch, so a switch you "
                                   "haven't logged yet isn't treated as impossible. Higher = more cautious.")

    tabs = st.tabs(["Your pattern", "Fix it", "Check in", "Show the math"])
    with tabs[2]:
        checkin_tab()

    if df is None or len(df) < 2:
        msg = {SOURCES[1]: "Upload a log to get started.",
               SOURCES[2]: "No check-ins yet. Use the **Check in** tab each time you switch activity, "
                           "then come back here."}.get(source, "Pick a profile in the sidebar.")
        for t in (tabs[0], tabs[1], tabs[3]):
            t.info(msg)
        return
    try:
        r = analyse(df, alpha)
    except m.HypothesisError:
        for t in (tabs[0], tabs[1], tabs[3]):
            t.error("This log doesn't show how you move between all activities yet, so there's no reliable "
                    "long-run picture. Log more, or raise *Smoothing* under *Advanced* in the sidebar.")
        return

    st.sidebar.caption(f"{r['first']:%d %b %Y} – {r['last']:%d %b %Y} · {r['health']['days']:.1f} days of "
                       f"{SLOT_MINUTES}-minute slots")
    with tabs[0]:
        health_badge(r["health"], issues)
        pattern_tab(r, focus)
    with tabs[1]:
        fixes_tab(r, focus)
    with tabs[3]:
        math_tab(r, focus)


main()
