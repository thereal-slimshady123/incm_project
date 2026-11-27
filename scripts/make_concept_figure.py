"""
Explanatory figure for the report (report/figs/concept_models.pdf): how M1, M2 and M3 put the prior into the DDM
and which conditional bias function (CBF) each one predicts. This module holds the model terms and the small
simulation; the print-ready figure is drawn by scripts/make_report_figures.py (Times, 8 pt, column width).

Left: the average path of the decision variable on a zero-contrast trial when the prior favours "right" (no noise,
so only the prior moves it). Right: the CBF from a small simulation of each model at zero contrast, i.e. how much
more often the mouse would choose the expected side, by response-time quintile.

    python scripts/make_concept_figure.py     # same as: python scripts/make_report_figures.py concept
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A = 1.0                                   # bound height
COLORS = {"M1": "#1F77B4", "M2": "#2CA02C", "M3": "#D62728"}
LABELS = {"M1": "M1 start point", "M2": "M2 drift bias", "M3": "M3 growing bias"}
Z, VB, BMAX, TAU = 0.35, 0.55, 1.4, 0.8   # illustrative prior strengths, chosen to give similar overall bias


def prior_terms(model, t):
    """Starting point and drift added by the prior (prior = +1) at time t."""
    x0 = Z * A if model == "M1" else 0.0
    if model == "M2":
        drift = VB * np.ones_like(t)
    elif model == "M3":
        drift = BMAX * t / (t + TAU)
    else:
        drift = np.zeros_like(t)
    return x0, drift


def simulate_cbf(model, n=40000, dt=0.002, t_max=3.0, seed=1):
    """Zero-contrast CBF for prior = +1 (by symmetry the effect for prior = -1 is the mirror image)."""
    rng = np.random.default_rng(seed)
    steps = int(t_max / dt)
    t = np.arange(steps) * dt
    x0, drift = prior_terms(model, t)
    x = np.full(n, x0)
    rt = np.full(n, np.nan)
    choice = np.zeros(n)
    alive = np.ones(n, bool)
    for i in range(steps):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        x[idx] += drift[i] * dt + np.sqrt(dt) * rng.standard_normal(idx.size)
        hit = np.abs(x[idx]) >= A
        rt[idx[hit]] = t[i] + dt
        choice[idx[hit]] = np.sign(x[idx[hit]])
        alive[idx[hit]] = False
    ok = ~np.isnan(rt)
    rt, choice = rt[ok], choice[ok]
    edges = np.quantile(rt, np.linspace(0, 1, 6))
    centre, bias = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rt >= lo) & (rt <= hi)
        centre.append(np.median(rt[m]))
        bias.append(2 * np.mean(choice[m] > 0) - 1)   # P(R | prior R) - P(R | prior L)
    return np.array(centre), np.array(bias)


def main():
    import matplotlib.pyplot as plt
    from make_report_figures import STYLE, concept
    with plt.rc_context(STYLE):
        concept()


if __name__ == "__main__":
    main()
