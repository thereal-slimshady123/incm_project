"""
Print-ready figures for the IEEE report (report/figs/*.pdf), redrawn from the saved result tables.

The analysis figures in results/figures/ are drawn large and in a sans-serif font for screens; scaled into a 3.5 in
IEEE column their text ends up around 4 pt. This script draws each report figure at its final printed size (column
width 3.5 in, text width 7.16 in) in Times at 8 pt, as vector PDFs, so LaTeX includes them without rescaling.
Nothing is refitted or re-simulated except the small illustrative simulation of Fig. 1.

    python scripts/make_report_figures.py            # all figures
    python scripts/make_report_figures.py concept    # one figure: concept | cbf | behaviour | dbic | tail
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = os.path.join(ROOT, "report", "figs")
C1 = os.path.join(ROOT, "results", "c1_5p0")
C2 = os.path.join(ROOT, "results", "c2")

COL_W, TEXT_W = 3.5, 7.16          # IEEEtran conference column / text width, inches
MODELS = ("M1", "M2", "M3")
COLORS = {"M1": "#1F77B4", "M2": "#2CA02C", "M3": "#D62728"}
NAMES = {"M1": "M1 start point", "M2": "M2 drift bias", "M3": "M3 growing bias"}
EMP = "#111111"
RIGHT, LEFT = "#2b83ba", "#d7191c"

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "axes.labelpad": 2, "axes.titlepad": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,           # embed TrueType fonts
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
}


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path)                               # no bbox_inches: keep the exact printed size
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))


def _mean_sem(df, x, y):
    g = df.groupby(x)[y]
    return pd.DataFrame({"mean": g.mean(), "sem": g.std(ddof=1) / np.sqrt(g.count())}).reset_index()


# ---------------------------------------------------------------- Fig. 1: concept
def concept():
    from make_concept_figure import A, prior_terms, simulate_cbf
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL_W, 1.75))
    t = np.linspace(0, 2.0, 400)
    for m in MODELS:
        x0, drift = prior_terms(m, t)
        path = x0 + np.concatenate([[0], np.cumsum(drift[1:] * np.diff(t))])
        ax1.plot(t, np.minimum(path, A), color=COLORS[m], lw=1.5, label=m)
    for y in (A, -A):
        ax1.axhline(y, color="k", lw=0.8)
    ax1.axhline(0, color="0.6", lw=0.6, ls=":")
    ax1.text(0.04, A - 0.05, '"right" bound', ha="left", va="top")
    ax1.text(0.04, -A + 0.05, '"left" bound', ha="left", va="bottom")
    ax1.set(xlabel="time since stimulus (s)", ylabel="decision variable", ylim=(-1.1, 1.1), xlim=(0, 2),
            title="mean path, right expected")
    ax1.set_yticks([-1, 0, 1])
    ax1.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), handlelength=1.2)
    for m in MODELS:
        c, b = simulate_cbf(m)
        ax2.plot(c, b, "o-", color=COLORS[m], lw=1.5, label=m)
    ax2.set(xlabel="RT (s), quintile medians", ylabel="prior effect on choice", title="predicted CBF")
    ax2.set_ylim(0, None)
    _save(fig, "concept_models.pdf")


# ---------------------------------------------------------------- CBF helpers
def _cbf_panel(ax, emp, pred, models, per_mouse=False, legend=False):
    e = _mean_sem(emp, "bin", "cbf")
    for m in models:
        p = pred[pred["model"] == m]
        if per_mouse:
            for _, g in p.groupby("subject_id"):
                ax.plot(g["bin"] + 1, g["cbf"], color=COLORS[m], alpha=0.3, lw=0.6)
        pm = _mean_sem(p, "bin", "cbf")
        ax.plot(pm["bin"] + 1, pm["mean"], "o-" if per_mouse else "o--", color=COLORS[m], lw=1.3, ms=3, label=m)
    ax.errorbar(e["bin"] + 1, e["mean"], yerr=e["sem"], color=EMP, marker="D", ms=3, lw=1.4, capsize=1.5,
                label="mice", zorder=5)
    ax.axhline(0, color="0.6", ls=":", lw=0.6)
    ax.set_xticks(range(1, int(emp["bin"].max()) + 2))
    if legend:
        ax.legend(loc="upper right", ncol=2, columnspacing=0.8)


# ---------------------------------------------------------------- Fig. 2: CBF overlay (robust, 5.0 s) + fast guesses
def cbf():
    emp = pd.read_csv(os.path.join(C1, "c1_cbf_empirical.csv"))
    pred = pd.read_csv(os.path.join(C1, "c1_robust_cbf_predicted.csv"))
    pred_fg = pd.read_csv(os.path.join(C1, "c1_fastguess_cbf_predicted.csv"))
    fig, axes = plt.subplots(1, 5, figsize=(TEXT_W, 1.9), sharey=True)
    _cbf_panel(axes[0], emp, pred, MODELS, legend=True)
    axes[0].set_title("all models (mean ± SEM)")
    for ax, m in zip(axes[1:4], MODELS):
        _cbf_panel(ax, emp, pred, (m,), per_mouse=True)
        ax.set_title(NAMES[m])
    _cbf_panel(axes[4], emp, pred_fg, MODELS)
    axes[4].set_title("with fast guesses")
    for ax in axes:
        ax.set_xlabel("RT quintile (1 = fastest)")
    axes[0].set_ylabel("prior effect, ΔP(right)")
    axes[0].set_ylim(-0.02, 0.62)
    _save(fig, "cbf_overlay_robust_5p0.pdf")


# ---------------------------------------------------------------- Fig. 3: psychometric / chronometric
def behaviour():
    from src.empirical.psychometrics import across_subject, chronometric_table, psychometric_table
    df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "cohort_rt2p5.parquet"))
    psy, chrono = psychometric_table(df), chronometric_table(df)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL_W, 1.6))
    for prior, color, label in ((1.0, RIGHT, "R block"), (-1.0, LEFT, "L block")):
        for tab, ax, col in ((psy, ax1, "p_right"), (chrono, ax2, "mean_rt")):
            t = tab[tab["prior"] == prior]
            for _, g in t.groupby("subject_id", observed=True):
                ax.plot(g["contrast"], g[col], color=color, alpha=0.2, lw=0.5)
            m = across_subject(t, col, ["contrast"])
            ax.errorbar(m["contrast"], m["mean"], yerr=m["sem"], color=color, marker="o", ms=2.5, lw=1.2,
                        capsize=1.5, label=label)
    ax1.axhline(0.5, color="0.6", ls=":", lw=0.6)
    ax1.axvline(0, color="0.6", ls=":", lw=0.6)
    ax1.set(xlabel="signed contrast", ylabel="P(choose right)", ylim=(0, 1))
    ax2.set(xlabel="signed contrast", ylabel="mean RT (s)")
    ax1.legend(loc="upper left", handlelength=0.9, handletextpad=0.3)
    for ax in (ax1, ax2):
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    _save(fig, "psychometric_chronometric.pdf")


# ---------------------------------------------------------------- Fig. 4: per-mouse delta BIC
def dbic():
    t = pd.read_csv(os.path.join(C1, "c1_robust_bic_table.csv")).sort_values("subject_id").reset_index(drop=True)
    thr = float(pd.read_csv(os.path.join(C1, "c1_robust_noise_floor.csv"))["decisive_threshold"].iloc[0])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(COL_W, 1.95), gridspec_kw={"width_ratios": [2.4, 1]})
    x = np.arange(len(t))
    ax.axhspan(-thr, thr, color="#dddddd", lw=0, label="within noise")
    ax.axhline(0, color="0.35", lw=0.6)
    for off, m in ((-0.15, "M1"), (0.15, "M3")):
        ax.scatter(x + off, t[f"dbic_{m}_vs_M2"], s=12, color=COLORS[m], zorder=3, label=f"{m} − M2")
    ax.set_xticks(x)
    ax.set_xticklabels(t["subject_id"].str.replace("ibl_witten_", "witten_"), rotation=90)
    ax.set_ylabel("ΔBIC vs M2")
    ax.legend(loc="upper left", ncol=2, handletextpad=0.3, columnspacing=0.8)
    ax.set_ylim(-700, 1650)
    n_best = [(t["winner"] == m).sum() for m in MODELS]
    n_dec = [(t["winner_decisive"] == m).sum() for m in MODELS]
    xs, w = np.arange(len(MODELS)), 0.38
    ax2.bar(xs - w / 2, n_best, w, color=[COLORS[m] for m in MODELS], alpha=0.4, label="best")
    ax2.bar(xs + w / 2, n_dec, w, color=[COLORS[m] for m in MODELS], label="decisive")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(MODELS)
    ax2.set(ylabel="mice", ylim=(0, len(t)))
    ax2.set_yticks([0, 5, 10])
    ax2.legend(loc="upper right", handlelength=1.0, handletextpad=0.3)
    _save(fig, "delta_bic_robust_5p0.pdf")


# ---------------------------------------------------------------- Fig. 6: RT tail (C2, 5.0 s)
def tail():
    tt = {k: pd.read_csv(os.path.join(C2, f"c2_trunc_5p0_tail_{k}.csv")) for k in ("survival", "hazard", "accuracy")}
    style = {"data": dict(color=EMP, label="mice", lw=1.3, marker="D", ms=2.5),
             "fixed": dict(color="#3b6ea5", label="fixed bound", lw=3.0, alpha=0.45),
             "weibull": dict(color="#e17c05", label="collapsing bound", lw=1.1, ls="--")}
    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 1.6))
    for src, kw in style.items():
        s = _mean_sem(tt["survival"][tt["survival"]["source"] == src], "t", "survival")
        h = tt["hazard"][tt["hazard"]["source"] == src].assign(t_mid=lambda d: (d["t_lo"] + d["t_hi"]) / 2)
        a = tt["accuracy"][tt["accuracy"]["source"] == src].assign(t_mid=lambda d: (d["t_lo"] + d["t_hi"]) / 2)
        for ax, (d, x, y) in zip(axes, ((s, "t", "mean"), (_mean_sem(h, "t_mid", "hazard"), "t_mid", "mean"),
                                         (_mean_sem(a, "t_mid", "accuracy"), "t_mid", "mean"))):
            ax.errorbar(d[x], d[y], yerr=d["sem"] if src == "data" else None, capsize=1.5, **kw)
    axes[0].set(yscale="log", xlabel="RT t (s)", ylabel="P(RT > t)")
    axes[1].set(xlabel="RT (s)", ylabel="hazard (1/s)")
    axes[2].set(xlabel="RT (s)", ylabel="accuracy, |c| ≥ 25%", ylim=(0.4, 1.0))
    axes[2].axhline(0.5, color="0.6", ls=":", lw=0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    _save(fig, "tail_diagnostics_5p0.pdf")


FIGURES = {"concept": concept, "cbf": cbf, "behaviour": behaviour, "dbic": dbic, "tail": tail}

if __name__ == "__main__":
    with plt.rc_context(STYLE):
        for name in (sys.argv[1:] or FIGURES):
            FIGURES[name]()
