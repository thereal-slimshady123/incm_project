"""
Interactive demo of the INCM project (run with:  streamlit run app.py).

Tabs:
  1. Simulator   - live DDM simulation of M1 / M2 / M3; shows why the CBF shape separates them.
  2. C1 results  - the final fits (RTs up to 5.0 s), main and replication cohorts, read from results/.
  3. C2 results  - fixed vs Weibull-collapsing bounds and the RT tail, read from results/c2/.
  4. Validation  - parameter and model recovery, read from results/recovery/.

Nothing is fitted live: tabs 2-4 only read the saved result tables.
"""

import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.models.simulator import simulate_ddm
from src.visualization.plots_recovery import compute_cbf_curve

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
COLORS = {"M1": "#d7191c", "M2": "#2b83ba", "M3": "#1a9641", "data": "black",
          "fixed": "#2b83ba", "weibull": "#fdae61"}
MODEL_NAMES = {"M1": "M1 start point", "M2": "M2 drift bias", "M3": "M3 dynamic bias"}

SIM_DEFAULTS = {
    "sim_a": 1.1,
    "sim_k": 2.6,
    "sim_t0": 0.2,
    "sim_vh": 0.0,
    "sim_bound": "fixed",
    "sim_lam": 1.5,
    "sim_gamma": 2.0,
    "sim_z": 0.4,
    "sim_vb": 0.55,
    "sim_bmax": 1.2,
    "sim_taub": 0.5,
    "sim_ntrials": 5000,
    "sim_seed": 101,
    "sim_focus": "M2",
}

st.set_page_config(page_title="INCM: how does the prior enter the decision?", layout="wide")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def path(*parts):
    return os.path.join(RES, *parts)


@st.cache_data(show_spinner=False)
def load(rel):
    p = path(rel)
    return pd.read_csv(p) if os.path.exists(p) else None


def fig_to_png(fig, dpi=130):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def show(fig):
    st.image(fig_to_png(fig), use_container_width=True)


def reset_sim_defaults():
    for k, v in SIM_DEFAULTS.items():
        st.session_state[k] = v


# ----------------------------------------------------------------------------------------------------------------
# Sidebar: How to use this demo
# ----------------------------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("How to use this demo")
    st.markdown(
        "This app demonstrates the full INCM project. **Tab 1** runs a live Drift Diffusion Model (DDM) "
        "simulator; **Tabs 2–4** display pre-computed fits and validation checks from `results/` "
        "(nothing is fitted live)."
    )
    st.markdown(
        "**1. Simulator**\n"
        "- Adjust **Shared parameters** (`a`, `k`, `t0`, `v_h`, bound type) and each model's **prior strength**.\n"
        "- Watch the **CBF** (top plot): **M1** falls with RT, **M2** stays flat, **M3** rises.\n"
        "- Use **Psychometric / chronometric for** to inspect one model's choice and RT curves.\n"
        "- Try lowering M3's `τ_b` toward `0.05 s` to see M3 converge to M2."
    )
    st.markdown(
        "**2. C1 results**\n"
        "- Switch between **Main cohort** (10 mice) and **Replication cohort** (10 held-out mice), "
        "and compare model variants.\n"
        "- Pick **Cohort average** or an individual mouse to compare empirical vs. predicted CBFs.\n"
        "- Expand **Fitted parameters** at the bottom to inspect per-mouse parameter values."
    )
    st.markdown(
        "**3. C2 results**\n"
        "- Inspect whether mice use collapsing bounds (urgency): check the fitted Weibull curves, "
        "per-mouse ΔBIC, and slow-tail survival & accuracy."
    )
    st.markdown(
        "**4. Validation**\n"
        "- Check **Model recovery** (confusion matrix) and **Parameter recovery** (`r` across dataset sizes `N`)."
    )
    with st.expander("Key terms"):
        st.markdown(
            "- **CBF (Conditional Bias Function):** prior effect on hard trials (`|contrast| ≤ 0.125`) across RT quintiles.\n"
            "- **ΔBIC:** Bayesian Information Criterion difference. Positive values mean the baseline (**M2** in Tab 2, **fixed bound** in Tab 3) fits better.\n"
            "- **τ_b:** M3's time to half-maximum dynamic bias."
        )


# ----------------------------------------------------------------------------------------------------------------
st.title("How does the block prior enter the mouse's decision?")
st.caption("Drift diffusion models of IBL mice. Parth Dhodapkar & Joshua Koilpillai, INCM (Evidence Accumulation, Q27). "
           "Full write-up: report/report.pdf · See the **sidebar** for a step-by-step guide.")

tab_sim, tab_c1, tab_c2, tab_val = st.tabs(["1. Simulator", "2. C1 results", "3. C2 results", "4. Validation"])


# ================================================================================================================
# 1. SIMULATOR
# ================================================================================================================
@st.cache_data(show_spinner=False)
def simulate_model_summary(model_type, a, k, t0, v_h, bound_type, lam, gamma, specific_items, n_trials, seed):
    """Simulate a single model and return only the lightweight arrays/metrics needed for plotting."""
    params = {"a": a, "k": k, "t0": t0, "v_h": v_h, "lam": lam, "gamma": gamma, **dict(specific_items)}
    df = simulate_ddm(params, model_type=model_type, n_trials=n_trials, bound_type=bound_type,
                      seed=int(seed), t_max=5.0)
    cbf_x, cbf_y = compute_cbf_curve(df, n_bins=5)
    slope = float(np.polyfit(np.arange(len(cbf_y)), cbf_y, 1)[0]) if len(cbf_y) > 1 else float("nan")

    curves = {}
    for pv in (1.0, -1.0):
        sub = df[df["prior"] == pv]
        g = sub.groupby("contrast")
        p_right = g["choice"].apply(lambda c: (c == 1).mean())
        mean_rt = g["rt"].mean()
        curves[pv] = {
            "contrast": p_right.index.to_numpy(),
            "p_right": p_right.to_numpy(),
            "mean_rt": mean_rt.to_numpy(),
        }

    nonzero = df["contrast"] != 0
    acc = float((np.sign(df["contrast"]) == df["choice"])[nonzero].mean())
    med_rt = float(df["rt"].median())
    frac_slow = float((df["rt"] > 2.5).mean())
    return {
        "cbf_x": cbf_x,
        "cbf_y": cbf_y,
        "slope": slope,
        "curves": curves,
        "acc": acc,
        "med_rt": med_rt,
        "frac_slow": frac_slow,
    }


@st.fragment
def render_tab_sim():
    st.markdown(
        "Three ways the prior (which block the mouse is in) could enter the accumulation. "
        "Each predicts a different **conditional bias function (CBF)**: how strongly choices follow the prior, "
        "as a function of response time, on hard trials (|contrast| ≤ 0.125).\n"
        "- **M1, start point:** the accumulator starts closer to the expected side → the bias is largest on fast "
        "responses and fades (**falling** CBF).\n"
        "- **M2, drift bias:** the prior adds a constant push to the drift → similar bias at every RT (**flat** CBF).\n"
        "- **M3, dynamic bias:** the push grows during the decision, b_max·t/(t+τ_b) → bias grows with RT "
        "(**rising** CBF)."
    )

    for k, v in SIM_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v

    c_ctrl, c_plot = st.columns([1, 2.4])
    with c_ctrl:
        h_col, b_col = st.columns([1.6, 1])
        h_col.subheader("Shared parameters")
        b_col.button("Reset defaults", on_click=reset_sim_defaults, use_container_width=True)
        a = st.slider("Bound height a", 0.6, 2.0, step=0.05, key="sim_a")
        k = st.slider("Drift per unit contrast k", 0.5, 6.0, step=0.1, key="sim_k")
        t0 = st.slider("Non-decision time t0 (s)", 0.05, 0.4, step=0.01, key="sim_t0")
        v_h = st.slider("Previous-choice drift v_h", 0.0, 0.5, step=0.05, key="sim_vh")
        bound = st.radio("Bound", ["fixed", "weibull (collapsing)"], horizontal=True, key="sim_bound")
        is_weibull = bound.startswith("weibull")
        lam, gamma = 1.5, 2.0
        if is_weibull:
            lam = st.slider("Collapse time scale λ (s)", 0.3, 5.0, step=0.1, key="sim_lam")
            gamma = st.slider("Collapse shape γ", 0.5, 5.0, step=0.1, key="sim_gamma")

        st.subheader("Strength of the prior")
        z = st.slider("M1: start-point shift z (fraction of a)", 0.0, 0.8, step=0.05, key="sim_z")
        v_b = st.slider("M2: drift bias v_b", 0.0, 1.5, step=0.05, key="sim_vb")
        b_max = st.slider("M3: maximum dynamic bias b_max", 0.0, 3.0, step=0.1, key="sim_bmax")
        tau_b = st.slider("M3: time to half-maximum τ_b (s)", 0.05, 2.0, step=0.05, key="sim_taub")
        n_trials = st.select_slider("Trials per model", [2000, 5000, 10000, 20000], key="sim_ntrials")
        seed = st.number_input("Random seed", 0, 10_000, key="sim_seed")
        focus = st.radio("Psychometric / chronometric for", ["M1", "M2", "M3"], horizontal=True, key="sim_focus")

    bound_type = "weibull" if is_weibull else "fixed"
    eff_lam = lam if is_weibull else 0.0
    eff_gamma = gamma if is_weibull else 0.0

    specific = {
        "M1": (("z", z),),
        "M2": (("v_b", v_b),),
        "M3": (("b_max", b_max), ("tau_b", tau_b)),
    }
    sims = {
        m: simulate_model_summary(m, a, k, t0, v_h, bound_type, eff_lam, eff_gamma, spec, n_trials, seed)
        for m, spec in specific.items()
    }

    with c_plot:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for m, res in sims.items():
            ax.plot(res["cbf_x"], res["cbf_y"], "o-", color=COLORS[m], lw=2,
                    label=f"{MODEL_NAMES[m]} (slope {res['slope']:+.3f}/bin)")
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_xlabel("Response time (s), median of each RT quintile")
        ax.set_ylabel("Prior effect: ΔP(choice toward\nexpected side), hard trials")
        ax.set_title("Conditional bias function: the shape is the fingerprint of the mechanism")
        ax.legend(frameon=False)
        show(fig)

        res_f = sims[focus]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 2.9))
        for pv, col, lbl in [(1.0, "#2b83ba", "right block (80/20)"), (-1.0, "#d7191c", "left block (20/80)")]:
            c = res_f["curves"][pv]
            ax1.plot(c["contrast"], c["p_right"], "o-", color=col, label=lbl)
            ax2.plot(c["contrast"], c["mean_rt"], "o-", color=col)
        ax1.set_xlabel("Signed contrast"); ax1.set_ylabel("P(Right)"); ax1.legend(frameon=False, fontsize=7)
        ax2.set_xlabel("Signed contrast"); ax2.set_ylabel("Mean RT (s)")
        fig.suptitle(f"{MODEL_NAMES[focus]}: psychometric and chronometric curves", fontsize=9)
        fig.tight_layout()
        show(fig)

        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy (non-zero contrast)", f"{res_f['acc']:.1%}")
        m2.metric("Median RT", f"{res_f['med_rt']:.2f} s")
        m3.metric("RTs > 2.5 s", f"{res_f['frac_slow']:.1%}")

    st.info("Try it: set M3's τ_b very small and M3 starts to look like M2 (the bias is at full strength almost "
            "at once). That is exactly what happened in the real fits: M3's τ_b went to its smallest grid value "
            "in 7/10 mice.")


# ================================================================================================================
# 2. C1 RESULTS
# ================================================================================================================
@st.cache_data(show_spinner=False)
def plot_c1_bic(folder, variant):
    bic = load(f"{folder}/c1_{variant}_bic_table.csv")
    floor = load(f"{folder}/c1_{variant}_noise_floor.csv")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(bic))
    ax.bar(x - 0.2, bic["dbic_M1_vs_M2"], 0.4, color=COLORS["M1"], label="M1 − M2")
    ax.bar(x + 0.2, bic["dbic_M3_vs_M2"], 0.4, color=COLORS["M3"], label="M3 − M2")
    if floor is not None:
        thr = float(floor["decisive_threshold"].iloc[0])
        for s in (1, -1):
            ax.axhline(s * thr, color="grey", ls="--", lw=0.8)
        ax.text(len(bic) - 0.5, thr, f" decisive (±{thr:.0f})", va="bottom", ha="right", fontsize=7, color="grey")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x, bic["subject_id"], rotation=35, ha="right")
    ax.set_ylabel("ΔBIC vs M2 (positive = M2 better)")
    ax.legend(frameon=False)
    ax.set_title("Per-mouse model comparison")
    fig.tight_layout()
    return fig_to_png(fig)


@st.cache_data(show_spinner=False)
def plot_c1_cbf(folder, variant, who):
    emp = load(f"{folder}/c1_cbf_empirical.csv")
    pred = load(f"{folder}/c1_{variant}_cbf_predicted.csv")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    if who == "Cohort average":
        e = emp.groupby("bin")[["rt_median", "cbf"]].mean()
        ax.plot(e["rt_median"], e["cbf"], "o-", color="black", lw=2.5, label="mice (data)")
        for m in ["M1", "M2", "M3"]:
            p = pred[pred["model"] == m].groupby("bin")[["rt_median", "cbf"]].mean()
            ax.plot(p["rt_median"], p["cbf"], "s--", color=COLORS[m], label=MODEL_NAMES[m])
    else:
        e = emp[emp["subject_id"] == who]
        ax.errorbar(e["rt_median"], e["cbf"], yerr=[e["cbf"] - e["ci_lo"], e["ci_hi"] - e["cbf"]],
                    fmt="o-", color="black", lw=2.5, capsize=3, label=f"{who} (data, 95% CI)")
        for m in ["M1", "M2", "M3"]:
            p = pred[(pred["subject_id"] == who) & (pred["model"] == m)]
            ax.plot(p["rt_median"], p["cbf"], "s--", color=COLORS[m], label=MODEL_NAMES[m])
    ax.set_xlabel("Response time (s)")
    ax.set_ylabel("Prior effect on hard trials")
    ax.set_title("Conditional bias function: mice vs fitted models")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig_to_png(fig)


@st.fragment
def render_tab_c1():
    st.markdown("**Final analysis:** RTs up to 5.0 s, ideal-observer (inferred) prior, lapses, common-seed "
                "re-scoring. ΔBIC is relative to M2, so **positive means M2 fits better**. "
                "*(Tip: switch cohorts, variants, or mice below — plots update from saved results.)*")
    cohort = st.radio("Cohort", ["Main cohort (10 mice)", "Replication cohort (10 held-out mice)"], horizontal=True)
    folder = "c1_5p0" if cohort.startswith("Main") else "c1_replication_5p0"
    variants = ["robust"] + (["fastguess"] if folder == "c1_5p0" else [])
    variant = st.radio("Model variant", variants, horizontal=True,
                       format_func=lambda v: {"robust": "inferred prior + lapses",
                                              "fastguess": "+ fast guesses that follow the block"}[v])

    bic = load(f"{folder}/c1_{variant}_bic_table.csv")
    tests = load(f"{folder}/c1_{variant}_pairwise_tests.csv")
    lr = load(f"{folder}/c1_{variant}_cbf_slope_lr.csv")
    if bic is None:
        st.error(f"Missing results/{folder}/c1_{variant}_bic_table.csv")
    else:
        cols = st.columns(3)
        for col, pair in zip(cols[:2], ["M1 vs M2", "M3 vs M2"]):
            r = tests[tests["pair"] == pair].iloc[0]
            col.metric(f"Mean ΔBIC {pair.replace(' vs ', ' − ')}", f"{r['mean_delta']:+.0f}",
                       f"M2 better in {int(r['n_second_better'])}/{int(r['n_mice'])} mice, "
                       f"Holm p = {r['wilcoxon_p_holm']:.3f}", delta_color="off")
        if lr is not None:
            per = lr.dropna(subset=["loglr"]) if "loglr" in lr else lr
            n_m2 = int((per["loglr"] > 0).sum())
            cols[2].metric("CBF-slope test, M2 over M3", f"{n_m2}/{len(per)} mice",
                           f"summed log-LR {per['loglr'].sum():.0f}", delta_color="off")

        st.image(plot_c1_bic(folder, variant), use_container_width=True)

        emp = load(f"{folder}/c1_cbf_empirical.csv")
        mice = ["Cohort average"] + sorted(emp["subject_id"].unique())
        who = st.selectbox("CBF: data vs model predictions for", mice)
        st.image(plot_c1_cbf(folder, variant, who), use_container_width=True)

        cov = load(f"{folder}/c1_prior_covariate_comparison.csv")
        if cov is not None:
            n_better = int((cov["dloglik_prior_inferred_vs_prior"] > 0).sum())
            st.markdown(f"**Mice follow an inferred prior:** an ideal observer's belief about the block predicts "
                        f"choices better than the true block label in **{n_better}/{len(cov)}** mice "
                        f"(log-likelihood gain {cov['dloglik_prior_inferred_vs_prior'].min():.0f} to "
                        f"{cov['dloglik_prior_inferred_vs_prior'].max():.0f}).")

        with st.expander("Fitted parameters (the final 'weights')"):
            params = load(f"{folder}/c1_{variant}_parameters.csv")
            pcols = ["subject_id", "model", "n_trials", "bic"] + [c for c in params.columns if c.startswith("p_")]
            st.dataframe(params[pcols].dropna(axis=1, how="all"), use_container_width=True, hide_index=True)
            st.caption(f"results/{folder}/c1_{variant}_parameters.csv")

    st.success("**Verdict:** M1 (start point) is rejected in every version. M2 (drift bias) is preferred over M3: "
               "BIC ties in the main cohort, but the CBF shape favours M2 and the replication cohort favours it on BIC too.")


# ================================================================================================================
# 3. C2 RESULTS
# ================================================================================================================
@st.cache_data(show_spinner=False)
def plot_c2_panels():
    bt = load("c2/c2_trunc_5p0_bound_table_M2.csv")
    curves = load("c2/c2_trunc_5p0_boundary_curves.csv")
    surv = load("c2/c2_trunc_5p0_tail_survival.csv")
    acc = load("c2/c2_trunc_5p0_tail_accuracy.csv")

    fig1, ax = plt.subplots(figsize=(5, 3.2))
    for _, g in curves.groupby("subject_id"):
        ax.plot(g["t"], g["fraction"], color=COLORS["weibull"], alpha=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Time in the decision (s)")
    ax.set_ylabel("Bound height (fraction of a)")
    ax.set_title("Fitted Weibull bounds, one line per mouse: they do not collapse")
    fig1.tight_layout()

    fig2, ax = plt.subplots(figsize=(5, 3.2))
    x = np.arange(len(bt))
    ax.bar(x, bt["dbic_weibull_vs_fixed"], color=np.where(bt["dbic_weibull_vs_fixed"] > 0,
                                                          COLORS["fixed"], COLORS["weibull"]))
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x, bt["subject_id"], rotation=35, ha="right")
    ax.set_ylabel("ΔBIC (positive = fixed better)")
    ax.set_title("Per-mouse comparison")
    fig2.tight_layout()

    fig3, ax = plt.subplots(figsize=(5, 3.2))
    for src, sty in [("data", "o-"), ("fixed", "s--"), ("weibull", "^:")]:
        g = surv[surv["source"] == src].groupby("t")["survival"].mean()
        ax.plot(g.index, g.values, sty, color=COLORS[src], label=src if src != "data" else "mice")
    ax.set_yscale("log")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("P(RT > t), cohort mean")
    ax.legend(frameon=False)
    ax.set_title("Mice make more slow responses than the model")
    fig3.tight_layout()

    fig4, ax = plt.subplots(figsize=(5, 3.2))
    for src, sty in [("data", "o-"), ("fixed", "s--"), ("weibull", "^:")]:
        g = acc[acc["source"] == src].groupby("window")[["t_lo", "t_hi", "accuracy"]].mean()
        ax.plot((g["t_lo"] + g["t_hi"]) / 2, g["accuracy"], sty, color=COLORS[src],
                label=src if src != "data" else "mice")
    ax.set_xlabel("RT window centre (s)")
    ax.set_ylabel("Accuracy, cohort mean")
    ax.legend(frameon=False)
    ax.set_title("...and those slow responses are more accurate")
    fig4.tight_layout()

    return fig_to_png(fig1), fig_to_png(fig2), fig_to_png(fig3), fig_to_png(fig4)


@st.fragment
def render_tab_c2():
    st.markdown("**Is there urgency?** M2 refitted with a fixed bound and with a Weibull-collapsing bound "
                "a(t) = a·exp[−(t/λ)^γ], RTs up to 5.0 s. ΔBIC = Weibull − fixed, so **positive means fixed is better**.")
    bt = load("c2/c2_trunc_5p0_bound_table_M2.csv")
    btest = load("c2/c2_trunc_5p0_bound_tests.csv")
    if bt is None:
        st.error("Missing results/c2/c2_trunc_5p0_bound_table_M2.csv")
    else:
        r = btest.iloc[0]
        c1_, c2_, c3_ = st.columns(3)
        c1_.metric("Mean ΔBIC (Weibull − fixed)", f"{r['mean_delta']:+.1f}",
                   f"95% CI [{r['ci_lo']:.1f}, {r['ci_hi']:.1f}]", delta_color="off")
        c2_.metric("Fixed bound better in", f"{int(r['n_second_better'])}/{int(r['n_mice'])} mice",
                   f"Wilcoxon p = {r['wilcoxon_p']:.3f}", delta_color="off")
        c3_.metric("Smallest bound height at 2.5 s", f"{bt['frac_t2.5'].min():.1%}",
                   f"of the starting height; λ at its ceiling in {int(bt['lam_at_ceiling'].sum())}/{len(bt)} mice",
                   delta_color="off")

        p1, p2, p3, p4 = plot_c2_panels()
        left, right = st.columns(2)
        left.image(p1, use_container_width=True)
        right.image(p2, use_container_width=True)

        st.subheader("The slow tail argues against urgency")
        left, right = st.columns(2)
        left.image(p3, use_container_width=True)
        right.image(p4, use_container_width=True)

        st.success("**Verdict:** no sign of urgency. Every collapsing-bound fit sits at the no-collapse limit, the fixed "
                   "bound wins in 9/10 mice, and the slow responses are more frequent and more accurate than the model "
                   "predicts, the opposite of what urgency would do. The C1 answer is the same under both bounds.")


# ================================================================================================================
# 4. VALIDATION
# ================================================================================================================
@st.cache_data(show_spinner=False)
def get_model_recovery_summary():
    rec = load("recovery/robust_5p0_model_recovery.csv")
    if rec is None:
        return None, None
    key = ["subject_id", "true_model", "gen_seed"]
    best = rec.loc[rec.groupby(key)["bic"].idxmin()]
    conf = pd.crosstab(best["true_model"], best["fit_model"]).reindex(
        index=["M1", "M2", "M3"], columns=["M1", "M2", "M3"], fill_value=0)
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.imshow(conf.values, cmap="Blues", vmin=0)
    for i in range(3):
        for j in range(3):
            v = conf.values[i, j]
            ax.text(j, i, v, ha="center", va="center", color="white" if v > conf.values.max() / 2 else "black")
    ax.set_xticks(range(3), conf.columns); ax.set_yticks(range(3), conf.index)
    ax.set_xlabel("Model with lowest BIC"); ax.set_ylabel("Model that generated the data")
    fig.tight_layout()
    return conf, fig_to_png(fig)


@st.cache_data(show_spinner=False)
def load_image_bytes(img_path):
    with open(img_path, "rb") as f:
        return f.read()


@st.fragment
def render_tab_val():
    st.markdown("Before fitting real mice we checked, on simulated data, that the fitting code recovers known "
                "parameters and picks the model that generated the data (Wilson & Collins, 2019).")
    conf, conf_png = get_model_recovery_summary()
    if conf is not None:
        st.subheader("Model recovery with the final pipeline (each mouse's own trials and fitted parameters)")
        left, right = st.columns([1, 1.3])
        left.image(conf_png, use_container_width=True)
        with right:
            for m in ["M1", "M2", "M3"]:
                row = conf.loc[m]
                st.metric(f"{m} recovered", f"{row[m] / row.sum():.0%}", f"{row[m]}/{row.sum()} datasets",
                          delta_color="off")

    st.subheader("Parameter recovery (100 random parameter sets per model)")
    model = st.radio("Model", ["M1", "M2", "M3", "JOINT"], horizontal=True, key="prmodel")
    summ = load(f"recovery/param_recovery_{model}_summary.csv")
    if summ is not None:
        tbl = summ.pivot(index="param", columns="n_trials", values="r").round(2)
        tbl.columns = [f"r at N = {c}" for c in tbl.columns]
        st.dataframe(tbl, use_container_width=True)
        st.caption("Correlation between true and recovered values. The target is r > 0.8; M3's τ_b is not "
                   "recoverable, which is why M3 profiles τ_b over a grid.")
    n = st.select_slider("Trials per dataset", [200, 500, 1000, 2000], 1000)
    img = path("recovery", f"param_recovery_{model}_N{n}.png")
    if os.path.exists(img):
        st.image(load_image_bytes(img), caption=f"True vs recovered parameters, {model}, N = {n}",
                 use_container_width=True)


# ----------------------------------------------------------------------------------------------------------------
with tab_sim:
    render_tab_sim()

with tab_c1:
    render_tab_c1()

with tab_c2:
    render_tab_c2()

with tab_val:
    render_tab_val()
