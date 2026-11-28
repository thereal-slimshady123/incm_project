# INCM Project: Drift Diffusion Modeling of Mouse Perceptual Choice

**Course:** Introduction to Neural and Cognitive Modeling (INCM)  
**Authors:** Parth Dhodapkar (2024111009) & Joshua Koilpillai (2024101128)  
**Topic:** Evidence Accumulation (Question 27)  

**Final deliverables:** report [`report/report.pdf`](report/report.pdf) (IEEE conference format, source in `report/report.tex`) ·
slides [`presentation/INCM_Final_Presentation.pptx`](presentation/INCM_Final_Presentation.pptx)

---

## Start here

### Main results (details in the report)
- **The prior does not enter as a start-point shift (M1).** M1 is worse than drift bias (M2) in 9-10/10 mice in every analysis variant (mean ΔBIC +222 to +435) and again in 10 held-out mice.
- **Drift bias (M2) is preferred over dynamic bias (M3)**, but not proven: BIC ties in the main cohort, the calibrated CBF-slope test favours M2 in 10/10 mice, and in the replication cohort M2 also wins on BIC (8/10 at 2.5 s, 9/10 at 5.0 s).
- **Keeping slow responses (RT cutoff 5.0 s, final refit) changes no verdict.** This was the most direct test of M3, whose growing bias should show on slow trials: M1 − M2 = +346 (9/10, Holm p = 0.012), M3 − M2 = +75 (n.s.), CBF test 10/10 for M2, and M3's τ_b goes to its smallest grid value in 7/10 mice (M3 → M2 as τ_b → 0). In the raw data the prior effect is *smallest* on the slowest trials.
- **Mice follow an inferred prior:** an ideal observer's belief about the block explains choices better than the true block label in 20/20 mice.
- **No urgency (C2):** fixed bounds are preferred to Weibull-collapsing bounds, and the C1 result is the same under both.

### 1. Setup (Python 3.12 or 3.13)
```bash
git clone https://github.com/thereal-slimshady123/incm_project.git && cd incm_project
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # optional NVIDIA GPU backend: pip install -r requirements-gpu.txt
```

### 2. Live demo
**Interactive web app (recommended):** `streamlit run app.py` opens a page in the browser with four tabs: a live
simulator of M1/M2/M3 (sliders; shows the falling / flat / rising CBF), the final C1 results (main and replication
cohorts), the C2 results and the recovery checks. Tabs 2-4 read the saved results in `results/`; nothing is fitted live.

Terminal version:
```bash
python run_track_a.py --demo        # simulator demo: psychometric/chronometric curves and M1/M2/M3 CBF shapes -> results/figures/
python run_c1.py smoke              # end-to-end C1 pipeline (fit M1/M2/M3, tables, CBF overlay) on 3 mice: ~1 min
python run_c2.py smoke              # end-to-end C2 pipeline (fixed vs Weibull bounds) on a small subset: ~3 min
python -m pytest -q tests/          # full unit-test suite (146 tests): ~15 min on a laptop, run it before a demo
```
Smoke-test output goes to `results/*/_smoke/` (git-ignored), so the saved results are not touched.
Timings are from a 20-thread laptop; the first call in a fresh environment also spends time compiling the Numba kernel.

### 3. Reproduce the report's tables and figures from the saved fits (minutes)
All fits are stored in `results/`, so the analysis can be re-run without refitting:
```bash
python run_c1.py analyze            # C1 tables, statistics, CBF overlays -> results/c1/, results/figures/c1/
python run_c1.py analyze --rt-max 5.0 --out results/c1_5p0 --fig-dir results/figures/c1_5p0   # final 5.0 s refit
python run_c1.py analyze --rt-max 5.0 --cohort data/processed/replication/cohort_rt5p0.parquet \
    --extended data/processed/replication/cohort_extended.parquet \
    --out results/c1_replication_5p0 --fig-dir results/figures/c1_replication_5p0
python run_c2.py analyze            # C2 tables, tail analysis, invariance -> results/c2/, results/figures/c2/
python scripts/summarize_recovery.py   # recovery report -> results/recovery/recovery_report.md
python run_track_b.py --empirical   # behavioural baseline notebook -> results/empirical/, results/figures/empirical/
```

### 4. Reproduce everything from raw data (hours; a cluster is recommended)
```bash
python run_track_b.py --all                  # download IBL trials (~40 min) and build data/processed/
python run_track_b.py --replication          # build the 10-mouse replication cohort
bash scripts/local_recovery.sh 13            # parameter and model recovery (~80 CPU-hours)
python run_c1.py fit                         # first C1 fits; variants: --variant no_history | wide_bounds | joint
python run_c2.py fit                         # C2 fits (or: bash scripts/run_c2_all.sh 12)
sbatch scripts/ada_c1_robust.sbatch          # robust C1 variants on a SLURM cluster (see the Ada section below)
sbatch scripts/ada_round3.sbatch             # fast guesses, fine tau_b grid, replication, robust recovery (GPU)
sbatch --export=ALL,PART=all scripts/ada_round4.sbatch   # final refit at the 5.0 s RT cutoff (see the Ada section below)
```

### Fitted models ("model weights")
The models are drift diffusion models, not neural networks, so the trained "weights" are the fitted DDM parameters
for each mouse and model. They are stored as CSV files (one row per mouse x model, columns `p_<parameter>`, plus NLL and BIC):

| Analysis | Fitted parameters | All replicate fits |
|---|---|---|
| C1, first fits | `results/c1/c1_parameters.csv` | `results/c1/c1_fits.csv` |
| C1, robust (inferred prior + lapses) | `results/c1/c1_robust_parameters.csv` | `results/c1/c1_fits_robust_rescored.csv` |
| C1, robust + fine tau_b grid | `results/c1/c1_robust_finetau_parameters.csv` | `results/c1/c1_fits_robust_tau_rescored.csv` |
| C1, fast guesses | `results/c1/c1_fastguess_parameters.csv` | `results/c1/c1_fits_fastguess_rescored.csv` |
| C1, other variants | `results/c1/c1_{lapse,joint,no_history,wide_bounds}_parameters.csv` | `results/c1/c1_fits_*.csv` |
| C1, replication cohort | `results/c1_replication/c1_robust_parameters.csv` | `results/c1_replication/c1_fits_robust_rescored.csv` |
| C1, 5.0 s refit (robust, fast guesses) (This is the final version) | `results/c1_5p0/c1_{robust,fastguess}_parameters.csv` | `results/c1_5p0/c1_fits_{robust,fastguess}_rescored.csv` |
| C1, 5.0 s refit, replication (This is the final version) | `results/c1_replication_5p0/c1_robust_parameters.csv` | `results/c1_replication_5p0/c1_fits_robust_rescored.csv` |
| C2, fixed vs Weibull (This is the final version: variant `trunc_5p0`) | `results/c2/c2_<variant>_parameters.csv` | `results/c2/c2_fits_<variant>.csv` |

The two C1 finals are different mice: `c1_5p0` is the main 10-mouse cohort (the headline result) and `c1_replication_5p0` is 10 held-out mice fitted with the same settings to check that the result holds.

`src/optimization/empirical.py` (`fitted_params`, `simulate_from_fit`) loads a row back into the simulator.

### Data
- `data/processed/` holds the cleaned 10-mouse cohort (`cohort_rt2p5`, `cohort_rt5p0`, `cohort_extended`, one file per mouse) and the selection/QC tables, so the analyses run without downloading anything.
- Raw IBL trial tables are public and are re-downloaded by `run_track_b.py` into `data/raw/` (git-ignored, ~170 MB).

### Where each report figure comes from
The report figures are vector PDFs drawn at their printed size (Times, 8 pt) by `python scripts/make_report_figures.py`
from the saved result tables listed here (no refitting). The screen versions in `results/figures/` come from the
`analyze` commands.

| Report figure | File | Data it is drawn from |
|---|---|---|
| Fig. 1, how M1/M2/M3 work (explanatory) | `report/figs/concept_models.pdf` | small simulation in `scripts/make_concept_figure.py` |
| Fig. 2, CBF overlay (5.0 s), last panel with fast guesses | `report/figs/cbf_overlay_robust_5p0.pdf` | `results/c1_5p0/c1_cbf_empirical.csv`, `c1_robust_cbf_predicted.csv`, `c1_fastguess_cbf_predicted.csv` |
| Fig. 3, psychometric/chronometric | `report/figs/psychometric_chronometric.pdf` | `data/processed/cohort_rt2p5.parquet` |
| Fig. 4, per-mouse ΔBIC (5.0 s) | `report/figs/delta_bic_robust_5p0.pdf` | `results/c1_5p0/c1_robust_bic_table.csv`, `c1_robust_noise_floor.csv` |
| Fig. 5, RT tails | `report/figs/tail_diagnostics_5p0.pdf` | `results/c2/c2_trunc_5p0_tail_{survival,hazard,accuracy}.csv` |
| Table I | `results/c1/c1_report.md`, `results/c1_replication/c1_report.md`, `results/c1_5p0/c1_report.md`, `results/c1_replication_5p0/c1_report.md` | `run_c1.py analyze` |

The report is built with `cd report && pdflatex report.tex` (twice). The slides are built with
`node presentation/build_deck.js` (needs the `pptxgenjs` npm package).

For how the code works and how to change it, see [`docs/DEVELOPER_GUIDE.md`](docs/DEVELOPER_GUIDE.md).

---

## Overview

We ask how an uncued, inferred block prior enters the decision process of head-fixed mice in the International Brain
Laboratory (IBL) 2AFC visual task, comparing three routes within the drift diffusion model (DDM):
1. **M1 (start-point bias):** the prior shifts the starting point, $x(0) = a \cdot z \cdot \text{prior}$ (falling CBF).
2. **M2 (drift bias):** the prior adds to the drift, $v(t) = v_{\text{sensory}} + v_h \cdot y_{t-1} + v_b \cdot \text{prior}$ (flat CBF).
3. **M3 (dynamic bias):** a bias that grows during the decision, $v(t) = v_{\text{sensory}} + v_h \cdot y_{t-1} + \text{prior} \cdot b_{\max} \frac{t}{t + \tau_b}$ (rising CBF; Hanks et al., 2011).

**C2** compares fixed with Weibull-collapsing bounds to test for urgency, and checks that the C1 answer does not depend on the bound.

---

## Project structure

```text
incm_project/
├── data/                    # processed IBL cohorts (raw downloads are git-ignored)
├── results/                 # all fits, tables and figures (c1/, c1_5p0/, c1_replication*/, c2/, recovery/, figures/)
├── src/
│   ├── models/              # [Track A - Parth] simulator, fixed and Weibull bounds, CPU/GPU kernels
│   ├── optimization/        # [Track A - Parth] QMP loss, Nelder-Mead with common random numbers, C1/C2 analysis
│   ├── recovery/            # [Track A - Parth] Wilson & Collins (2019) parameter and model recovery
│   ├── data/                # [Track B - Joshua] IBL ONE API loader, trial parser, inferred prior
│   ├── empirical/           # [Track B - Joshua] psychometrics, CBF, heterogeneity, RT tails, mock data
│   └── visualization/       # plotting (recovery, behaviour, C1, C2)
├── notebooks/               # 02_track_b_empirical_baseline.ipynb
├── scripts/                 # cluster jobs (Ada sbatch), checks, figure builders, recovery drivers
├── tests/                   # unit tests (data contract, simulator, IBL pipeline, empirical, C1, C2, robust C1)
├── docs/                    # DEVELOPER_GUIDE.md (how the code works)
├── run_track_a.py           # Track A: simulator demo, parameter and model recovery
├── run_track_b.py           # Track B: data pipeline and empirical notebook
├── run_c1.py                # C1: fit M1/M2/M3, rescore, analyze
├── run_c2.py                # C2: fixed vs Weibull, invariance of C1, RT tails
├── app.py                   # interactive demo (streamlit run app.py)
├── report/                  # final report (report.tex, report.pdf, figs/)
└── presentation/            # final slides (INCM_Final_Presentation.pptx, build_deck.js)
```

---

## Data and conventions

`python run_track_b.py --all` downloads the trial tables of all standard `biasedChoiceWorld` training sessions from the
public IBL server (no registration) and builds `data/processed/`. `--process` rebuilds from the cached downloads only,
and `--replication` builds the 10-mouse replication cohort.

**Selection rule (deterministic):** a session qualifies with >= 400 trials, both block types and >= 80% accuracy on easy
trials (|contrast| >= 0.25); a mouse qualifies with >= 5 qualifying sessions; mice are ranked by total valid trials with
at most 2 per lab. The cohort is frozen in `data/processed/mice_selection.csv` (`--reselect` adopts a fresh ranking).

**Conventions:** `prior = +1` is a right-biased block (P(left stimulus) = 0.2); `choice = +1` is a Right response;
`rt = response_times - stimOn` (stimulus onset to wheel-threshold crossing); `prev_choice` is the true 1-back choice
(0 at session start and after a no-go). The unbiased opening trials of each session are dropped. ΔBIC = BIC(model) −
BIC(M2), so positive means M2 fits better.

---

## How the analysis developed (short version)

| Stage | What was added | Outcome |
|---|---|---|
| Track A | DDM simulator (M1-M3, fixed and Weibull bounds), QMP likelihood, recovery study | M1/M2 recovered well (r > 0.8); M3's τ_b not recoverable, so it is profiled over a grid |
| Track B | IBL pipeline, 10-mouse cohort, psychometrics, CBF, heterogeneity | empirical CBFs falling or flat, none rising |
| C1, first fits (2.5 s) | M1/M2/M3 with β, s_v, s_z, v_h, side bias | M1 rejected (+369); M2 vs M3 tied on BIC; CBF shape favours M2 (8/10) |
| C1, robust | inferred (ideal-observer) prior, lapses, common-seed rescoring, calibrated CBF-slope test | M1 rejected (+320); CBF test favours M2 in 10/10 |
| C1, round 3 | fast guesses, finer τ_b grid, replication cohort, GPU simulator | M1 still rejected; replication favours M2 on BIC too |
| C1, round 4 (final) | refit with RTs up to 5.0 s and a truncation-aware likelihood | same verdicts; M3's τ_b at its smallest grid value in 7/10 mice |
| C2 | Weibull bounds nested with fixed, truncation-aware likelihood, validation | no urgency: fixed preferred in 9/10 at 5.0 s; C1 unchanged under collapsing bounds |

Known limits: optimizer noise is large for single fits (always use replicate seeds); per-mouse 2.5 s collapse claims are
unreliable; the mice make more slow, accurate responses than any model in the class predicts.

---

## Running on Ada (IIIT SLURM cluster)

Copy the working tree (Git Bash, from the folder that contains `incm_project/`; IIIT VPN needed off campus):
```bash
tar --exclude=incm_project/.git --exclude=incm_project/data/raw --exclude=__pycache__ --exclude=.pytest_cache -czf incm_project.tgz incm_project
scp incm_project.tgz <user>@ada-gw1.iiit.ac.in:
ssh <user>@ada-gw1.iiit.ac.in 'tar xzf incm_project.tgz && rm incm_project.tgz'
```
Build the environment on a GPU compute node (the gateway runs a different OS and Python):
```bash
srun -A research --qos=medium -c 4 --gres=gpu:1 --mem-per-cpu=2G --time=01:00:00 --pty bash -l
module load u22/python/3.12.4 && python3 -m venv ~/incm_env && source ~/incm_env/bin/activate
pip install -r ~/incm_project/requirements.txt -r ~/incm_project/requirements-gpu.txt
cd ~/incm_project && python -m pytest -q tests/test_robust_c1.py && exit
```
Submit the final 5.0 s refit from the gateway (Ada caps a user at 38 CPUs, so the parts run one after another):
```bash
cd ~/incm_project && mkdir -p logs
A=$(sbatch --parsable --exclude=gnode069 --export=ALL,PART=robust      scripts/ada_round4.sbatch)
B=$(sbatch --parsable --exclude=gnode069 --export=ALL,PART=replication scripts/ada_round4.sbatch)
C=$(sbatch --parsable --exclude=gnode069 --export=ALL,PART=fastguess   scripts/ada_round4.sbatch)
D=$(sbatch --parsable --exclude=gnode069 --dependency=afterok:$A --export=ALL,PART=recovery scripts/ada_round4.sbatch)
sbatch --exclude=gnode069 --dependency=afterany:$B:$C:$D --export=ALL,PART=analyze scripts/ada_round4.sbatch
```
Watch with `squeue -u $USER` and `tail -f logs/<job>.out`; resubmitting the same command resumes from the saved fits.
Fetch the results with `scp -r <user>@ada-gw1.iiit.ac.in:incm_project/results/c1_5p0 results/` (likewise for
`c1_replication_5p0`, `recovery` and the matching `results/figures/` folders). The earlier rounds use `ada_c1_robust.sbatch` and
`ada_round3.sbatch`, submitted the same way.

---

## Interface contract

All simulators and empirical loaders return a `pandas.DataFrame` with:
- `subject_id` (`str`): subject or simulation identifier
- `trial_idx` (`int`): trial index ($0$ to $N-1$)
- `contrast` (`float`): signed visual contrast ($-1.0$ to $1.0$)
- `prior` (`float`): block prior ($-1.0$ for left 20/80, $+1.0$ for right 80/20)
- `prev_choice` (`int`): previous choice ($-1$ Left, $+1$ Right, $0$ initial)
- `choice` (`int`): current choice ($-1$ Left, $+1$ Right)
- `rt` (`float`): reaction time in seconds ($\ge t_0$)
