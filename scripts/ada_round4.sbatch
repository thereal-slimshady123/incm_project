#!/bin/bash
# Round 4 on Ada: the robust C1 analysis at the 5.0 s RT cutoff with the truncation-aware likelihood.
# The 2.5 s cutoff used so far removed 6-23% of trials, the slow ones, which is where M3's growing bias would differ
# most from M2. M1, M2 and M3 are all refitted on the 5.0 s data so their BICs are comparable.
#
# One script, several parts (PART=...), so the parts can run on different nodes at the same time:
#   robust       main cohort, robust variant (inferred prior + lapses), 3 seeds, re-scored   -> results/c1_5p0
#   fastguess    main cohort, robust + fast guesses                                          -> results/c1_5p0
#   replication  10 replication mice, robust variant                                         -> results/c1_replication_5p0
#   recovery     model recovery at the fitted robust parameters (needs PART=robust first)    -> results/recovery/robust_5p0_*
#   analyze      tables, tests and figures for both cohorts (run last)
#   all          everything in order on one node
# Every step resumes from its saved fits, so resubmitting a part continues where it stopped.
#
# Submit all parts at once (from ~/incm_project on the gateway):
#   mkdir -p logs
#   A=$(sbatch --parsable --export=ALL,PART=robust      scripts/ada_round4.sbatch)
#   B=$(sbatch --parsable --export=ALL,PART=replication scripts/ada_round4.sbatch)
#   C=$(sbatch --parsable --export=ALL,PART=fastguess   scripts/ada_round4.sbatch)
#   D=$(sbatch --parsable --dependency=afterok:$A --export=ALL,PART=recovery scripts/ada_round4.sbatch)
#   sbatch --dependency=afterany:$B:$C:$D --export=ALL,PART=analyze scripts/ada_round4.sbatch
# Watch: squeue -u $USER ; grep -E "STEP|DONE|FAILED" logs/round4_*.out
#
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -c 38                  # Ada caps a job at 38 CPUs
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=1500M
#SBATCH --time=1-00:00:00
#SBATCH --job-name=c1_round4
#SBATCH --output=logs/round4_%j.out

set -o pipefail
module load u22/python/3.12.4 2>/dev/null || true
source ~/incm_env/bin/activate
cd ~/incm_project
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
N_JOBS=${N_JOBS:-${SLURM_CPUS_PER_TASK:-38}}
PART=${PART:-all}
REP=data/processed/replication
MAIN5=(--rt-max 5.0 --out results/c1_5p0)
REP5=(--rt-max 5.0 --cohort "$REP/cohort_rt5p0.parquet" --extended "$REP/cohort_extended.parquet" --out results/c1_replication_5p0)

echo "job ${SLURM_JOB_ID:-local} PART=${PART} on $(hostname), ${N_JOBS} workers, started $(date)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
if python -c "from numba import cuda; assert cuda.is_available(); print('CUDA devices:', len(cuda.gpus))"; then
    export INCM_BACKEND=cuda
else
    echo "WARNING: no usable GPU (numba-cuda missing or no driver): running on the CPU"
fi
echo "simulator backend: ${INCM_BACKEND:-numba}"

FAILED=()
step() {                      # step <name> <command...>: run, log, keep going if it fails
    local name=$1; shift
    echo; echo "=== STEP ${name}  $(date)"
    if "$@"; then echo "=== DONE ${name}  $(date)"; else echo "=== FAILED ${name}  $(date)"; FAILED+=("$name"); fi
}

if [ "$PART" = robust ] || [ "$PART" = all ]; then
    step robust_fit      python -u run_c1.py fit     --variant robust "${MAIN5[@]}" --n-jobs "$N_JOBS"
    step robust_score    python -u run_c1.py rescore --variant robust "${MAIN5[@]}" --n-jobs "$N_JOBS"
    step robust_analyze  python -u run_c1.py analyze "${MAIN5[@]}"      # writes c1_robust_best_fits.csv for the recovery
fi
if [ "$PART" = fastguess ] || [ "$PART" = all ]; then
    step fastguess_fit   python -u run_c1.py fit     --variant fastguess "${MAIN5[@]}" --n-jobs "$N_JOBS"
    step fastguess_score python -u run_c1.py rescore --variant fastguess "${MAIN5[@]}" --n-jobs "$N_JOBS"
fi
if [ "$PART" = replication ] || [ "$PART" = all ]; then
    if [ ! -f "$REP/cohort_rt5p0.parquet" ]; then
        step replication_data python -u run_track_b.py --replication
    fi
    step replication_fit   python -u run_c1.py fit     --variant robust "${REP5[@]}" --n-jobs "$N_JOBS"
    step replication_score python -u run_c1.py rescore --variant robust "${REP5[@]}" --n-jobs "$N_JOBS"
fi
if [ "$PART" = recovery ] || [ "$PART" = all ]; then
    if [ ! -f results/c1_5p0/c1_robust_best_fits.csv ]; then
        step robust_analyze python -u run_c1.py analyze "${MAIN5[@]}"
    fi
    step recovery python -u scripts/validate_robust_recovery.py --variant robust --rt-max 5.0 --n-jobs "$N_JOBS"
fi
if [ "$PART" = analyze ] || [ "$PART" = all ]; then
    step analyze             python -u run_c1.py analyze "${MAIN5[@]}" --fig-dir results/figures/c1_5p0
    step analyze_replication python -u run_c1.py analyze "${REP5[@]}" --fig-dir results/figures/c1_replication_5p0
fi

if [ ${#FAILED[@]} -eq 0 ]; then
    echo "ALL DONE (PART=${PART}) $(date)"
else
    echo "FINISHED WITH FAILURES: ${FAILED[*]}  $(date)   (fix, then resubmit: finished fits are kept)"
    exit 1
fi
