#!/usr/bin/env bash
# Re-runs every experiment, check and figure behind the paper (Linux / macOS).
#   ./reproduce.sh        200 seeds per configuration, as in the paper (about 1 h on 4 cores)
#   ./reproduce.sh 20     quick check
set -euo pipefail
SEEDS="${1:-200}"
export PYTHONPATH=src/python WORKERS="${WORKERS:-4}" OMP_NUM_THREADS=1 MPLBACKEND=Agg
PY="${PY:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"

step() { echo "== $1"; shift; "$PY" "$@"; }

step "Linear design checks"           -m analysis.design_check
step "Gate lockout analysis"          -m analysis.gate_envelope
step "Simulink cross-check (Python)"  -m analysis.simulink_check
step "Deterministic tests T1-T3, T8"  -m experiments.run_all_benchmarks
step "Monte Carlo"                    -m experiments.monte_carlo "$SEEDS"
SEED_BASE=9000 T9_OUT=results/tables/t9_heldout_200.csv T9_RAW=results/tables/t9_heldout_200_raw.csv \
  step "Joint-fault test T9 (held out)" -m experiments.test_candidates_t9 "$SEEDS"
step "Mixed traffic T10"              -m experiments.t10_mixed_traffic "$SEEDS"
step "BMG study"                      -m experiments.bmg_study "$SEEDS"
step "Extended study (IMM, AQ, T11)"   -m experiments.extended_study "$SEEDS"
step "Base-paper re-run"              -m experiments.paper_headtohead
[ -f src/matlab/results/design_check_matlab.csv ] && step "Python vs MATLAB" -m analysis.compare_design_check
step "Architecture diagram"           -m tools.draw_diagrams
step "Paper figures"                  -m report.paper_figures
step "Paper (docx)"                   -m report.build_journal_paper
echo "Done. MATLAB/Simulink part: run src/matlab/run_all.m in MATLAB."
