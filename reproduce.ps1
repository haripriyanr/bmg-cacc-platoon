# Re-runs every experiment, check and figure behind the paper (Windows PowerShell).
#   .\reproduce.ps1            200 seeds per configuration, as in the paper (about 1 h on 4 cores)
#   .\reproduce.ps1 -Seeds 20  quick check
param([int]$Seeds = 200, [int]$Workers = 4)
$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = 'src/python'; $env:WORKERS = "$Workers"; $env:OMP_NUM_THREADS = '1'; $env:MPLBACKEND = 'Agg'
$py = if (Test-Path .venv\Scripts\python.exe) { '.venv\Scripts\python.exe' } else { 'python' }

function Step($name, [string[]]$cmd) {
    Write-Host "== $name"
    & $py @cmd
    if ($LASTEXITCODE -ne 0) { throw "$name failed" }
}

Step 'Linear design checks'          @('-m', 'analysis.design_check')
Step 'Gate lockout analysis'         @('-m', 'analysis.gate_envelope')
Step 'Simulink cross-check (Python)' @('-m', 'analysis.simulink_check')
Step 'Deterministic tests T1-T3, T8' @('-m', 'experiments.run_all_benchmarks')
Step 'Monte Carlo'                   @('-m', 'experiments.monte_carlo', "$Seeds")
$env:SEED_BASE = '9000'; $env:T9_OUT = 'results/tables/t9_heldout_200.csv'; $env:T9_RAW = 'results/tables/t9_heldout_200_raw.csv'
Step 'Joint-fault test T9 (held out)' @('-m', 'experiments.test_candidates_t9', "$Seeds")
Step 'Mixed traffic T10'             @('-m', 'experiments.t10_mixed_traffic', "$Seeds")
Step 'BMG study'                     @('-m', 'experiments.bmg_study', "$Seeds")
Step 'Extended study (IMM, AQ, T11)'  @('-m', 'experiments.extended_study', "$Seeds")
Step 'Base-paper re-run'             @('-m', 'experiments.paper_headtohead')
if (Test-Path src/matlab/results/design_check_matlab.csv) { Step 'Python vs MATLAB' @('-m', 'analysis.compare_design_check') }
Step 'Architecture diagram'          @('-m', 'tools.draw_diagrams')
Step 'Paper figures'                 @('-m', 'report.paper_figures')
Step 'Paper (docx)'                  @('-m', 'report.build_journal_paper')
Write-Host 'Done. MATLAB/Simulink part: run src/matlab/run_all.m in MATLAB.'
