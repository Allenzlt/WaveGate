#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WAVEGATE_HOME="${REPO_ROOT}"
cd "${REPO_ROOT}"

echo "[$(date)] Starting WaveGate end-to-end replication suite..."

# Step 1: Section 3 model-free empirical diagnostics across 4 freeway networks
echo "[$(date)] === STAGE 1/4: Section 3 Empirical Diagnostics (PEMS04, PEMS08, METR-LA, PEMS-BAY) ==="
python -u src/01_empirical_diagnostics.py

# Step 2: Macroscopic 3-seed benchmarks + controlled ablations + 21 Newey-West HAC DM tests
echo "[$(date)] === STAGE 2/4: Macroscopic 3-Seed Suite (METR-LA, PEMS-BAY, PEMS08) ==="
python -u src/04_run_macro_benchmarks.py --datasets METR-LA,PEMS-BAY,PEMS08 --seeds 42,43,44

# Step 3: Microscopic Prop. 4 NGSIM shockwave suite (US-101, I-80) & METR-LA detector-outage stress test
echo "[$(date)] === STAGE 3/4: Microscopic NGSIM (L_max=400 ft) & METR-LA Fault Stress Test ==="
python -u src/05_run_ngsim_and_fault.py --task all --seeds 42,43,44

# Step 4: Modular overhead & deployment profiling + figure/table regeneration
echo "[$(date)] === STAGE 4/4: Deployment Profiling & Figure/Table Verification ==="
python -u src/06_profile_deployment.py
python -u scripts/render_figures.py
python -u scripts/emit_latex_tables.py

echo "[$(date)] WaveGate full replication suite complete!"
