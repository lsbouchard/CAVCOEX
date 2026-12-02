#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p figures generated
export MPLBACKEND=Agg
for script in hs_two_state_model lattice_analysis verify_l64 fig2_lattice hs_phase_preference benchmark_fig3 check_numbers; do
  "${PYTHON:-python3}" "scripts/$script.py"
done
