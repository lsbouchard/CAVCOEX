# Reproduce the three manuscript figures

Run `bash reproduce.sh` here (Python 3, NumPy, SciPy, pandas, Matplotlib).
This rebuilds the figures and numerical summaries, replays the independent
lattice-size prediction with 2,000 bootstrap draws, prints the comparison
with published hard-sphere insertion works, and checks quoted numbers.
The PDFs in `figures/` are the manuscript figures. PDF metadata and
font rendering can vary between installations.

The spatial-probe histograms and lattice trajectories are under `data/`.
For seeds, simulation settings and optional simulation reruns, see
[input provenance](scripts/RAW_PROVENANCE.md). Statistical sampling errors
and sensitivity to reconstruction choices are recorded separately in
[the uncertainty analysis](data/hs_curve_uncertainty.json).

The repository's noncommercial license and as-is, no-support terms apply.
