# CAVCOEX

Code and data for *Extensive Response to a Local Exclusion Cavity at
First-Order Coexistence*, by Louis-S. Bouchard.

Figure 1 evaluates a two-phase hard-sphere model. Figure 2 tests the
population response in a lattice gas. Figure 3 reconstructs the radius
dependence of phase preference from separate fluid and crystal samples;
it is not a measurement of switching between the phases.

Install the Python dependencies with `python3 -m pip install -r requirements.txt`,
then run `bash reproduce.sh` from the repository root.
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
