# Simulation inputs and optional reruns

The default analysis uses the distributed simulation outputs. Regenerating a
plot does not require a new Monte Carlo campaign. Production launches below
are optional and can take significant CPU time.

## Continuum hard spheres (Fig. 3)

From the bundle root, `bash run_hs_campaign.sh --check` checks the 14
archived input files against the complete seed, cell-size, probe-count, and
stride manifest in `scripts/hs_campaign.py`. Each file contains 20
time-ordered block survival curves on the same 241-radius grid. There
are 13.7 billion probe positions, not 13.7 billion independent fluid or
crystal configurations. The stride was 10 sweeps in runs 101 and 201;
those early files omit the later `sweeps_between_samples` metadata key.

`bash run_hs_campaign.sh NEW_DIRECTORY` starts two workers and must be
given a directory that does not yet exist. It never replaces the supplied
histograms. Set `PYTHON` to select a Python with NumPy and Numba. A worker
failure or manifest mismatch gives a nonzero exit. Logs and any completed
runs remain in the new directory for diagnosis.

The initial solid (seed 12) and one-vacancy (seed 31) histograms came from
`hs_void_pilot.py` (archived source SHA-256
`fc66b85797978934417967686487f5776854b7aaa1c4fd392d9640e2c897ebc5`).
The pilot removed site 137; the subsequent generator selects a site with a
seeded random index. Both are fixed-occupancy runs. The launcher uses the
pilot program for the two original seeds, then converts the original field
names and adds the known run metadata. Each array and scalar in the two
distributed pilot files agrees exactly with this conversion of the original
outputs. The other twelve runs use `hs_void_mc.py`. The original production
logs are in `data/log_coreA.txt` and `data/log_coreB.txt`. The complete
continuum campaign has not been rerun to establish cross-platform,
bit-identical random trajectories.

## Square-lattice gas (Fig. 2)

`data/lattice_raw/` contains the two original trajectory archives and their
generation metadata. The archived source snapshots
`lattice_gas_phase_switch.py` and `lattice_gas_additional_replicas.py` in
this directory have the SHA-256 fingerprints recorded in those metadata
files. The bundled figure is analyzed by `lattice_analysis.py` and plotted
by `fig2_lattice.py`; the older source snapshots are included to regenerate
the underlying trajectories, not to recreate their historical analyses.

From the bundle root, `python3 scripts/check_lattice_sources.py` checks both
source fingerprints, both archive hashes and all 300 time-series keys and
lengths. Add `--prefix` to replay the original 2,000 equilibration updates
and the first eight production updates for four seeds at L=16, spanning
both archives and both signs of the initial magnetization. All five recorded
observables match the archived prefixes exactly. This is a bounded source
and seed check, not a new run of all 60 trajectories. The prefix replay and
production generators require NumPy, Numba, SciPy, pandas and Matplotlib;
archive-only verification requires just NumPy.

To regenerate all lattice trajectories separately, create an empty scratch
directory with children `scripts/`, `data_raw/` and `generated/`, copy the
two original `lattice_gas_*.py` source files to its `scripts/` directory, and
execute the two `reproduce_command` entries in the archived metadata from
that scratch directory. The commands write under the **scratch** project;
the archived metadata describe the historical run, not current package
paths. Each of five sizes has 12 independent seeds: replicas 0–3 are in
the baseline archive and 4–11 in the additional archive. Each seed is
`25072026 + 1009*L + 104729*replica`; one saved record follows each Wolff
cluster update after equilibration. Compare the numerical arrays, not file
timestamps or incidental metadata from the runtime.
