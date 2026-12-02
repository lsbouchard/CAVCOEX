"""Verify archived trajectory and generator fingerprints; optionally replay short prefixes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
RAW = SCRIPTS.parent/'data'/'lattice_raw'
DATASETS = [
    ('lattice_gas_phase_switch', 'lattice_gas_phase_switch_trajectories',
     '893b24a196884b63a2a9322a8abefa2790e2d0dbd5121d9a09e75943e59968bc', range(4)),
    ('lattice_gas_additional_replicas', 'lattice_gas_additional_replicas',
     '8f86900706381c7064f9ffe6164f8166df4154662234a29ea42024e967aef679', range(4,12))]
FIELDS = ('magnetization', 'bond_sum', 'site_zero', 'site_right', 'cluster_size')
SIZES = (16,24,32,48,64)


def digest(path):
    with path.open('rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', action='store_true',
                        help='also regenerate 8 saved updates for two L=16 seeds per raw file')
    args = parser.parse_args()
    if args.prefix:
        from lattice_gas_phase_switch import _wolff_series, K_ISING
    for generator, archive, sha, replicas in DATASETS:
        metadata = json.loads((RAW/(generator+'_metadata.json')).read_text())
        for name, expected in {metadata['script']: metadata['script_sha256'],
                               **metadata['dependency_sha256']}.items():
            assert digest(SCRIPTS / Path(name).name) == expected, name
        path = RAW / (archive+'.npz')
        assert digest(path) == sha, path
        with np.load(path) as data:
            keys = {f'L{size}_replica{r}_{field}' for size in SIZES for r in replicas for field in FIELDS}
            assert keys == set(data.files), archive
            assert all(data[k].shape == (20000,) for k in keys), archive
            print(f'Fingerprints OK: {generator}, {archive} ({len(keys)} series).')
            if args.prefix:
                for r in replicas[:2]:
                    seed = 25_072_026 + 1009*16 + 104729*r
                    result = _wolff_series(16, K_ISING, seed, 2000, 8, (-1)**r)
                    for field, values in zip(FIELDS, result):
                        np.testing.assert_array_equal(values, data[f'L16_replica{r}_{field}'][:8],
                                                      err_msg=f'{archive}, seed={seed}, {field}')
                    print(f'Exact eight-update prefix: L=16, replica={r}, seed={seed}, all five fields.')


if __name__ == '__main__':
    main()
