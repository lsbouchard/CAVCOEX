"""Check archived hard-sphere input manifests or launch the specified two-worker rerun.

Never overwrites an existing directory. Pilot generator output is losslessly
repackaged; older production files may not record the default sampling stride.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
# mode, fcc cells per edge, seed, sampled configurations, probes per sample, stride.
GROUPS = (
    [('vacancy', 4, 31, 5000, 300000, 10), ('vacancy', 4, 101, 5000, 300000, 10)]
    + [('vacancy', 4, s, 4000, 300000, 50) for s in (102, 103, 104, 105)],
    [('solid', 4, 12, 2000, 200000, 10), ('fluid', 5, 201, 5000, 200000, 10),
     ('fluid', 5, 202, 5000, 200000, 10), ('solid', 5, 301, 2000, 200000, 10),
     ('vacancy', 5, 401, 3000, 300000, 30), ('fluid', 4, 211, 5000, 200000, 20),
     ('solid', 6, 302, 2000, 200000, 10), ('fluid', 6, 221, 4000, 200000, 20)])


def filename(mode, ncell, seed):
    n = 4*ncell**3 - int(mode == 'vacancy')
    return f'void_{mode}_N{n}_seed{seed}.npz'


def repack_pilot(pilot_path, dest, spec):
    mode, ncell, seed, samples, probes, stride = spec
    assert seed in (12, 31) and samples * probes % 20 == 0
    with np.load(pilot_path) as d:
        assert int(d['probes']) == samples*probes//20
        converted = dict(edges=d['edges'], blocks=d['blocks'], N=d['N'], L=d['L'],
                         nsite=4*ncell**3, rho=d['rho'], acceptance=d['acc'],
                         g_shell=d['g_shell'], probes_per_block=d['probes'],
                         seed=seed, sweeps_between_samples=stride)
        with (dest / filename(mode, ncell, seed)).open('xb') as out:
            np.savez_compressed(out, **converted)


def check(dest):
    paths = set()
    total = 0
    for group in GROUPS:
        for mode, ncell, seed, samples, probes, stride in group:
            path = dest / filename(mode, ncell, seed)
            paths.add(path)
            with np.load(path) as d:
                nsite = 4*ncell**3
                n = nsite - int(mode == 'vacancy')
                assert int(d['N']) == n and int(d['nsite']) == nsite and int(d['seed']) == seed, path
                assert np.isclose(n / float(d['L'])**3, float(d['rho'])), path
                assert int(d['probes_per_block'])*20 == samples*probes, path
                if 'sweeps_between_samples' in d:
                    assert int(d['sweeps_between_samples']) == stride, path
                else:
                    assert seed in (101, 201) and stride == 10, path
                blocks = d['blocks']
                assert blocks.shape == (20, 241) and np.all(np.diff(blocks,axis=1) <= 0), path
                assert np.all((blocks >= 0) & (blocks <= 1)), path
                assert np.allclose(d['edges'], np.linspace(.45,1.05,241), rtol=0, atol=3e-16), path
                total += samples*probes
    assert paths == set(dest.glob('void*_seed*.npz')), 'missing or unexpected campaign inputs'
    print(f'Validated {len(paths)} runs, {20*len(paths)} block curves, {total:,} probes.')


def run_group(index, specs, dest):
    with (dest / f'worker_{index}.log').open('x', buffering=1) as log:
        for spec in specs:
            mode, ncell, seed, nsamp, probes, stride = spec
            if seed in (12, 31):
                args = [sys.executable, SCRIPTS/'hs_void_pilot.py', mode, str(seed), str(nsamp), str(probes)]
                cwd = dest / 'pilots'
            else:
                args = [sys.executable, SCRIPTS/'hs_void_mc.py', mode, str(ncell), str(seed),
                        str(nsamp), str(probes), dest, str(stride)]
                cwd = dest
            print('Running', ' '.join(map(str,args)), file=log)
            subprocess.run(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)
            if seed in (12, 31):
                repack_pilot(cwd / f'void_{mode}_{seed}.npz', dest, spec)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == '--check':
        check(SCRIPTS.parent/'data')
    else:
        dest = Path(sys.argv[1]).expanduser().resolve()
        try:
            dest.mkdir(exist_ok=False)
        except FileExistsError:
            raise SystemExit(f'Refusing to overwrite existing output directory: {dest}')
        (dest/'pilots').mkdir()
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(run_group, i, group, dest) for i, group in enumerate(GROUPS)]
            for job in jobs:
                job.result()  # a failed worker makes the launcher exit nonzero
        check(dest)
