#!/usr/bin/env python3
"""Empty-ball (void) probability p(R) for hard spheres by canonical Monte Carlo.

A point u is drawn uniformly in the periodic cell, independently of the
configuration; d(u) is the distance from u to the nearest sphere centre.
p(R) = Prob[d(u) > R] is the probability that a ball of radius R around u
contains no centre.  The script accumulates the survival function of d(u)
on a grid of radii, in 20 blocks, for one of three systems (sigma = 1):

  fluid    N = 4*ncell^3 spheres at density RHO_F
  solid    N = 4*ncell^3 spheres on an fcc lattice at density RHO_S
  vacancy  the same fcc cell with one sphere removed (N = 4*ncell^3 - 1)

usage:  python hs_void_mc.py MODE NCELL SEED NSAMPLES PROBES_PER_SAMPLE OUTDIR [SWEEPS_BETWEEN_SAMPLES=10]

Coexistence state (see manuscript, Appendix C):
  beta*P*sigma^3 = 11.5727          Fernandez et al., PRL 108, 165701 (2012)
  crystal  v_s = 0.96405 sigma^3    same reference
  fluid    rho_f = 0.939333         density at which the mKLM equation of state
                                    [Pieprzyk et al., PCCP 21, 6886 (2019)] gives
                                    that pressure; published value 0.93943(9)
Requires numpy and numba.
"""
import sys, time
import numpy as np
import numba as nb

RHO_F = 0.9393333546
RHO_S = 1.0 / 0.96405
RMIN, RMAX, NB = 0.45, 1.05, 240      # grid for the nearest-centre distance
NBLOCK = 20


@nb.njit(cache=True)
def overlap(x, i, xi, L):
    for j in range(x.shape[0]):
        if j == i:
            continue
        d0 = x[j, 0] - xi[0]; d0 -= L * np.round(d0 / L)
        d1 = x[j, 1] - xi[1]; d1 -= L * np.round(d1 / L)
        d2 = x[j, 2] - xi[2]; d2 -= L * np.round(d2 / L)
        if d0 * d0 + d1 * d1 + d2 * d2 < 1.0:
            return True
    return False


@nb.njit(cache=True)
def sweeps(x, L, dmax, ns):
    """ns Monte Carlo sweeps of single-sphere displacements; returns acceptance."""
    N = x.shape[0]; acc = 0; xi = np.empty(3)
    for s in range(ns):
        for k in range(N):
            i = np.random.randint(N)
            for c in range(3):
                xi[c] = x[i, c] + dmax * (2 * np.random.random() - 1)
            if not overlap(x, i, xi, L):
                for c in range(3):
                    x[i, c] = xi[c] - L * np.floor(xi[c] / L)
                acc += 1
    return acc / (ns * N)


@nb.njit(cache=True)
def any_overlap(x, L):
    N = x.shape[0]
    for i in range(N):
        for j in range(i + 1, N):
            d0 = x[j, 0] - x[i, 0]; d0 -= L * np.round(d0 / L)
            d1 = x[j, 1] - x[i, 1]; d1 -= L * np.round(d1 / L)
            d2 = x[j, 2] - x[i, 2]; d2 -= L * np.round(d2 / L)
            if d0 * d0 + d1 * d1 + d2 * d2 < 1.0:
                return True
    return False


@nb.njit(cache=True)
def probe(x, L, nc, nprobe, hist):
    """Histogram the nearest-centre distance of nprobe uniform points (cell list)."""
    N = x.shape[0]; w = L / nc
    head = -np.ones(nc * nc * nc, np.int64); nxt = -np.ones(N, np.int64)
    for i in range(N):
        c = (int(x[i, 0] / w) % nc) * nc * nc + (int(x[i, 1] / w) % nc) * nc + (int(x[i, 2] / w) % nc)
        nxt[i] = head[c]; head[c] = i
    db = (RMAX - RMIN) / NB
    for p in range(nprobe):
        u0 = L * np.random.random(); u1 = L * np.random.random(); u2 = L * np.random.random()
        c0 = int(u0 / w) % nc; c1 = int(u1 / w) % nc; c2 = int(u2 / w) % nc
        m = 1e9
        for a in range(-1, 2):
            for b in range(-1, 2):
                for c in range(-1, 2):
                    cc = ((c0 + a) % nc) * nc * nc + ((c1 + b) % nc) * nc + ((c2 + c) % nc)
                    j = head[cc]
                    while j >= 0:
                        d0 = x[j, 0] - u0; d0 -= L * np.round(d0 / L)
                        d1 = x[j, 1] - u1; d1 -= L * np.round(d1 / L)
                        d2 = x[j, 2] - u2; d2 -= L * np.round(d2 / L)
                        r2 = d0 * d0 + d1 * d1 + d2 * d2
                        if r2 < m:
                            m = r2
                        j = nxt[j]
        d = np.sqrt(m)
        if d >= RMAX:
            hist[NB] += 1
        elif d >= RMIN:
            hist[int((d - RMIN) / db)] += 1


@nb.njit(cache=True)
def pairs_within(x, L, rc):
    N = x.shape[0]; n = 0
    for i in range(N):
        for j in range(i + 1, N):
            d0 = x[j, 0] - x[i, 0]; d0 -= L * np.round(d0 / L)
            d1 = x[j, 1] - x[i, 1]; d1 -= L * np.round(d1 / L)
            d2 = x[j, 2] - x[i, 2]; d2 -= L * np.round(d2 / L)
            if d0 * d0 + d1 * d1 + d2 * d2 < rc * rc:
                n += 1
    return n


@nb.njit(cache=True)
def min_pair_distance(x, L):
    N = x.shape[0]; m = 1e9
    for i in range(N):
        for j in range(i + 1, N):
            d0 = x[j, 0] - x[i, 0]; d0 -= L * np.round(d0 / L)
            d1 = x[j, 1] - x[i, 1]; d1 -= L * np.round(d1 / L)
            d2 = x[j, 2] - x[i, 2]; d2 -= L * np.round(d2 / L)
            r2 = d0 * d0 + d1 * d1 + d2 * d2
            if r2 < m:
                m = r2
    return np.sqrt(m)


@nb.njit
def seed_numba(s):
    np.random.seed(s)


def fcc(ncell, L):
    a = L / ncell
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    pts = [(np.array([i, j, k]) + b) * a for i in range(ncell) for j in range(ncell)
           for k in range(ncell) for b in basis]
    return np.array(pts) + 0.01


def main():
    mode, ncell, seed, nsamp, npr, outdir = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
                                             int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    nsweep = int(sys.argv[7]) if len(sys.argv) > 7 else 10      # sweeps between sampled configurations
    rng = np.random.default_rng(seed); seed_numba(seed)
    nsite = 4 * ncell ** 3
    if mode == 'fluid':
        N = nsite; L = (N / RHO_F) ** (1 / 3)
        L0 = (N / 0.70) ** (1 / 3); x = fcc(ncell, L0)
        sweeps(x, L0, 0.3, 3000)                       # melt the lattice at low density
        Lc = L0
        while Lc > L:                                  # compress to the target density
            # shrink by the largest factor that leaves the closest pair just apart
            Ln = max(L, Lc * (1 + 1e-9) / min_pair_distance(x, Lc), Lc * 0.995)
            x = x * (Ln / Lc); Lc = Ln
            sweeps(x, Lc, 0.08, 5)
        dmax = 0.08
    elif mode in ('solid', 'vacancy'):
        N = nsite; L = (nsite / RHO_S) ** (1 / 3); x = fcc(ncell, L); dmax = 0.06
        if mode == 'vacancy':
            x = np.delete(x, rng.integers(nsite), axis=0); N = nsite - 1
    else:
        raise SystemExit('mode must be fluid, solid or vacancy')
    assert not any_overlap(x, L)
    acc = sweeps(x, L, dmax, 20000)                    # equilibration
    nc = int(L / RMAX); H = np.zeros((NBLOCK, NB + 1)); t0 = time.time(); npair = 0; ng = 0
    per_block = nsamp // NBLOCK
    for b in range(NBLOCK):
        h = np.zeros(NB + 1, np.int64)
        for s in range(per_block):
            sweeps(x, L, dmax, nsweep); probe(x, L, nc, npr, h)
            npair += pairs_within(x, L, 1.01); ng += 1
        H[b] = h
        print(mode, N, seed, 'block', b, 'elapsed', round(time.time() - t0), flush=True)
    probes_per_block = per_block * npr
    surv = H[:, ::-1].cumsum(axis=1)[:, ::-1] / probes_per_block     # surv[b,k] = P(d >= edge_k)
    edges = RMIN + np.arange(NB + 1) * (RMAX - RMIN) / NB
    rho = N / L ** 3
    g_shell = npair / ng / (N / 2 * rho * 4 * np.pi / 3 * (1.01 ** 3 - 1))  # mean g(r) on [1,1.01]
    out = f'{outdir}/void_{mode}_N{N}_seed{seed}.npz'
    np.savez_compressed(out, edges=edges, blocks=surv, N=N, nsite=nsite, L=L, rho=rho, acceptance=acc,
                        g_shell=g_shell, probes_per_block=probes_per_block, seed=seed, sweeps_between_samples=nsweep)
    k = lambda r: int(round((r - RMIN) / ((RMAX - RMIN) / NB)))
    print('wrote', out, 'rho', rho, 'acc', acc, 'g[1,1.01]', g_shell, 'total probes', probes_per_block * NBLOCK)
    for R in (0.5, 0.7, 0.9, 1.0):
        print('  p(%.2f) = %.4e +- %.1e' % (R, surv.mean(0)[k(R)], surv.std(0, ddof=1)[k(R)] / np.sqrt(NBLOCK)))


if __name__ == '__main__':
    main()
