#!/usr/bin/env python3
"""Check of the probe sampling at R = sigma in a moderately dense fluid (rho = 0.5), where
the insertion probability rho/zeta = exp(-beta mu_ex) is large and accurately known."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hs_void_mc as m
from hs_phase_preference import z_fluid, mu_fluid

rho, ncell = 0.5, 4
N = 4 * ncell ** 3; L = (N / rho) ** (1 / 3)
m.seed_numba(7); x = m.fcc(ncell, L); m.sweeps(x, L, 0.3, 5000)
nc = int(L / m.RMAX); H = np.zeros((20, m.NB + 1))
for b in range(20):
    h = np.zeros(m.NB + 1, np.int64)
    for s in range(100):
        m.sweeps(x, L, 0.3, 5); m.probe(x, L, nc, 20000, h)
    H[b] = h
surv = H[:, ::-1].cumsum(axis=1)[:, ::-1] / (100 * 20000)
k = lambda r: int(round((r - m.RMIN) / ((m.RMAX - m.RMIN) / m.NB)))
h_ = 1e-4; dP = lambda r: ((r + h_) * z_fluid(r + h_) - (r - h_) * z_fluid(r - h_)) / (2 * h_)
S = 1 / dP(rho); dlnS = -rho * (dP(rho + 1e-3) - dP(rho - 1e-3)) / 2e-3 / dP(rho)
delta = 0.5 * ((1 / S - 1) + dlnS)
exact = np.exp(np.log(rho) - mu_fluid(rho))
for R, ex in ((0.5, 1 - rho * np.pi / 6), (1.0, exact * np.exp(-delta / N))):
    print('R=%.1f: sampled %.5f +- %.5f   expected %.5f%s' % (R, surv.mean(0)[k(R)], surv.std(0, ddof=1)[k(R)] / np.sqrt(20), ex,
          '' if R < 1 else '  (bulk %.5f times finite-N factor exp(-%.2f/N))' % (exact, delta)))
