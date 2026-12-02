#!/usr/bin/env python3
"""Arithmetic checks on selected manuscript benchmarks (not a TeX linter).
Compare a recomputed value with its recorded rounded target. The targets below
are explicit for easy inspection: this does not parse the manuscript or prove
that all numbers appearing in it have been checked. Whole-curve hard-sphere
quantities are generated separately by hs_phase_preference.py."""
import numpy as np, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import lattice_analysis as la
from hs_phase_preference import RHO_F, RHO_S, BETA_P, LNZ, z_fluid

bad = []
def check(label, value, quoted, tol):
    ok = abs(value - quoted) <= tol
    print('%-62s computed %-12.6g quoted %-10g %s' % (label, value, quoted, 'ok' if ok else '<-- MISMATCH'))
    if not ok: bad.append(label)

# --- lattice gas, exact inputs (Sec. IV B)
check('m0 (Yang)', la.m0, 0.91132, 5e-6); check('c1 (Onsager)', la.c1, 0.87278, 5e-6)
check('gas density', la.rho_g, 0.0443, 5e-5); check('liquid density', la.rho_l, 0.9557, 5e-5)
check('empty pair, gas', la.p_g, 0.9239, 5e-5); check('empty pair, liquid', la.p_l, 0.0125, 5e-5)
check('a, empty pair', la.a_pair, 4.300, 5e-4); check('a, pinned particle', la.a_guest, -3.071, 5e-4)
check('prediction at h=0, pair, 64x64', -la.profile(0, la.a_pair) * 4096, 1816.41, 5e-3)
check('prediction at h=0, particle, 64x64', la.profile(0, la.a_guest) * 4096, 1700.87, 5e-3)
d = np.genfromtxt(os.path.join(ROOT, 'data', 'lattice_response.csv'), delimiter=',', names=True)
r = d[(d['L'] == 64) & (d['h'] == 0)][0]
check('measured at h=0, pair, 64x64', -r['dN_pair_per_site'] * 4096, 1816.85, 5e-3); check('  its standard error', r['se_dN_pair'] * 4096, 0.14, 5e-3)
check('measured at h=0, particle, 64x64', r['dN_guest_per_site'] * 4096, 1700.30, 5e-3); check('  its standard error', r['se_dN_guest'] * 4096, 0.17, 5e-3)
for L, qp, qg in ((16, 7.1, 3.2), (24, 3.4, 1.5), (32, 2.0, 0.9), (48, 0.9, 0.4), (64, 0.5, 0.2)):
    s = d[d['L'] == L]
    check('Table I, L=%d, pair (%% of peak)' % L, 100 * np.abs(s['dN_pair_per_site'] - s['pred_pair']).max() / (la.m0 * np.tanh(la.a_pair / 4)), qp, 0.05)
    check('Table I, L=%d, particle (%% of peak)' % L, 100 * np.abs(s['dN_guest_per_site'] - s['pred_guest']).max() / (la.m0 * np.tanh(-la.a_guest / 4)), qg, 0.05)

# --- hard spheres, quantities derived from published coexistence data (Secs. III and V)
rf, rs = 0.9394, 1.0373                                       # densities as quoted in the text
check('ln(rho_s/rho_f)', np.log(rs / rf), 0.099, 5e-4)
check('(drho)^2 / [2(rho_f+rho_s)] / rho_bar', (rs - rf) ** 2 / (rf + rs) ** 2, 0.00245, 5e-6)
h = 1e-4; S_f = 1 / (((RHO_F + h) * z_fluid(RHO_F + h) - (RHO_F - h) * z_fluid(RHO_F - h)) / (2 * h))
check('S(0), fluid at freezing (mKLM)', S_f, 0.019, 5e-4)
zs = lambda r: 3 / (1 - r / np.sqrt(2)) - 0.5921 * (r / np.sqrt(2) - 0.7072) / (r / np.sqrt(2) - 0.601)
S_s = 1 / (((RHO_S + h) * zs(RHO_S + h) - (RHO_S - h) * zs(RHO_S - h)) / (2 * h))
check('S(0), crystal at melting (Speedy)', S_s, 0.025, 5e-4)
check('V_min = 2(rho_f+rho_s)(1-S)/(drho)^2', 2 * (rf + rs) * (1 - (S_f + S_s) / 2) / (rs - rf) ** 2, 400, 6)
check('a at R = sigma/2', np.log((1 - rf * np.pi / 6) / (1 - rs * np.pi / 6)), 0.106, 5e-4)
check('a at R = sigma', -np.log(rs / rf), -0.099, 5e-4)
slope = -6 * BETA_P * (1 / RHO_F - 1 / RHO_S)
check('da/dR at sigma = -6 beta P (v_f - v_s)', slope, -6.98, 5e-3)
check('linear estimate of R*', 1 - np.log(rs / rf) / abs(slope), 0.986, 5e-4)
check('octahedral hole (4/rho_s)^(1/3)/2', (4 / RHO_S) ** (1 / 3) / 2, 0.784, 5e-4)
check('p_s(sigma) = rho_s/zeta (units 1e-7)', RHO_S * np.exp(-LNZ) * 1e7, 1.1, 0.05)
check('ln zeta at coexistence (mKLM)', LNZ, 16.077, 5e-4)
check('fluid density at beta P = 11.5727 (mKLM)', RHO_F, 0.9393, 5e-5)
print('\n%d mismatch(es)' % len(bad)); sys.exit(1 if bad else 0)
