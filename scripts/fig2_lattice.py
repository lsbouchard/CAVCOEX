#!/usr/bin/env python3
"""Figure 2: lattice-gas test of the phase-selection formula (reads data/lattice_response.csv)."""
import numpy as np, os, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
import importlib.util
spec = importlib.util.spec_from_file_location('la', os.path.join(HERE, 'lattice_analysis.py')); la = importlib.util.module_from_spec(spec); spec.loader.exec_module(la)
d = np.genfromtxt(os.path.join(ROOT, 'data', 'lattice_response.csv'), delimiter=',', names=True)
INK, INK2, GRID, B, O = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#eb6834'
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'mathtext.fontset': 'dejavusans'})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
for a in ax:
    a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    for s in ('top', 'right'): a.spines[s].set_visible(False)
hh = np.linspace(-8, 10, 721); z = la.m0 * hh; q = la.logistic(z)
r = d[d['L'] == 64]; sub = (np.abs(r['h'] * 4 % 4) < 1e-9)            # integer h for symbols
# (a) cavity work relative to its gas-side value
Wp = -np.log((1 - q) * la.p_g + q * la.p_l) + np.log(la.p_g)
Wg = -np.log((1 - q) * la.rho_g + q * la.rho_l) + np.log(la.rho_g)
ax[0].plot(hh, Wp, color=B, lw=1.6); ax[0].plot(hh, Wg, color=O, lw=1.6)
ax[0].plot(r['h'][sub], r['betaW_pair'][sub] + np.log(la.p_g), 'o', ms=4.2, mfc='white', mec=B, mew=1.2)
ax[0].plot(r['h'][sub], r['betaW_guest_rel'][sub] + np.log(la.rho_g), 's', ms=4.0, mfc='white', mec=O, mew=1.2)
ax[0].axhline(0, color=INK2, lw=0.7)
ax[0].annotate('empty pair', xy=(2.9, 2.75), xytext=(-7.6, 3.3), color=INK, fontsize=8.5, va='center', arrowprops=dict(arrowstyle='-', color=B, lw=1.2))
ax[0].annotate('pinned particle', xy=(-1.1, -1.85), xytext=(-7.6, -2.4), color=INK, fontsize=8.5, va='center', arrowprops=dict(arrowstyle='-', color=O, lw=1.2))
ax[0].set_xlabel(r'field offset $h=V\beta(\mu-\mu_{\rm coex})$'); ax[0].set_ylabel(r'$\beta[W_\mu(h)-W_\mu^{\rm gas}]$')
ax[0].set_title('(a)', loc='left', fontsize=9.5, color=INK); ax[0].set_xlim(-8.3, 10.3)
# (b) response per site
ax[1].plot(hh, la.profile(hh, la.a_pair), color=B, lw=1.6); ax[1].plot(hh, la.profile(hh, la.a_guest), color=O, lw=1.6)
ax[1].plot(r['h'][sub], r['dN_pair_per_site'][sub], 'o', ms=4.2, mfc='white', mec=B, mew=1.2, label='empty pair, $L=64$')
ax[1].plot(r['h'][sub], r['dN_guest_per_site'][sub], 's', ms=4.0, mfc='white', mec=O, mew=1.2, label='pinned particle, $L=64$')
ax[1].plot([], [], color=INK2, lw=1.6, label='two-phase prediction')
ax[1].axhline(0, color=INK2, lw=0.7)
ax[1].set_xlabel(r'field offset $h=V\beta(\mu-\mu_{\rm coex})$'); ax[1].set_ylabel(r'$\Delta N/V$')
ax[1].set_title('(b)', loc='left', fontsize=9.5, color=INK); ax[1].set_xlim(-8.3, 10.3); ax[1].set_ylim(-0.82, 0.98)
ax[1].legend(frameon=False, fontsize=7.6, loc='upper right', handlelength=1.6, borderaxespad=0.1)
fig.tight_layout(w_pad=1.6)
fig.savefig(os.path.join(ROOT, 'figures', 'fig2_lattice.pdf')); fig.savefig(os.path.join(ROOT, 'figures', 'fig2_lattice.png'), dpi=200)
# finite-size convergence of the leading-order prediction
for L in (16, 24, 32, 48, 64):
    s = d[d['L'] == L]
    print('L=%2d  max|data-pred|/peak:  pair %.4f   guest %.4f   (times V/1000: %.2f, %.2f)' % (
        L, np.abs(s['dN_pair_per_site'] - s['pred_pair']).max() / 0.72116, np.abs(s['dN_guest_per_site'] - s['pred_guest']).max() / 0.5883,
        np.abs(s['dN_pair_per_site'] - s['pred_pair']).max() / 0.72116 * L * L / 1000, np.abs(s['dN_guest_per_site'] - s['pred_guest']).max() / 0.5883 * L * L / 1000))
