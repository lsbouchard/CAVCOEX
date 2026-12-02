#!/usr/bin/env python3
"""Figure 1: particle-sized cavity in an open hard-sphere cell across freezing.

The exact finite-volume identities
    beta*W_mu = beta*mu - ln(Lambda^3 <N>_0 / V),      Delta N = Var_0(N)/<N>_0 - 1
are evaluated for a two-phase mixture of bulk fluid and bulk fcc crystal:
    q_s/q_f = exp{beta V [P_s(mu) - P_f(mu)]},
    <N>_0   = V (q_f rho_f + q_s rho_s),
    Var_0   = V (q_f rho_f S_f + q_s rho_s S_s) + q_f q_s V^2 (rho_s - rho_f)^2 .
Equation-of-state inputs (sigma = Lambda = 1):
  fluid    mKLM, Pieprzyk et al., PCCP 21, 6886 (2019), Eq. (4)
  crystal  Speedy, J. Phys.: Condens. Matter 10, 4387 (1998); its free-energy constant is
           fixed by requiring coexistence at beta*P = 11.5727 [Fernandez et al., PRL 108, 165701 (2012)]
This is a model evaluation, not a simulation.  Writes figures/fig1_cavity_across_freezing.pdf
and prints the numbers quoted in Sec. III.
"""
import numpy as np, os
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P_COEX = 11.5727
MKLM = {1: 4, 2: 6, 3: 2.3647684, 4: -0.8698551, 5: 1.1062803, 6: -1.1014221, 7: 0.66605866,
        8: -0.03633431, 10: -0.20965164, 14: 0.10555569, 22: -0.00872380}


def z_fluid(rho):
    x = (np.pi * rho / 6) / (1 - np.pi * rho / 6)
    return 1 + sum(c * x ** k for k, c in MKLM.items())


def aex_fluid(rho):                                   # excess Helmholtz free energy per particle / kT
    x = (np.pi * rho / 6) / (1 - np.pi * rho / 6)
    return sum(c * quad(lambda t: t ** (k - 1) / (1 + t), 0, x)[0] for k, c in MKLM.items())


def z_solid(rho):
    z = rho / np.sqrt(2.0)
    return 3 / (1 - z) - 0.5921 * (z - 0.7072) / (z - 0.601)


# tabulate both branches on fine density grids: beta*mu(rho), beta*P(rho)
rf_grid = np.linspace(0.80, 1.02, 441)
mu_f = np.array([np.log(r) + aex_fluid(r) + z_fluid(r) - 1 for r in rf_grid]); P_f = rf_grid * z_fluid(rf_grid)
rs_grid = np.linspace(0.96, 1.20, 481)
f_s = np.array([quad(lambda r: z_solid(r) / r, rs_grid[0], r)[0] for r in rs_grid])   # beta F/N up to a constant
mu_s0 = f_s + z_solid(rs_grid); P_s = rs_grid * z_solid(rs_grid)
rho_of_mu_f = CubicSpline(mu_f, rf_grid); P_of_mu_f = CubicSpline(mu_f, P_f)
rho_f_c = brentq(lambda r: r * z_fluid(r) - P_COEX, 0.9, 0.98)
rho_s_c = brentq(lambda r: r * z_solid(r) - P_COEX, 0.98, 1.10)
mu_c = float(np.log(rho_f_c) + aex_fluid(rho_f_c) + z_fluid(rho_f_c) - 1)
shift = mu_c - float(CubicSpline(rs_grid, mu_s0)(rho_s_c))          # fixes the crystal free-energy constant
mu_s = mu_s0 + shift
rho_of_mu_s = CubicSpline(mu_s, rs_grid); P_of_mu_s = CubicSpline(mu_s, P_s)
S_f = lambda mu: 1.0 / CubicSpline(rf_grid, P_f).derivative()(rho_of_mu_f(mu))
S_s = lambda mu: 1.0 / CubicSpline(rs_grid, P_s).derivative()(rho_of_mu_s(mu))


def state(mu, V):
    rf, rs = rho_of_mu_f(mu), rho_of_mu_s(mu)
    arg = np.clip(V * (P_of_mu_s(mu) - P_of_mu_f(mu)), -700, 700)
    qs = 1 / (1 + np.exp(-arg)); qf = 1 - qs
    mean = V * (qf * rf + qs * rs)
    var = V * (qf * rf * S_f(mu) + qs * rs * S_s(mu)) + qf * qs * (V * (rs - rf)) ** 2
    return dict(qs=qs, dN=var / mean - 1, W=mu - np.log(mean / V), Wf=mu - np.log(rf), Ws=mu - np.log(rs))


def main():
    drho = rho_s_c - rho_f_c; Sf, Ss = float(S_f(mu_c)), float(S_s(mu_c))
    print('model coexistence: rho_f=%.5f rho_s=%.5f beta*mu=%.4f  S_f(0)=%.4f S_s(0)=%.4f  ln(rho_s/rho_f)=%.4f' % (
        rho_f_c, rho_s_c, mu_c, Sf, Ss, np.log(rho_s_c / rho_f_c)))
    print('published densities 0.93943, 1.03729: ln ratio %.4f ; (drho/(rho_f+rho_s))^2 = %.5f ; V_min = %.0f' % (
        np.log(1.03729 / 0.93943), ((1.03729 - 0.93943) / (1.03729 + 0.93943)) ** 2,
        4 * 0.5 * (1.03729 + 0.93943) * (1 - 0.5 * (Sf + Ss)) / (1.03729 - 0.93943) ** 2))
    x = np.linspace(-0.06, 0.06, 2401)
    st = state(mu_c + x, 832.9392); dN = st['dN']; zc = x[:-1][np.sign(dN[:-1]) != np.sign(dN[1:])]   # cell of the earlier simulation attempts
    print('V=832.9 (not plotted): dN from %.2f to %+.2f ; positive for beta(mu-mu_c) in %s, i.e. crystal weight in %s' % (
        dN.min(), dN.max(), np.round(zc, 4), np.round([float(state(mu_c + t, 832.9392)['qs']) for t in zc], 2)))
    INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'; cols = {1000: '#2a78d6', 3000: '#eb6834', 10000: '#1baf7a'}
    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'mathtext.fontset': 'dejavusans'})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.05))
    for a in ax:
        a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
        for s in ('top', 'right'): a.spines[s].set_visible(False)
    ref = state(mu_c + x, 1e12); W0 = float(state(mu_c, 1e12)['Wf'])
    ax[0].plot(x, ref['Wf'] - W0, color=INK2, lw=1.0, ls=(0, (4, 3))); ax[0].plot(x, ref['Ws'] - W0, color=INK2, lw=1.0, ls=(0, (1, 2)))
    ax[0].text(0.032, 0.037, 'fluid branch', ha='right', va='bottom', color=INK2, fontsize=8)
    ax[0].text(-0.030, -0.137, 'crystal branch', ha='left', va='top', color=INK2, fontsize=8)
    for V, c in cols.items():
        st = state(mu_c + x, V); dN = st['dN']; i = int(np.argmax(dN))
        ax[0].plot(x, st['W'] - W0, color=c, lw=1.6); ax[1].plot(x, dN + 1, color=c, lw=1.6)
        zc = x[:-1][np.sign(dN[:-1]) != np.sign(dN[1:])]
        print('V=%6d: max dN=%+.2f ; dN=0 at beta(mu-mu_c)=%s ; q_s there=%s' % (
            V, dN[i], np.round(zc, 4), np.round([float(state(mu_c + t, V)['qs']) for t in zc], 3)))
        lab = r'$V=%s\,\sigma^3$' % {1000: '10^3', 3000: '3\\times10^3', 10000: '10^4'}[V]
        tx, ty = {1000: (0.026, 3.2), 3000: (0.016, 9.5), 10000: (0.010, 27.0)}[V]
        ax[1].annotate(lab, xy=(x[i] + (0.008 if V == 1000 else 0.0008), (dN[i] + 1) * (0.72 if V == 1000 else 0.97)), xytext=(tx, ty),
                       color=INK, fontsize=8, va='center', arrowprops=dict(arrowstyle='-', color=c, lw=1.3))
    ax[0].annotate('', xy=(0, -np.log(rho_s_c / rho_f_c)), xytext=(0, 0), arrowprops=dict(arrowstyle='<->', color=INK, lw=0.8))
    ax[0].text(0.004, -0.022, r'$\ln(\rho_s/\rho_f)$', color=INK, fontsize=8.5, va='center')
    ax[0].set_xlabel(r'$\beta(\mu-\mu_{\rm coex})$'); ax[0].set_ylabel(r'$\beta[W_\mu-W_\mu^{\rm fluid}(\mu_{\rm coex})]$')
    ax[0].set_title('(a)', loc='left', fontsize=9.5, color=INK)
    ax[1].axhspan(0.008, 1, color=INK2, alpha=0.10, lw=0); ax[1].axhline(1, color=INK2, lw=0.7)
    ax[1].text(-0.058, 0.52, r'$\Delta N<0$', color=INK2, fontsize=8.5, va='center'); ax[1].text(-0.058, 1.9, r'$\Delta N>0$', color=INK2, fontsize=8.5, va='center')
    ax[1].set_yscale('log'); ax[1].set_ylim(0.008, 60); ax[1].set_yticks([0.01, 0.1, 1, 10]); ax[1].set_yticklabels(['0.01', '0.1', '1', '10'])
    ax[1].set_xlabel(r'$\beta(\mu-\mu_{\rm coex})$'); ax[1].set_ylabel(r'${\rm Var}_0(N)/\langle N\rangle_0=\Delta N+1$')
    ax[1].set_title('(b)', loc='left', fontsize=9.5, color=INK)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig1_cavity_across_freezing.pdf')); fig.savefig(os.path.join(ROOT, 'figures', 'fig1_cavity_across_freezing.png'), dpi=200)


if __name__ == '__main__':
    main()
