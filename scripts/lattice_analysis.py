#!/usr/bin/env python3
"""Square-lattice gas at K = beta*eps/4 = 1/2: response to two local constraints.

Input: Wolff-cluster time series sampled at the coexistence field (zero Ising field)
for L = 16, 24, 32, 48, 64, twelve independent replicas each (data/lattice_raw/*.npz;
arrays L{L}_replica{r}_magnetization and _bond_sum).  The series are reweighted to
x = x_coex + h/V [Ferrenberg-Swendsen] and symmetrized with the exact spin-inversion
symmetry of the zero-field ensemble.  Errors: delete-one jackknife over replicas.

Constraints (position averaged over the lattice):
  pair    two nearest-neighbour sites required to be empty
  guest   one permanently occupied site (a pinned particle identical to the hosts)
Writes data/lattice_response.csv and prints the numbers quoted in the manuscript.
"""
import numpy as np, sys, os
from scipy.special import ellipk

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
K = 0.5
m0 = (1 - np.sinh(2 * K) ** -4) ** 0.125                      # Yang
kk = 2 * np.sinh(2 * K) / np.cosh(2 * K) ** 2                  # Onsager energy
c1 = (1 / np.tanh(2 * K)) * (1 + (2 / np.pi) * (2 * np.tanh(2 * K) ** 2 - 1) * ellipk(kk ** 2)) / 2
rho_g, rho_l = (1 - m0) / 2, (1 + m0) / 2
p_g, p_l = (1 + 2 * m0 + c1) / 4, (1 - 2 * m0 + c1) / 4       # empty nearest-neighbour pair
a_pair = np.log(p_g / p_l)                                     # beta (W_liquid - W_gas), pair cavity
a_guest = np.log(rho_g / rho_l)                                # same contrast for the pinned particle
logistic = lambda t: 1 / (1 + np.exp(-t))
profile = lambda h, a: m0 * (logistic(m0 * h - a) - logistic(m0 * h))


def load():
    data = {}
    for f in ('lattice_gas_phase_switch_trajectories.npz', 'lattice_gas_additional_replicas.npz'):
        d = np.load(os.path.join(ROOT, 'data', 'lattice_raw', f))
        for key in d.files:
            if key.endswith('_magnetization'):
                L, r = key.split('_')[0][1:], key.split('_')[1]
                data.setdefault(int(L), []).append((d[key].astype(float), d[f'L{L}_{r}_bond_sum'].astype(float)))
    return data


def estimates(M, B, V, h):
    """Reweighted, spin-inversion-symmetrized estimates at field offset h."""
    out = np.zeros(5)
    # moments accumulate over the sample and its spin-inverted image
    sw = sN = sN2 = sc = sNc = 0.0
    for sgn in (1.0, -1.0):
        Ms = sgn * M; w = np.exp(h * Ms / (2 * V)); N = (Ms + V) / 2
        chi = (2 * V - 4 * Ms + B) / (8 * V)                   # fraction of bonds with both sites empty
        sw += w.sum(); sN += (w * N).sum(); sN2 += (w * N * N).sum(); sc += (w * chi).sum(); sNc += (w * N * chi).sum()
    return np.array([sw, sN, sN2, sc, sNc])


def observables(S, V, h):
    sw, sN, sN2, sc, sNc = S
    n = sN / sw; var = sN2 / sw - n * n
    dN_pair = sNc / sc - n; W_pair = -np.log(sc / sw)
    dN_guest = var / n - 1; W_guest = h / V - np.log(n / V)   # beta W + const (x_coex dropped)
    return np.array([n / V, var / V, dN_pair / V, W_pair, dN_guest / V, W_guest])


def main():
    data = load(); hs = np.round(np.arange(-8, 10.001, 0.25), 3); rows = []
    print('exact inputs: m0=%.5f c1=%.5f p_gas=%.5f p_liq=%.5f a_pair=%.4f a_guest=%.4f' % (m0, c1, p_g, p_l, a_pair, a_guest))
    for L in sorted(data):
        V = L * L; reps = data[L]
        for h in hs:
            S = np.array([estimates(M, B, V, h) for M, B in reps])
            full = observables(S.sum(0), V, h)
            jk = np.array([observables(S.sum(0) - S[i], V, h) for i in range(len(reps))])
            se = np.sqrt((len(reps) - 1) / len(reps) * ((jk - jk.mean(0)) ** 2).sum(0))
            rows.append([L, h, *full, *se, profile(h, a_pair), profile(h, a_guest)])
    rows = np.array(rows)
    hdr = ('L,h,density,var_per_site,dN_pair_per_site,betaW_pair,dN_guest_per_site,betaW_guest_rel,'
           'se_density,se_var,se_dN_pair,se_betaW_pair,se_dN_guest,se_betaW_guest,pred_pair,pred_guest')
    np.savetxt(os.path.join(ROOT, 'data', 'lattice_response.csv'), rows, delimiter=',', header=hdr, comments='', fmt='%.10g')
    sel = lambda L, h: rows[(rows[:, 0] == L) & (np.abs(rows[:, 1] - h) < 1e-9)][0]
    for L in (16, 32, 64):
        r = sel(L, 0.0); V = L * L
        print('L=%d h=0: dN_pair=%.2f(%.2f) [two-state %.2f]   dN_guest=%.2f(%.2f) [two-state %.2f]' % (
            L, r[4] * V, r[10] * V, profile(0, a_pair) * V, r[6] * V, r[12] * V, profile(0, a_guest) * V))
    r64 = rows[rows[:, 0] == 64]
    for nm, col, a in (('pair', 4, a_pair), ('guest', 6, a_guest)):
        dev = np.abs(r64[:, col] - profile(r64[:, 1], a)); i = np.argmax(np.abs(r64[:, col]))
        print('L=64 %s: extremum %.5f at h=%.2f (prediction %.5f at h=%.3f); max |data-prediction| = %.5f; area = %.4f (prediction on window %.4f, full line %.4f)' % (
            nm, r64[i, col], r64[i, 1], -m0 * np.tanh(a / 4), a / (2 * m0), dev.max(),
            np.trapezoid(r64[:, col], r64[:, 1]), np.trapezoid(profile(r64[:, 1], a), r64[:, 1]), -a))
    r = sel(64, 0.0)
    print('L=64 liquid probability with pair cavity at h=0 (two-state): %.5f ; mean populations gas/liquid: %.1f / %.1f' % (
        1 / (1 + np.exp(a_pair)), rho_g * 4096, rho_l * 4096))


if __name__ == '__main__':
    main()
