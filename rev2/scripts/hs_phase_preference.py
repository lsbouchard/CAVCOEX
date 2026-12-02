#!/usr/bin/env python3
"""Figure 3 and the hard-sphere numbers quoted in Sec. V and Appendix C.

Reads the void-probability histograms written by hs_void_mc.py (data/void_*.npz) and
combines them into p_f(R), p_s(R) and a(R) = ln[p_f(R)/p_s(R)] at fluid-solid coexistence.

Fluid.    p_f(R) is sampled at fixed N.  The bulk (grand-canonical) value differs by
          ln p_bulk - ln p_N = delta_f(R)/N,  delta_f = (S/2) rho^2 [(w')^2 - w''],
          w = -ln p, primes = density derivatives [Siepmann, McDonald and Frenkel (1992)
          for R = sigma].  delta_f is evaluated with the scaled-particle form of w(R, rho),
          rescaled so that it equals the exact thermodynamic value at R = sigma.
          Close to R = sigma, ln p_f is represented by a cubic in (R - sigma) constrained
          to the exact value ln(rho_f/zeta) and the exact slope -4 pi sigma^2 rho_f g_f(sigma+).
Crystal.  p_s(R) = p_0(R) + c * [P_1(R) - p_0(R)], where p_0 is sampled in a crystal without
          vacancies (extrapolated linearly in 1/N when several sizes are available), P_1
          in a cell with one vacancy, and c is the mean number of vacancies per cell,
          fixed by the exact value p_s(sigma) = rho_s/zeta.  Close to sigma the vacancy
          term is represented by a cubic with the exact slope.
Errors.   Stratified delete-batch and delete-run jackknives refit the complete curves;
          representation sensitivity is computed separately.

Writes figures/fig3_phase_preference.pdf, data/hs_phase_preference.csv and
generated/hs_numbers.tex.
"""
import glob, os, sys
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
D = lambda *a: os.path.join(ROOT, *a)

# ---------------------------------------------------------------- state point
BETA_P = 11.5727                       # Fernandez et al., PRL 108, 165701 (2012)
RHO_S = 1.0 / 0.96405                  # same reference
MKLM = {1: 4, 2: 6, 3: 2.3647684, 4: -0.8698551, 5: 1.1062803, 6: -1.1014221, 7: 0.66605866,
        8: -0.03633431, 10: -0.20965164, 14: 0.10555569, 22: -0.00872380}   # Pieprzyk et al. (2019), Eq. (4)


def z_fluid(rho):
    x = (np.pi * rho / 6) / (1 - np.pi * rho / 6)
    return 1 + sum(c * x ** k for k, c in MKLM.items())


def mu_fluid(rho):                     # beta*mu with Lambda = sigma = 1
    x = (np.pi * rho / 6) / (1 - np.pi * rho / 6)
    aex = sum(c * quad(lambda t: t ** (k - 1) / (1 + t), 0, x)[0] for k, c in MKLM.items())
    return np.log(rho) + aex + z_fluid(rho) - 1


RHO_F = brentq(lambda r: r * z_fluid(r) - BETA_P, 0.9, 0.98)
LNZ = float(mu_fluid(RHO_F))                                   # ln(activity) at coexistence
SLOPE = lambda rho: -4 * np.pi * (BETA_P / rho - 1) / (2 * np.pi / 3)   # d ln p / dR at R = sigma
SF, SS = SLOPE(RHO_F), SLOPE(RHO_S)
LNPF1, LNPS1 = np.log(RHO_F) - LNZ, np.log(RHO_S) - LNZ        # exact ln p at R = sigma
A_HALF = np.log((1 - RHO_F * np.pi / 6) / (1 - RHO_S * np.pi / 6))
A_ONE = np.log(RHO_F / RHO_S)
FIT_LO, FIT_HI, JOIN = 0.88, 0.99, 0.955                       # fit window and switch-over radius


def spt_work(R, rho):
    """Scaled-particle cavity work for centres excluded from a ball of radius R >= 1/2."""
    e = np.pi * rho / 6; x = 2 * R - 1
    return (-np.log(1 - e) + 3 * e / (1 - e) * x + (3 * e / (1 - e) + 4.5 * e ** 2 / (1 - e) ** 2) * x ** 2
            + e * (1 + e + e * e) / (1 - e) ** 3 * x ** 3)


def fluid_ensemble_coefficient(R):
    """delta_f(R): ln p_bulk(R) - ln p_N(R) = delta_f(R)/N for the fluid at RHO_F."""
    h = 1e-4
    dP = lambda r: ((r + h) * z_fluid(r + h) - (r - h) * z_fluid(r - h)) / (2 * h)
    S = 1 / dP(RHO_F); dlnS = -RHO_F * (dP(RHO_F + 1e-3) - dP(RHO_F - 1e-3)) / 2e-3 / dP(RHO_F)
    exact_at_sigma = 0.5 * ((1 / S - 1) + dlnS)
    def spt(Rv):
        w1 = (spt_work(Rv, RHO_F + h) - spt_work(Rv, RHO_F - h)) / (2 * h)
        w2 = (spt_work(Rv, RHO_F + h) - 2 * spt_work(Rv, RHO_F) + spt_work(Rv, RHO_F - h)) / h ** 2
        return 0.5 * S * RHO_F ** 2 * (w1 ** 2 - w2)
    kappa = exact_at_sigma / spt(1.0)
    return np.where(R >= 0.5, kappa * spt(np.maximum(R, 0.5)), 0.0), exact_at_sigma, kappa, S


def by_size(runs):
    out = {}
    for r in runs:
        out.setdefault(r['N'], []).append(r)
    return out


def load(pattern):
    runs = []
    for f in sorted(glob.glob(D('data', pattern))):
        d = np.load(f)
        runs.append(dict(file=os.path.basename(f), blocks=d['blocks'], R=d['edges'], N=int(d['N']), L=float(d['L']),
                         rho=float(d['rho']), nsite=int(d['nsite'])))
    return runs


def pooled(runs):
    b = np.vstack([r['blocks'] for r in runs]); return b.mean(0), b.std(0, ddof=1) / np.sqrt(len(b))


def anchored_fit(R, y, w, slope, value=None, lo=None, hi=None, order=3):
    """Polynomial for ln y in x = R - 1 with given slope at x = 0 and (optionally) given value.
    Returns (value at x=0, second derivative, third derivative)."""
    lo = FIT_LO if lo is None else lo; hi = FIT_HI if hi is None else hi
    m = (R >= lo) & (R <= hi) & (y > 0); x = R[m] - 1
    cols = [x ** 2 / 2] + ([x ** 3 / 6] if order == 3 else [])
    if value is None:
        A = np.c_[tuple([np.ones_like(x)] + cols)]; b = np.log(y[m]) - slope * x
        c = np.linalg.lstsq(A * w[m][:, None], b * w[m], rcond=None)[0]
        return c[0], c[1], (c[2] if order == 3 else 0.0)
    A = np.c_[tuple(cols)]; b = np.log(y[m]) - value - slope * x
    c = np.linalg.lstsq(A * w[m][:, None], b * w[m], rcond=None)[0]
    return value, c[0], (c[1] if order == 3 else 0.0)


cubic = lambda c, slope, R: c[0] + slope * (R - 1) + c[1] * (R - 1) ** 2 / 2 + c[2] * (R - 1) ** 3 / 6


def crystal(perfect, vac_runs, R, bulk=None):
    """ln p_s(R) and by-products.  perfect: p_0 in the cell of the vacancy runs; bulk: p_0 extrapolated in 1/N."""
    bulk = perfect if bulk is None else bulk
    P1 = np.vstack([r['blocks'] for r in vac_runs]).mean(0)
    ex = np.clip(P1 - perfect, 1e-300, None)                   # extra empty-ball probability of one vacancy
    w = np.sqrt(np.clip(ex, 1e-12, None) / ex.max())           # weights ~ sqrt(counts)
    cf = anchored_fit(R, ex, w, SS)
    c = np.exp(LNPS1 - cf[0])                                  # vacancies per cell reproducing rho_s/zeta
    direct = np.log(np.clip(bulk + c * ex, 1e-300, None))
    near = LNPS1 + SS * (R - 1) + cf[1] * (R - 1) ** 2 / 2 + cf[2] * (R - 1) ** 3 / 6
    lnps = np.where(R <= JOIN, direct, near)
    return lnps, c, cf, ex


def main():
    fl_small = [r for r in load('void_fluid_N256_seed*.npz') if abs(r['rho'] - RHO_F) < 2e-5]
    fl = load('void_fluid_N500_seed*.npz') or fl_small or load('void_fluid_N256_seed*.npz')
    fl_extra = fl_small + load('void_fluid_N864_seed*.npz')
    so = load('void_solid_N256_seed*.npz'); so_big = load('void_solid_N500_seed*.npz'); so_huge = load('void_solid_N864_seed*.npz')
    va = load('void_vacancy_N255_seed*.npz'); va_big = load('void_vacancy_N499_seed*.npz')
    R = fl[0]['R']; k = lambda r: int(round((r - R[0]) / (R[1] - R[0])))
    print('state point: beta P = %.4f  rho_f = %.6f  rho_s = %.6f  ln zeta = %.4f' % (BETA_P, RHO_F, RHO_S, LNZ))
    print('exact: a(sigma/2) = %.4f  a(sigma) = %.4f  slopes dlnp/dR: fluid %.2f crystal %.2f  da/dR = %.3f' % (
        A_HALF, A_ONE, SF, SS, SF - SS))
    print('runs: fluid', [r['file'] for r in fl], '\n      crystal', [r['file'] for r in so + so_big],
          '\n      vacancy', [r['file'] for r in va + va_big])

    # ---------------- fluid (each size corrected to the bulk limit, then combined)
    delta_f, delta_sigma, kappa, S_f = fluid_ensemble_coefficient(R)
    print('fluid ensemble correction: delta_f(sigma) = %.2f (exact), SPT rescaled by %.3f, S_f = %.4f ; delta_f at R=0.8, 0.9, 0.95: %.2f %.2f %.2f' % (
        delta_sigma, kappa, S_f, delta_f[k(.8)], delta_f[k(.9)], delta_f[k(.95)]))
    groups = by_size(fl + ([] if fl is fl_small else fl_extra)); lnp_g, var_g = [], []
    for Ng, runs in sorted(groups.items()):
        pg, sg = pooled(runs); ok = pg > 0
        lnp_g.append(np.where(ok, np.log(np.clip(pg, 1e-300, None)) + delta_f / Ng, np.nan)); var_g.append(np.where(ok, (sg / np.clip(pg, 1e-300, None)) ** 2, np.inf))
        print('fluid N=%d: %d run(s); direct p(sigma) = %.2e +- %.1e ; expected at this N: %.2e ; p(sigma/2) = %.5f(%d) exact %.5f' % (
            Ng, len(runs), pg[k(1)], sg[k(1)], np.exp(LNPF1 - delta_sigma / Ng), pg[k(.5)], round(sg[k(.5)] * 1e5), 1 - runs[0]['rho'] * np.pi / 6))
    lnp_g = np.array(lnp_g); var_g = np.array(var_g); wgt = np.where(np.isfinite(lnp_g), 1 / np.clip(var_g, 1e-12, None), 0.0)
    lnpf_mc = np.nansum(np.where(wgt > 0, lnp_g, 0) * wgt, axis=0) / np.clip(wgt.sum(0), 1e-300, None)
    err_mc = 1 / np.sqrt(np.clip(wgt.sum(0), 1e-300, None))
    if len(groups) > 1:
        Ns = sorted(groups); ref = Ns.index(max(Ns, key=lambda n: len(groups[n]) * (n == 500) + 1e-3 * n))
        for i, Ng in enumerate(Ns):
            if i != ref:
                print('fluid, corrected ln p (N=%d minus N=%d):' % (Ng, Ns[ref]), ['R=%.2f: %+.4f(%.4f)' % (r, lnp_g[i][k(r)] - lnp_g[ref][k(r)], np.sqrt(var_g[i][k(r)] + var_g[ref][k(r)])) for r in (0.6, 0.7, 0.8, 0.9, 0.95)])
    pf = np.exp(lnpf_mc); sf = pf * err_mc
    cf_f = anchored_fit(R, pf, 1 / np.clip(err_mc, 1e-3, None) / 1e3, SF, LNPF1)
    lnpf = np.where(R <= JOIN, lnpf_mc, cubic(cf_f, SF, R))
    main_N = max(groups, key=lambda n: len(groups[n])); pmain, smain = pooled(groups[main_N])
    alln = sum(len(v) for v in groups.values())
    # direct check at R = sigma: combine sizes after removing the known finite-N factor
    num = sum(pooled(v)[0][k(1)] * np.exp(delta_sigma / n) / (pooled(v)[1][k(1)] * np.exp(delta_sigma / n)) ** 2 for n, v in groups.items() if pooled(v)[1][k(1)] > 0)
    den = sum(1 / (pooled(v)[1][k(1)] * np.exp(delta_sigma / n)) ** 2 for n, v in groups.items() if pooled(v)[1][k(1)] > 0)
    pf_direct, pf_direct_se = num / den, 1 / np.sqrt(den)
    print('fluid: direct p(sigma), all sizes corrected to bulk = %.2e +- %.1e ; exact rho_f/zeta = %.3e' % (pf_direct, pf_direct_se, np.exp(LNPF1)))
    print('fluid: mismatch between direct sampling and anchored cubic at the switch-over radius: %+.3f (+-%.3f)' % (
        lnpf_mc[k(JOIN)] - cubic(cf_f, SF, R[k(JOIN)]), err_mc[k(JOIN)]))

    # ---------------- crystal
    pp, sp = pooled(so)                                         # N = 256, same cell as the vacancy runs
    sizes = by_size(so + so_big + so_huge); p0 = pp.copy(); s0 = sp.copy(); slope_N = np.zeros_like(R)
    if len(sizes) > 1:                                           # extrapolate ln p_0 linearly in 1/N
        Ns = np.array(sorted(sizes)); P = np.array([pooled(sizes[n])[0] for n in Ns]); E = np.array([pooled(sizes[n])[1] for n in Ns])
        probes = np.array([sum(float(np.load(D('data', r['file']))['probes_per_block']) * len(r['blocks']) for r in sizes[n]) for n in Ns])
        for i in range(len(R)):
            if R[i] < 0.5 or np.any(P[:, i] * probes < 400):     # too few events: keep the N = 256 value
                continue
            y = np.log(P[:, i]); w = P[:, i] / E[:, i]; A = np.c_[np.ones(len(Ns)), 1 / Ns]
            cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None])); co = cov @ (A * w[:, None]).T @ (y * w)
            p0[i] = np.exp(co[0]); s0[i] = p0[i] * np.sqrt(cov[0, 0]); slope_N[i] = co[1]
        print('crystal without vacancies, sizes', list(Ns), ': d ln p_0 / d(1/N) at R=0.6, 0.7, 0.75, 0.8 =',
              ['%.1f' % slope_N[k(r)] for r in (0.6, 0.7, 0.75, 0.8)], '; ln p_0(bulk) - ln p_0(N=256):', ['%+.4f' % np.log(p0[k(r)] / pp[k(r)]) for r in (0.6, 0.7, 0.75, 0.8)])
    lnps, c, cf_s, ex = crystal(pp, va, R, p0)
    V = va[0]['L'] ** 3; nsite = va[0]['nsite']
    frac_perf = np.clip(p0 / np.exp(lnps), 0, 1)
    xv = c / nsite
    print('crystal: p_perfect(sigma/2) = %.5f exact %.5f' % (pp[k(.5)], 1 - so[0]['rho'] * np.pi / 6))
    print('Fitted vacancy-site excess at sigma = %.3e; inferred vacancy fraction = %.3g' % (np.exp(cf_s[0]),xv))
    for r in va:
        b = r['blocks']; print('   %s  P1(sigma) = %.3e +- %.1e (blocks)' % (r['file'], b.mean(0)[k(1)], b.std(0, ddof=1)[k(1)] / np.sqrt(len(b))))
    print('vacancy branch: local slope of ln(excess) on [0.98,1.00] = %.1f (exact at sigma %.1f)' % (
        (np.log(ex[k(1)]) - np.log(ex[k(.98)])) / 0.02, SS))

    # ---------------- contrast
    a = lnpf - lnps
    m = (R >= 0.5) & (R <= 1.0 + 1e-9)
    im = np.argmax(np.where(m, a, -9)); amax, ramax = a[im], R[im]
    # Refit the entire curve for each deletion. The same deletion mask is used
    # at every radius; in particular, near-endpoint fluid uncertainty is retained.
    from hs_curve_uncertainty import reanalyze
    from types import SimpleNamespace
    h=SimpleNamespace(**globals())
    obs,se,alt=reanalyze(h,groups,sizes,va,va_big,D('data','hs_curve_uncertainty.json'))
    nr=len(R); rstar=obs[-2]; amax_se,_,rstar_se,xv_se=se[-4:]
    assert np.allclose(obs[:nr][m],lnpf[m],rtol=1e-9,atol=1e-9)
    assert np.allclose(obs[nr:2*nr][m],lnps[m],rtol=1e-9,atol=1e-9)
    err_f,err_s,ea,raw_se=se[:nr],se[nr:2*nr],se[2*nr:3*nr],se[3*nr:4*nr]
    raw_check=obs[3*nr:4*nr]
    peak_range=[min(v['maximum'] for v in alt.values()),max(v['maximum'] for v in alt.values())]
    root_range=[min(v['fitted_root'] for v in alt.values()),max(v['fitted_root'] for v in alt.values())]
    print('Selected sensitivity variants (not confidence intervals): grid peak range',peak_range,' fitted-root range',root_range)
    print('Unsmoothed, endpoint-normalized histogram check at .99: contrast = %.4f, sampling SE = %.4f' % (raw_check[k(.99)],raw_se[k(.99)]))
    drho, rbar = RHO_S - RHO_F, (RHO_S + RHO_F) / 2
    print('a(R): maximum %.2f +- %.2f at R = %.3f ; p_f/p_s = %.0f ; crystal weight at equal odds %.3f ; peak response %.1f %% of N' % (
        amax, amax_se, ramax, np.exp(amax), 1 / (1 + np.exp(amax)), 100 * drho * np.tanh(amax / 4) / rbar))
    print('a(R): sign change at R* = %.4f +- %.4f  (linear estimate %.4f)' % (rstar, rstar_se, 1 + A_ONE / (SS - SF)))
    for r in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        print('   R=%.2f  d=%.2f  ln p_f=%8.3f  ln p_s=%8.3f  a=%+.3f +- %.3f  vacancy share of p_s=%.2f' % (
            r, 2 * r - 1, lnpf[k(r)], lnps[k(r)], a[k(r)], ea[k(r)], 1 - frac_perf[k(r)]))

    # ---------------- finite-size check of the vacancy term
    if va_big and so_big:
        q, _ = pooled(so_big); P1b, s1b = pooled(va_big); Vb = va_big[0]['L'] ** 3
        P1, s1 = pooled(va)
        print('finite size, volume available at one vacancy v_x(R)=V[P1-p_perfect]:',
              ['R=%.2f: N=255 %.3e(%.0e)  N=499 %.3e(%.0e)' % (r, (P1[k(r)] - pp[k(r)]) * V, s1[k(r)] * V, (P1b[k(r)] - q[k(r)]) * Vb, s1b[k(r)] * Vb) for r in (0.9, 0.95, 1.0)])

    xv_big = xv_big_se = float('nan')
    if va_big and so_big:
        qb, _ = pooled(so_big); P1b, s1b = pooled(va_big)
        xv_big = np.exp(LNPS1) / ((P1b[k(1)] - qb[k(1)]) * va_big[0]['nsite']); xv_big_se = xv_big * s1b[k(1)] / (P1b[k(1)] - qb[k(1)])
        print('vacancy fraction from the %d-site cell: %.2e +- %.1e' % (va_big[0]['nsite'], xv_big, xv_big_se))

    # ---------------- outputs
    os.makedirs(D('generated'), exist_ok=True)
    with open(D('generated', 'hs_numbers.tex'), 'w') as fh:
        fh.write('%% written by scripts/hs_phase_preference.py; do not edit by hand\n')
        for name, fmt, value in (
                ('HSpeakNominal','%.3f',amax), ('HSpeakSamplingSE','%.3f',amax_se),
                ('HSrootNominal','%.5f',rstar), ('HSrootSamplingSE','%.5f',rstar_se),
                ('HSpeakSensitivityLow','%.2f',peak_range[0]),('HSpeakSensitivityHigh','%.2f',peak_range[1]),
                ('HSrootSensitivityLow','%.4f',root_range[0]),('HSrootSensitivityHigh','%.4f',root_range[1]),
                ('HSrawContrast','%.3f',raw_check[k(.99)]),('HSrawSE','%.3f',raw_se[k(.99)])):
            fh.write('\\newcommand{\\%s}{%s}\n' % (name,fmt % value))
        fh.write('\\newcommand{\\HSamax}{%.1f}\n\\newcommand{\\HSamaxerr}{%.3f}\n\\newcommand{\\HSRmax}{%.2f}\n' % (amax, amax_se, ramax))
        fh.write('\\newcommand{\\HSmaxratio}{%.0f}\n\\newcommand{\\HSRstar}{%.2f}\n\\newcommand{\\HSRstarfine}{%.3f}\n\\newcommand{\\HSRstarerr}{%.5f}\n' % (
            5 * round(np.exp(amax) / 5), rstar, rstar, rstar_se))
        e = int(np.floor(np.log10(xv)))
        fh.write('\\newcommand{\\HSxv}{%.1f(%d)\\times10^{%d}}\n' % (xv / 10 ** e, int(round(xv_se / 10 ** e * 10)) if xv_se == xv_se else 0, e))
        fh.write('\\newcommand{\\HSxvbig}{%.1f(%d)\\times10^{-4}}\n' % (xv_big * 1e4, int(round(xv_big_se * 1e5))))
        fh.write('\\newcommand{\\HSqs}{%.3f}\n\\newcommand{\\HSpercent}{%.0f}\n' % (1 / (1 + np.exp(amax)), 100 * drho * np.tanh(amax / 4) / rbar))
        fh.write('\\newcommand{\\HSvx}{%.1f\\times10^{-4}}\n\\newcommand{\\HSlnz}{%.3f}\n\\newcommand{\\HSrhof}{%.4f}\n' % (np.exp(cf_s[0]) * V * 1e4, LNZ, RHO_F))
        tot = lambda runs: sum(r['blocks'].shape[0] * float(np.load(D('data', r['file']))['probes_per_block']) for r in runs)
        sci = lambda v: ('%.1f\\times10^{%d}' % (v / 10 ** int(np.floor(np.log10(v))), int(np.floor(np.log10(v)))))
        fh.write('\\newcommand{\\HSprobesfluid}{%s}\n\\newcommand{\\HSprobessolid}{%s}\n\\newcommand{\\HSprobesvac}{%s}\n' % (sci(tot([r for v in groups.values() for r in v])), sci(tot(so + so_big + so_huge)), sci(tot(va + va_big))))
        pall, sall = pooled([r for v in groups.values() for r in v]); psol, ssol = pooled(so + so_big + so_huge)
        fh.write('\\newcommand{\\HSphalffluid}{%.6f(%d)}\n\\newcommand{\\HSphalfsolid}{%.6f(%d)}\n' % (pall[k(.5)], round(sall[k(.5)] * 1e6), psol[k(.5)], round(ssol[k(.5)] * 1e6)))
        fh.write('\\newcommand{\\HSphalffluidexact}{%.6f}\n\\newcommand{\\HSphalfsolidexact}{%.6f}\n' % (1 - fl[0]['rho'] * np.pi / 6, 1 - so[0]['rho'] * np.pi / 6))
        fh.write('\\newcommand{\\HSpfdirect}{%.1f(%.1f)\\times10^{-8}}\n\\newcommand{\\HSpfexact}{%.2f\\times10^{-8}}\n' % (pf_direct * 1e8, pf_direct_se * 1e8, np.exp(LNPF1) * 1e8))
        fh.write('\\newcommand{\\HSdeltasigma}{%.1f}\n\\newcommand{\\HSkappa}{%.2f}\n' % (delta_sigma, kappa))
        fh.write('\\newcommand{\\HSshareA}{%.0f}\n\\newcommand{\\HSshareB}{%.0f}\n\\newcommand{\\HSshareC}{%.0f}\n' % tuple(100 * (1 - frac_perf[k(r)]) for r in (0.70, 0.75, 0.80)))
        fh.write('\\newcommand{\\HSRstarwitherr}{%.3f(%d)}\n\\newcommand{\\HSamaxwitherr}{%.2f(%d)}\n\\newcommand{\\HSnvacruns}{%d}\n' % (rstar, max(1, round(rstar_se * 1e3)) if rstar_se == rstar_se else 0, amax, max(1, round(amax_se * 100)), len(va)))
    # Missing defect-free hits are not vanishingly small measured probabilities.
    lv0=np.full_like(pp,np.nan);np.log(pp,where=pp>0,out=lv0)
    raw_mask=(R>=.95)&(R<=1+1e-9)
    np.savetxt(D('data','hs_phase_preference.csv'),np.c_[R[m],lnpf[m],err_f[m],lv0[m],lnps[m],err_s[m],a[m],ea[m],
               np.where(raw_mask,raw_check,np.nan)[m],np.where(raw_mask,raw_se,np.nan)[m]],
               delimiter=',',header='R_over_sigma,ln_p_fluid,se_fluid,ln_p_crystal_without_vacancies,ln_p_crystal,se_crystal,a,se_a,histogram_ratio_a,histogram_ratio_SE',comments='',fmt='%.10g')

    INK, INK2, GRID, B, O, G = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#eb6834', '#1baf7a'
    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'mathtext.fontset': 'dejavusans'})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.25))
    for q in ax:
        q.grid(True, color=GRID, lw=0.6); q.set_axisbelow(True)
        for s_ in ('top', 'right'): q.spines[s_].set_visible(False)
    ax[0].plot(R[m], -lnpf[m], color=B, lw=1.6)
    mp = m & (pp > 3e-7); ax[0].plot(R[mp], -np.log(pp[mp]), color=O, lw=1.6, ls=(0, (4, 2)))
    mv = m & (R >= 0.70); ax[0].plot(R[mv], -lnps[mv], color=G, lw=1.6)
    ax[0].plot([1,1], [-LNPF1,-LNPS1], 'o', ms=4.5, color=INK, zorder=5)
    ax[0].annotate('fluid', xy=(0.85, -lnpf[k(.85)]), xytext=(0.90, 6.3), color=INK, fontsize=8.5, va='center', arrowprops=dict(arrowstyle='-', color=B, lw=1.2))
    ax[0].annotate('reference crystal', xy=(0.822, -np.log(pp[k(.822)]) if pp[k(.822)] > 0 else 14.0), xytext=(0.755, 15.4), color=INK, fontsize=8.5, ha='right', va='center', arrowprops=dict(arrowstyle='-', color=O, lw=1.2))
    ax[0].annotate('crystal', xy=(0.87, -lnps[k(.87)]), xytext=(0.74, 11.9), color=INK, fontsize=8.5, ha='right', va='center', arrowprops=dict(arrowstyle='-', color=G, lw=1.2))
    ax[0].set_xlim(0.5, 1.02); ax[0].set_ylim(0, 18.5); ax[0].set_xlabel(r'cavity radius $R/\sigma$'); ax[0].set_ylabel(r'$\beta W=-\ln p(R)$')
    ax[0].set_title('(a)', loc='left', fontsize=9.5, color=INK, pad=30)
    ax[1].fill_between(R[m], (a - ea)[m], (a + ea)[m], color=B, alpha=0.2, lw=0); ax[1].plot(R[m], a[m], color=B, lw=1.6)
    ax[1].axhline(0, color=INK2, lw=0.7); ax[1].plot([0.5, 1.0], [A_HALF, A_ONE], 'o', ms=4.5, color=INK, zorder=5, clip_on=False)
    ax[1].text(0.752, 0.9, 'fluid favored', color=INK2, fontsize=8.5); ax[1].text(0.52, -0.40, 'crystal favored', color=INK2, fontsize=8.5)
    ins = ax[1].inset_axes([0.092, 0.605, 0.335, 0.35]); mi = (R >= 0.95) & (R <= 1.0 + 1e-9)
    ins.fill_between(R[mi], (a - ea)[mi], (a + ea)[mi], color=B, alpha=0.2, lw=0); ins.plot(R[mi], a[mi], color=B, lw=1.6)
    xt = np.array([0.975, 1.0]); ins.plot(xt, A_ONE + (SF - SS) * (xt - 1), color=INK, lw=0.9, ls=(0, (3, 2)))
    idx=[k(x) for x in (.97,.98,.985,.99,.995)]
    ins.errorbar(R[idx],raw_check[idx],yerr=raw_se[idx],fmt='o',mfc='white',mec=O,mew=.7,ecolor=O,
                 elinewidth=.7,capsize=1.4,ms=2.6,zorder=4)
    ins.axhline(0, color=INK2, lw=0.7); ins.plot([1.0], [A_ONE], 'o', ms=4, color=INK, zorder=5)
    ins.annotate(r'$R_*$', xy=(rstar, 0), xytext=(0.99, 0.42), fontsize=8, color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.7))
    ins.set_xlim(0.95, 1.003); ins.set_ylim(-0.16, 0.72); ins.set_xticks([0.96, 0.98, 1.0]); ins.set_yticks([0, 0.5]); ins.tick_params(labelsize=7, colors=INK2, length=2)
    for s_ in ('top', 'right'): ins.spines[s_].set_visible(False)
    ax[1].set_xlim(0.5, 1.02); ax[1].set_ylim(-0.6, 1.16 * amax); ax[1].set_xlabel(r'cavity radius $R/\sigma$'); ax[1].set_ylabel(r'$a(R)=\ln[p_f(R)/p_s(R)]$')
    t = ax[1].secondary_xaxis('top', functions=(lambda r: 2 * r - 1, lambda d: (d + 1) / 2)); t.set_xlabel(r'guest diameter $d/\sigma$', fontsize=8.5, color=INK2); t.tick_params(colors=INK2, labelsize=8)
    ax[1].set_title('(b)', loc='left', fontsize=9.5, color=INK, pad=30)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(D('figures', 'fig3_phase_preference.pdf')); fig.savefig(D('figures', 'fig3_phase_preference.png'), dpi=200)


if __name__ == '__main__':
    main()
