"""Numbers for the supplement not printed elsewhere: total-GDP decomposition, PGV-repair plausibility, protocol rows."""
import os
import numpy as np, pandas as pd, statsmodels.api as sm
import V5_PIPELINE as V
E, T, Y, M1, M2, HZ = V.E, V.T, V.Y, V.M1, V.M2, V.HZ
LOG = []


def out(s=''):
    print(s); LOG.append(s)


def cl(d, y, xs):
    return E.ols_cluster(d, y, xs)


def decomp(d, t, hz):
    a1, a2 = cl(d, M1, [t] + hz), cl(d, M2, [t] + hz)
    o, tot = cl(d, Y, [t, M1, M2] + hz), cl(d, Y, [t] + hz)
    r = dict(a1=a1.params[t], a2=a2.params[t], b1=o.params[M1], b2=o.params[M2], b2_p=o.pvalues[M2],
             th=o.params[t], tau=tot.params[t], tau_p=tot.pvalues[t], a1_p=a1.pvalues[t])
    r['exp'], r['reg'] = r['a1'] * r['b1'], r['a2'] * r['b2']
    return r


def main():
    M, U, D = E.load()
    HZ0 = [h for h in HZ if h != 'ln_pop']
    out('A. decomposition under the two treatments, errors clustered on country')
    for lab, t, hz in [('ln GDP per head + ln population (primary)', T, HZ),
                       ('ln total GDP, no population control (v4)', 'ln_gdp_total', HZ0)]:
        r = decomp(D, t, hz)
        out('  %-44s tau %+.3f (p %.3f) theta %+.3f a1 %+.3f (p %.3f) a2 %+.3f b1 %+.3f b2 %+.3f (p %.4f) exp %+.3f reg %+.3f'
            % (lab, r['tau'], r['tau_p'], r['th'], r['a1'], r['a1_p'], r['a2'], r['b1'], r['b2'], r['b2_p'],
               r['exp'], r['reg']))

    out(''); out('B. peak-ground-velocity repair: plausibility against magnitude and depth, catalogue records')
    c = M[M['PGV(MAX)'].notna() & M.Magnitude.notna() & M.ln_depth.notna()].copy()
    f = c.Flag_PGV_repaired == 1
    out('  flagged %d of %d records with a PGV value; route of flagged: %s' % (f.sum(), len(c), dict(c[f].Src_PGV.value_counts())))
    out('  stored PGV, flagged: %.1f to %.3g cm/s; unflagged maximum %.1f cm/s' % (
        c[f]['PGV(MAX)'].min(), c[f]['PGV(MAX)'].max(), c[~f]['PGV(MAX)'].max()))
    out('  repaired PGV, flagged: %.2f to %.2f cm/s, median %.2f' % (c[f].PGV_repaired.min(), c[f].PGV_repaired.max(),
                                                                    c[f].PGV_repaired.median()))
    ok = c[~f]
    X = lambda d: sm.add_constant(d[['Magnitude', 'ln_depth']].astype(float))
    m = sm.OLS(np.log(ok['PGV(MAX)'].astype(float)), X(ok)).fit()
    out('  ln PGV on Mw and ln depth, unflagged: slope Mw %.3f, R2 %.3f, residual sd %.3f, N %d' % (
        m.params['Magnitude'], m.rsquared, np.sqrt(m.scale), int(m.nobs)))
    lo, hi = np.percentile(m.resid, [1, 99])
    for lab, v in [('repaired', np.log(c[f].PGV_repaired)), ('as stored', np.log(c[f]['PGV(MAX)']))]:
        res = v.astype(float) - m.predict(X(c[f]))
        out('  flagged, %-9s residual median %+.2f; inside the 1st-99th centile of unflagged residuals: %d of %d'
            % (lab, res.median(), int(((res >= lo) & (res <= hi)).sum()), int(f.sum())))
    out('  unflagged residual 1st-99th centile: %+.2f to %+.2f' % (lo, hi))

    out(''); out('C. code-table rows assigned under the protocol (Level_basis = mapped_by_definition)')
    ct = pd.read_csv(V.CT)
    p = ct[ct.Level_basis == 'mapped_by_definition'].sort_values(['ISO3', 'Year_From'])
    for _, r in p.iterrows():
        n = int(((D.ISO3 == r.ISO3) & (D.Year >= r.Year_From) & (D.Year <= r.Year_To)).sum())
        out('  %s|%d-%d|%d|%s|%s|%s|%d' % (r.ISO3, r.Year_From, r.Year_To, r.GEM_Index, r.Regulation,
                                          r.Confidence, '' if pd.isna(r.Flag) else r.Flag, n))
    out('  rows %d, countries %d' % (len(p), p.ISO3.nunique()))
    und = ct[ct.GEM_Index.isna() | ct.Note.astype(str).str.contains('NEEDS_DECISION')]
    out('  rows marked NEEDS_DECISION or without a class: %s' % [(r.ISO3, r.Year_From, r.Year_To, r.GEM_Index)
                                                               for _, r in und.iterrows()])
    out(''); out('D. regulation pathway to four decimals, full sample and Mw >= 7.5')
    for lab, d in [('full sample', D), ('Mw >= 7.5', D[D.Magnitude >= 7.5])]:
        r = decomp(d, T, HZ)
        out('  %-12s N %d G %d  a2 %+.4f  b2 %+.4f  regulation %+.4f' % (lab, len(d), d.ISO3.nunique(), r['a2'], r['b2'], r['reg']))
    out(''); out('E. design class as three indicators (pre-code is the reference), outcome equation')
    d = D.copy()
    for k in (2, 3, 4):
        d['cls%d' % k] = (d[M2] == k).astype(float)
    o = cl(d, Y, [T, M1, 'cls2', 'cls3', 'cls4'] + HZ)
    for k in (2, 3, 4):
        out('  class %d vs 1: %+.3f (SE %.3f, p %.4f), events %d' % (k, o.params['cls%d' % k], o.bse['cls%d' % k],
                                                                   o.pvalues['cls%d' % k], int((d[M2] == k).sum())))
    w = o.wald_test('cls3 - 2*cls2 = 0, cls4 - 3*cls2 = 0', scalar=True)
    out('  equal spacing (cls3 = 2 cls2, cls4 = 3 cls2): F %.2f, p %.4f' % (float(w.statistic), float(w.pvalue)))
    open(os.path.join(V.OUT, 'V5_ESM_EXTRAS.txt'), 'w').write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
