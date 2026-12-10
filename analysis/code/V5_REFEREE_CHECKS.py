"""Referee-level checks before the rewrite (v5 specification)."""
import os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold
import V5_PIPELINE as V
E = V.E
base = [V.T, V.M1, V.M2] + V.HZ


def paths(d, t=None, hz=None, y=None):
    t, hz, y = t or V.T, hz or V.HZ, y or V.Y
    a1 = V.cl(d, [t] + hz, V.M1); a2 = V.cl(d, [t] + hz, V.M2)
    o = V.cl(d, [t, V.M1, V.M2] + hz, y)
    return a1, a2, o, a1.params[t] * o.params[V.M1], a2.params[t] * o.params[V.M2]


def line(lab, d, **kw):
    a1, a2, o, ex, rg = paths(d, **kw)
    t = kw.get('t') or V.T
    V.out('  %-42s N %4d G %2d | a1 %+.3f (p %.3f) a2 %+.3f (p %.3f) b1 %+.3f (p %.3f) b2 %+.3f (p %.3f) | exp %+.3f reg %+.3f'
          % (lab, len(d), d.ISO3.nunique(), a1.params[t], a1.pvalues[t], a2.params[t], a2.pvalues[t],
             o.params[V.M1], o.pvalues[V.M1], o.params[V.M2], o.pvalues[V.M2], ex, rg))


def dml(d, learner, seed, folds=5):
    X = d[[V.T, V.M1] + V.HZ].values.astype(float)
    ry, rm = np.zeros(len(d)), np.zeros(len(d))
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        for tgt, res in [(V.Y, ry), (V.M2, rm)]:
            m = learner(seed).fit(X[tr], d[tgt].values[tr])
            res[te] = d[tgt].values[te] - m.predict(X[te])
    dd = pd.DataFrame({'ry': ry, 'rm': rm, 'ISO3': d.ISO3.values})
    r = E.ols_cluster(dd, 'ry', ['rm'])
    return r.params['rm'], r.bse['rm'], r.pvalues['rm']


def main():
    M, U, D = E.load()
    D = D.reset_index(drop=True)
    V.head('E1. data integrity')
    V.out('  events %d, unique NOAA_id %d, multi-country flag %d, years %d-%d, min deaths %.0f'
          % (len(D), D.NOAA_id.nunique(), int(D.Multi_Country.fillna(0).astype(bool).sum()),
             D.Year.min(), D.Year.max(), np.exp(D[V.Y].min())))
    for iso, yr, mo, lab in [('SLV', 1986, 10, '17 UTC'), ('IRN', 2003, 12, '01 UTC'), ('NPL', 2015, 4, '06 UTC')]:
        x = M[(M.ISO3 == iso) & (M.Year == yr) & (M.Mo == mo)]
        V.out('  hour check %s %d-%02d: Hr %s (known %s)' % (iso, yr, mo, x.Hr.tolist(), lab))
    V.head('E2. specification and measurement')
    line('primary', D)
    D['ln_gdp_pc15'] = np.log(D.WB_GDPpc_const2015)
    d = D.dropna(subset=['ln_gdp_pc15']).reset_index(drop=True)
    line('treatment = WDI GDP pc, constant 2015 USD', d, t='ln_gdp_pc15')
    sq = []
    hz4 = [h for h in V.HZ if h != 'ln_pop']
    for i, a in enumerate(hz4):
        for b in hz4[i:]:
            D['hz_%s_%s' % (a, b)] = D[a] * D[b]; sq.append('hz_%s_%s' % (a, b))
    line('hazard controls: squares and interactions', D, hz=V.HZ + sq)
    d = D[~D.Multi_Country.fillna(0).astype(bool)].reset_index(drop=True)
    line('multi-country events dropped', d)
    line('events before 2000', D[D.Year < 2000].reset_index(drop=True))
    line('events 2000 and later', D[D.Year >= 2000].reset_index(drop=True))
    d = D.dropna(subset=['ln_deaths_total']).reset_index(drop=True)
    line('outcome = total deaths incl. secondary causes', d, y='ln_deaths_total')
    V.head('E3. wild cluster bootstrap (restricted, Rademacher, 9,999) for the four edges')
    D['one'] = 1
    for y, xs, v, lab in [(V.M1, [V.T] + V.HZ, V.T, 'a1'), (V.M2, [V.T] + V.HZ, V.T, 'a2'),
                          (V.Y, base, V.M1, 'b1'), (V.Y, base, V.M2, 'b2')]:
        f = V.fe_fit(D, y, xs, ('one',))
        b, se, p = V.coef(f, v)
        V.out('  %s %+.3f  cluster p %.4f  wild p %.4f' % (lab, b, p, V.wild(f, [v])))
    V.head('E4. double machine learning for b2, five seeds each (5-fold cross-fitting, clustered SE)')
    for name, L in [('random forest', lambda s: RandomForestRegressor(500, min_samples_leaf=5, random_state=s, n_jobs=-1)),
                    ('gradient boosting', lambda s: GradientBoostingRegressor(random_state=s))]:
        res = [dml(D, L, s) for s in range(5)]
        V.out('  %-18s b2 %s' % (name, '  '.join('%+.3f (p %.3f)' % (b, p) for b, _, p in res)))
    with open(os.path.join(V.OUT, 'V5_REFEREE_CHECKS.txt'), 'w') as fh:
        fh.write('\n'.join(V.LOG) + '\n')


if __name__ == '__main__':
    main()
