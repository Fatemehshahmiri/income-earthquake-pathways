"""Final pre-rewrite checks: influence of single countries, within-country pathways, stack construction."""
import os, numpy as np, pandas as pd
import V5_PIPELINE as V
E = V.E


def main():
    M, U, D = E.load()
    D = D.reset_index(drop=True)
    base = [V.T, V.M1, V.M2] + V.HZ
    V.head('A. influence of single countries (v5 specification)')
    full = E.decompose(D)
    rows = []
    for c in sorted(D.ISO3.unique()):
        d = D[D.ISO3 != c].reset_index(drop=True)
        r = E.decompose(d)
        p = V.cl(d, base).pvalues[V.M2]
        rows.append((c, (D.ISO3 == c).sum(), r['exposure'], r['regulation'], r['b2'], p))
    R = pd.DataFrame(rows, columns=['iso', 'n', 'exposure', 'regulation', 'b2', 'p_b2'])
    V.out('  full sample: exposure %+.3f regulation %+.3f b2 %+.3f' % (full['exposure'], full['regulation'], full['b2']))
    for k in ['exposure', 'regulation', 'b2']:
        i, j = R[k].idxmin(), R[k].idxmax()
        V.out('  leave one country out, %-10s range %+.3f (%s) to %+.3f (%s)' % (k, R[k][i], R.iso[i], R[k][j], R.iso[j]))
    V.out('  leave one out, largest cluster p on b2: %.3f (%s dropped)' % (R.p_b2.max(), R.iso[R.p_b2.idxmax()]))
    top = D.ISO3.value_counts().index[:4].tolist()
    d = D[~D.ISO3.isin(top)].reset_index(drop=True)
    r = E.decompose(d); c = V.cl(d, base)
    V.out('  four largest contributors dropped (%s): N %d G %d exposure %+.3f regulation %+.3f b2 %+.3f (cluster p %.3f)'
          % (', '.join(top), len(d), d.ISO3.nunique(), r['exposure'], r['regulation'], r['b2'], c.pvalues[V.M2]))
    V.head('B. within-country edges, clustered')
    for fes, lab in [(('ISO3',), 'country'), (('ISO3', 'period5'), 'country + period')]:
        out = []
        for y, xs, v in [(V.M1, [V.T] + V.HZ, V.T), (V.M2, [V.T] + V.HZ, V.T), (V.Y, base, V.M1), (V.Y, base, V.M2)]:
            f = V.fe_fit(D, y, xs, fes)
            out.append(V.coef(f, v))
        V.out('  %-17s a1 %+.3f (p %.3f)  a2 %+.3f (p %.3f)  b1 %+.3f (p %.3f)  b2 %+.3f (p %.3f) | exposure %+.3f regulation %+.3f'
              % (lab, out[0][0], out[0][2], out[1][0], out[1][2], out[2][0], out[2][2], out[3][0], out[3][2],
                 out[0][0] * out[2][0], out[1][0] * out[3][0]))
    V.head('C. stack construction audit')
    ct = pd.read_csv(V.CT)
    inc = V.increases(ct)
    S, cols = V.stack(D, inc)
    bad_ctrl = 0
    for s, g in S.groupby('stack'):
        a = int(g.a.iloc[0])
        for k in g[g.treated == 0].ISO3.unique():
            bad_ctrl += any(a - 20 <= x <= a + 20 for x in inc.get(k, []))
    tr = S[S.treated == 1]
    bad_tr = 0
    for s, g in tr.groupby('stack'):
        c, a = g.ISO3.iloc[0], int(g.a.iloc[0])
        other = [x for x in inc[c] if x != a]
        bad_tr += sum(((g.Year >= x) & (x > a)).sum() + ((g.Year < x) & (x < a)).sum() for x in other)
    V.out('  controls with an increase inside their stack window: %d' % bad_ctrl)
    V.out('  treated events crossing another increase of their own country: %d' % bad_tr)
    V.out('  treated events outside +/-20 years: %d' % int((tr.rel.abs() > 20).sum()))
    V.out('  stacks %d, of which with treated events both before and after: %d'
          % (S['stack'].nunique(), int(tr.groupby('stack').rel.agg(lambda r: (r < 0).any() and (r >= 0).any()).sum())))
    with open(os.path.join(V.OUT, 'V5_FINAL_CHECKS.txt'), 'w') as fh:
        fh.write('\n'.join(V.LOG) + '\n')


if __name__ == '__main__':
    main()


def nonlinear():
    M, U, D = E.load()
    D = D.reset_index(drop=True)
    D['gdp_pc_sq'] = (D[V.T] - D[V.T].mean()) ** 2
    V.head('D. income nonlinearity (Kellenberg-Mobarak / Rahman inverted U)')
    for y, lab in [(V.Y, 'log deaths'), (V.M2, 'design class'), (V.M1, 'built-up volume')]:
        r = V.cl(D, [V.T, 'gdp_pc_sq'] + V.HZ, y)
        V.out('  %-16s linear %+.3f (p %.3f)  squared %+.3f (p %.3f)'
              % (lab, r.params[V.T], r.pvalues[V.T], r.params['gdp_pc_sq'], r.pvalues['gdp_pc_sq']))
    r = V.cl(D, [V.T, 'gdp_pc_sq', V.M1, V.M2] + V.HZ)
    V.out('  outcome equation with squared income: b1 %+.3f b2 %+.3f (p %.3f)' % (r.params[V.M1], r.params[V.M2], r.pvalues[V.M2]))
    for lo, hi, lab in [(0, 1 / 3, 'lowest third'), (1 / 3, 2 / 3, 'middle third'), (2 / 3, 1.01, 'top third')]:
        q = D[V.T].rank(pct=True)
        d = D[(q > lo) & (q <= hi)].reset_index(drop=True)
        r = V.cl(d, [V.T, V.M1, V.M2] + V.HZ)
        V.out('  %-13s N %3d G %2d  b1 %+.3f (p %.3f)  b2 %+.3f (p %.3f)'
              % (lab, len(d), d.ISO3.nunique(), r.params[V.M1], r.pvalues[V.M1], r.params[V.M2], r.pvalues[V.M2]))
    with open(os.path.join(V.OUT, 'V5_FINAL_CHECKS.txt'), 'a') as fh:
        fh.write('\n'.join(V.LOG[-8:]) + '\n')


if __name__ == '__main__':
    nonlinear()
