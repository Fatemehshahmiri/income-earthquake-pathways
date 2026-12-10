"""Hazard-control sensitivity: spectral acceleration at 3 s replaced by PGA, SA(0.3 s) or SA(1.0 s),
and the exposure pathway on the Mw >= 7.5 subsample. Run from analysis/code; reads EQ_DATA.
Writes ../out/V5_HAZARD_ALT.txt. Standard errors clustered on country, as in the paper."""
import os
import statsmodels.api as sm
import V5_LEGACY_STAGES as L

E = L.E
T, Y, M1, M2, HZ = E.T, E.Y, E.M1, E.M2, list(E.HZ)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out', 'V5_HAZARD_ALT.txt')


def fit(dd, y, xs):
    X = sm.add_constant(dd[xs].astype(float))
    return sm.OLS(dd[y].astype(float), X).fit(cov_type='cluster', cov_kwds={'groups': dd['ISO3'].astype(str).values})


def decomp(dd, hz):
    a1 = fit(dd, M1, [T] + hz).params[T]
    a2 = fit(dd, M2, [T] + hz).params[T]
    o = fit(dd, Y, [T, M1, M2] + hz)
    return dict(N=len(dd), G=dd.ISO3.nunique(), b1=o.params[M1], b2=o.params[M2], p2=o.pvalues[M2],
                exp=a1 * o.params[M1], reg=a2 * o.params[M2], a2=a2)


def sg(v):
    return ('+' if v >= 0 else '−') + '%.3f' % abs(v)


def main():
    M, U, D = E.load()
    rows = [('primary (SA 3.0 s)', D, HZ)]
    for alt, lab in [('ln_pga', 'PGA'), ('ln_psa_03', 'SA 0.3 s'), ('ln_psa_10', 'SA 1.0 s')]:
        src = D if alt in D.columns else D.merge(M[['ISO3'] + [alt]], left_index=True, right_index=True, how='left')
        dd = src.dropna(subset=[alt]).reset_index(drop=True)
        rows.append(('%s in place of SA 3.0 s' % lab, dd, [alt if h == 'ln_psa_30' else h for h in HZ]))
    big = D[D['Magnitude'].astype(float) >= 7.5].reset_index(drop=True)
    rows.append(('Mw >= 7.5 only', big, HZ))
    lines = ['V5 HAZARD-CONTROL SENSITIVITY  (treatment %s, controls %s, errors clustered on country)' % (T, ', '.join(HZ)), '']
    lines.append('  %-30s %5s %3s  %-7s %-7s %-16s %-8s %-8s' % ('specification', 'N', 'G', 'b1', 'a2', 'b2 (p)', 'exposure', 'regulation'))
    for lab, dd, hz in rows:
        r = decomp(dd, hz)
        lines.append('  %-30s %5d %3d  %-7s %-7s %-16s %-8s %-8s' % (lab, r['N'], r['G'], sg(r['b1']), sg(r['a2']),
                     '%s (%.3f)' % (sg(r['b2']), r['p2']), sg(r['exp']), sg(r['reg'])))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
