"""Coding sensitivity: rows the table flags ALT_HIGHER recoded one tier up (SPEC_v5, coder-judgment check)."""
import os, numpy as np, pandas as pd
import V5_PIPELINE as V
E = V.E


def retier(D, ct):
    by = {k: g for k, g in ct.groupby('ISO3')}
    t = []
    for iso, yr in zip(D.ISO3, D.Year):
        g = by.get(iso)
        m = g[(g.Year_From <= yr) & (g.Year_To >= yr)] if g is not None else []
        t.append(float(m.iloc[0].GEM_Index) if len(m) else np.nan)
    return np.array(t)


def run(D, ct, lab):
    D = D.copy()
    D[V.M2] = retier(D, ct)
    D = D.dropna(subset=[V.M2]).reset_index(drop=True)
    r = V.cl(D, [V.T, V.M1, V.M2] + V.HZ)
    dec = E.decompose(D)
    S, cols = V.stack(D, V.increases(ct))
    f = V.fe_fit(S, V.Y, [V.T, V.M1] + V.HZ + cols, ('sc', 'sp'))
    post = [c for c in cols if 'post' in c]
    V.out('  %-44s changed events %3d | b2 %+.3f (p %.3f) | regulation %+.3f | stacked: %d increases, '
          'post %s, joint post p %.3f'
          % (lab, int((D[V.M2] != D['_orig']).sum()), r.params[V.M2], r.pvalues[V.M2], dec['regulation'],
             S['stack'].nunique(), ' '.join('%+.2f' % V.coef(f, c)[0] for c in post), V.wald(f, post)[1]))


def protocol_checks():
    """Rows the table itself leaves open: SLV pre-1997 (NEEDS_DECISION, R5) and ECU 2001 ('verify')."""
    M, U, D = E.load()
    D = D.reset_index(drop=True)
    D['_orig'] = D[V.M2]
    ct = pd.read_csv(V.CT)
    V.out('')
    V.out('rows the table leaves unresolved')
    V.out('  SLV events in the mortality sample: %s'
          % D[D.ISO3 == 'SLV'][['Year', V.M2]].astype(int).values.tolist())
    c1 = ct.copy()
    c1.loc[(c1.ISO3 == 'SLV') & (c1.Year_From == 1900), 'GEM_Index'] = np.nan
    run(D, c1, 'SLV 1900-1996 set missing (R5: not guessed)')
    c2 = ct[~((ct.ISO3 == 'SLV') & (ct.Year_From == 1900))].copy()
    c2 = pd.concat([c2, pd.DataFrame({'ISO3': 'SLV', 'Year_From': [1900, 1966], 'Year_To': [1965, 1996],
                                      'GEM_Index': [1, 2]})], ignore_index=True)
    run(D, c2, 'SLV 1966-1996 coded low code (GEM norms)')
    c3 = ct[ct.ISO3 != 'ECU'].copy()
    e = ct[ct.ISO3 == 'ECU'].copy()
    e.loc[e.Year_From == 1977, 'Year_To'] = 2004
    e.loc[e.Year_From == 2001, 'Year_From'] = 2005
    run(D, pd.concat([c3, e], ignore_index=True), 'ECU high code dated 2005 (CEC 2005)')
    with open(os.path.join(V.OUT, 'V5_ALT_CODING.txt'), 'w') as fh:
        fh.write('\n'.join(V.LOG) + '\n')


def frozen_and_flagged():
    M, U, D = E.load()
    D = D.reset_index(drop=True)
    D['_orig'] = D[V.M2]
    ct = pd.read_csv(V.CT)
    assert np.allclose(retier(D, ct), D[V.M2])
    V.out('coding sensitivity (v5 specification)')
    run(D, ct, 'frozen table')
    for flags, lab in [(['ALT_HIGHER'], 'ALT_HIGHER rows one tier up'),
                       (['ALT_HIGHER', 'ALT_HIGHER_POST2006'], 'all flagged rows one tier up')]:
        c2 = ct.copy()
        k = c2.Flag.isin(flags)
        c2.loc[k, 'GEM_Index'] = np.minimum(c2.loc[k, 'GEM_Index'] + 1, 4)
        run(D, c2, lab)
    c3 = ct.copy()
    c3 = c3[c3.ISO3 != 'PHL']
    phl = pd.DataFrame({'ISO3': 'PHL', 'Year_From': [1900, 1991, 2002], 'Year_To': [1990, 2001, 2100],
                        'GEM_Index': [1, 2, 3]})
    run(D, pd.concat([c3, phl], ignore_index=True), 'Philippines, compliance-based alternative')
    with open(os.path.join(V.OUT, 'V5_ALT_CODING.txt'), 'w') as fh:
        fh.write('\n'.join(V.LOG) + '\n')


if __name__ == "__main__":
    frozen_and_flagged()
    protocol_checks()
