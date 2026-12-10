"""Counts and edges quoted in the v5 manuscript that no other stage prints."""
import os, pandas as pd
import V5_PIPELINE as V
E = V.E


def main():
    M, U, D = E.load()
    D = D.reset_index(drop=True)
    ct = pd.read_csv(V.CT)
    V.out('code table: %d rows, %d countries; level basis %s; confidence %s; flags %s'
          % (len(ct), ct.ISO3.nunique(), ct.Level_basis.value_counts().to_dict(),
             ct.Confidence.value_counts().to_dict(), ct.Flag.value_counts().to_dict()))
    mapped = ct[ct.Level_basis == 'mapped_by_definition']
    V.out('countries with protocol-assigned rows: %d (%s)' % (mapped.ISO3.nunique(), ', '.join(sorted(mapped.ISO3.unique()))))
    by = {k: g for k, g in ct.groupby('ISO3')}
    row = [by[i][(by[i].Year_From <= y) & (by[i].Year_To >= y)].iloc[0] for i, y in zip(D.ISO3, D.Year)]
    V.out('mortality events by basis of their row: %s' % pd.Series([r.Level_basis for r in row]).value_counts().to_dict())
    V.out('mortality events on flagged rows: %s' % pd.Series([r.Flag for r in row]).value_counts().to_dict())
    V.out('mortality events in countries with a protocol-assigned row: %.1f%%' % (100 * D.ISO3.isin(set(mapped.ISO3)).mean()))
    V.out('design class in the mortality sample: %s' % D[V.M2].value_counts().sort_index().to_dict())
    V.out('catalogue events with a dollar damage figure: %d of %d' % (M['Damage ($Mil)'].notna().sum(), len(M)))
    S, cols = V.stack(D, V.increases(ct))
    V.out('stacked event study: %d stacks, %d treated countries, %d rows, %d distinct treated events'
          % (S['stack'].nunique(), S[S.treated == 1].ISO3.nunique(), len(S), S[S.treated == 1].NOAA_id.nunique()))
    U = U.copy()
    U['cls'] = pd.to_numeric(U['Damage_Order'], errors='coerce')
    U['defl'] = E.CPI_BASE / pd.to_numeric(U['CPI_Value'], errors='coerce')
    DD = U.dropna(subset=['cls', 'defl', V.T, V.M1, V.M2, E.POP] + V.HZ).reset_index(drop=True)
    for y, lab in [(V.M1, 'a1'), (V.M2, 'a2')]:
        r = V.cl(DD, [V.T] + V.HZ, y)
        V.out('damage sample (%d events, %d countries) %s %+.3f SE %.3f p %.4f'
              % (len(DD), DD.ISO3.nunique(), lab, r.params[V.T], r.bse[V.T], r.pvalues[V.T]))
    sizes = D.groupby('ISO3').size()
    V.out('events left when one country is removed: %d to %d' % (len(D) - sizes.max(), len(D) - sizes.min()))
    with open(os.path.join(V.OUT, 'V5_MANUSCRIPT_EXTRAS.txt'), 'w') as fh:
        fh.write('\n'.join(V.LOG) + '\n')


if __name__ == '__main__':
    main()
