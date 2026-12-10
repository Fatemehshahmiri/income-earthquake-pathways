"""Note-only errata to the code table and data dictionary, with checks that nothing used in estimation changes,
and the sensitivity run for the three US events outside California."""
import os
import numpy as np, pandas as pd
import V5_PIPELINE as V
E = V.E
HERE = os.path.dirname(os.path.abspath(__file__))
DICT = os.environ.get('EQ_DICT', '../../data/02_final/EQ_MASTER_DATASET_v1_DICTIONARY.csv')
OUTD = os.path.join(V.OUT, 'errata')
LOG = []


def out(s=''):
    print(s); LOG.append(s)


NOTES = {  # (ISO3, Year_From): corrected note
    ('CHN', 1989): ('probabilistic limit-state design with gamma_RE; seismic grades with plastic-hinge stirrup zones = '
                    'CDM definition. NOTE: the 2001 revision "adjusted" strong-column-weak-beam increase coefficients, '
                    'implying GBJ11-89 already had capacity-design factors -> CDH arguable; coded CDM as the documented '
                    'minimum and flagged ALT_HIGHER (rule R7); CDH is tested in the R7 sensitivity run'),
    ('USA', 1976): ('UBC-97 zone 4 (High) applied to every US event from 1976; no event-level zone overrides exist. '
                    'Events outside UBC zone 4 would be Moderate under HAZUS-MH Table 5.20; the three mortality-sample '
                    'events outside California are re-coded in a sensitivity run'),
    ('PRI', 1976): ('Puerto Rico was UBC-97 zone 3 (Lopez et al.; Martinez-Cruzado et al.: design PGA 0.30 g on the main '
                    'island); post-1975 zone 3 = Moderate-Code under HAZUS-MH Table 5.20'),
    ('ECU', 1900): '', ('ECU', 1951): '', ('ECU', 1977): '',
    ('ECU', 2001): ('GEM lists the high code at 2001 with regulation CEC 2005; kept as GEM gives it (rule R6). '
                    'Dating it 2005 is a sensitivity run'),
    ('SLV', 1997): ('Moderate class as GEM gives it for the 1997 norm. The NEEDS_DECISION note concerns the row '
                    'before 1997 only'),
}
DICT_FIX = {
    ('PGV_repaired', 'source'): 'USGS ShakeMap, with the double-exponentiation of 66 info-route records inverted',
    ('Flag_PGV_repaired', 'description'): ('1 for the 66 records (64 in the analysis universe, 26 in the mortality '
                                           'sample) whose PGV(MAX) exceeded 300 cm/s and was repaired'),
    ('GEM_Class', 'description'): ('as supplied in HC_SCM_expanded_dataset.csv. NOT the design class used in the '
                                   'analysis (Nom_tier) and not used by any analysis script; it agrees with Nom_tier '
                                   'on 398 of the 866 records that carry both'),
}


def code_table():
    ct = pd.read_csv(V.CT)
    new = ct.copy()
    for (iso, y0), note in NOTES.items():
        ix = new.index[(new.ISO3 == iso) & (new.Year_From == y0)]
        assert len(ix) == 1, (iso, y0)
        out('  %s %d: %r\n      -> %r' % (iso, y0, ct.at[ix[0], 'Note'], note or '(cleared)'))
        new.at[ix[0], 'Note'] = note if note else np.nan
    same = [c for c in ct.columns if c != 'Note' and not ct[c].equals(new[c])]
    out('  columns other than Note that differ from the frozen table: %s' % (same or 'none'))
    assert not same
    new.to_csv(os.path.join(OUTD, 'GEM_NOMINAL_CODE_TABLE_FINAL_notes_corrected.csv'), index=False)


def dictionary(M):
    d = pd.read_csv(DICT)
    new = d.copy()
    for (col, field), txt in DICT_FIX.items():
        ix = new.index[new.column == col]
        assert len(ix) == 1
        out('  %s.%s: %r\n      -> %r' % (col, field, d.at[ix[0], field], txt))
        new.at[ix[0], field] = txt
    f = M.Flag_PGV_repaired == 1
    out('  check: Flag_PGV_repaired = 1 on %d records' % f.sum())
    m = {'Pre-Code': 1, 'Low Code': 2, 'Moderate Code': 3, 'High Code': 4}
    g = M.GEM_Class.map(m)
    both = g.notna() & M.Nom_tier.notna()
    gemrow = both & M.Nom_source.astype(str).str.contains('openquake|Crowley', regex=True)
    out('  GEM_Class agrees with Nom_tier on %d of %d records carrying both (%.1f%%); on the %d whose code-table row '
        'comes from GEM documentation or Crowley et al., %d (%.1f%%)' % (
            int((g[both] == M.Nom_tier[both]).sum()), int(both.sum()), 100 * (g[both] == M.Nom_tier[both]).mean(),
            int(gemrow.sum()), int((g[gemrow] == M.Nom_tier[gemrow]).sum()), 100 * (g[gemrow] == M.Nom_tier[gemrow]).mean()))
    new.to_csv(os.path.join(OUTD, 'EQ_MASTER_DATASET_v1_DICTIONARY_corrected.csv'), index=False)


def usa(D):
    us = D[(D.ISO3 == 'USA') & ~D['Location Name'].astype(str).str.startswith('CALIFORNIA')]
    out('  US mortality events outside California: %s' % [(r.Year, r['Location Name'].strip()) for _, r in us.iterrows()])
    for lab, cls in [('as frozen (class 4)', None), ('one class lower (3)', 3.0), ('two classes lower (2)', 2.0)]:
        d = D.copy()
        if cls:
            d.loc[us.index, V.M2] = cls
        a2 = E.ols_cluster(d, V.M2, [V.T] + V.HZ)
        o = E.ols_cluster(d, V.Y, [V.T, V.M1, V.M2] + V.HZ)
        out('  %-24s a2 %+.3f  b2 %+.3f (p %.4f)  regulation %+.3f' % (
            lab, a2.params[V.T], o.params[V.M2], o.pvalues[V.M2], a2.params[V.T] * o.params[V.M2]))


def main():
    os.makedirs(OUTD, exist_ok=True)
    M, U, D = E.load()
    out('A. code table, note column only'); code_table()
    out(''); out('B. data dictionary'); dictionary(M)
    out(''); out('C. US events outside California, design class re-coded'); usa(D)
    open(os.path.join(V.OUT, 'V5_ERRATA.txt'), 'w').write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
