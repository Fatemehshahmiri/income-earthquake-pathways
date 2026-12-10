"""Every legacy stage re-run under the v5 treatment, with each HC3 fit replaced by errors clustered on
country (SPEC_v5 D2) and the earlier version's explanatory prose suppressed: the files hold numbers only."""
import os, sys, traceback
os.environ['EQ_OUT'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out_legacy')
import statsmodels.api as sm
import V5_LEGACY_STAGES as L
E, C, R = L.E, L.C, L.R
_ols, _table, CUR = E.ols, E.Stage.table, []


def ols_cl(dd, y, xs, cov='HC3', weights=None):
    if cov != 'HC3':
        return _ols(dd, y, xs, cov, weights)
    X = sm.add_constant(dd[xs].astype(float))
    m = sm.OLS(dd[y].astype(float), X) if weights is None else sm.WLS(dd[y].astype(float), X, weights=weights)
    return m.fit(cov_type='cluster', cov_kwds={'groups': dd['ISO3'].astype(str).values})


def head(self, question):
    CUR[:] = [self]
    self.w('=' * self.WIDTH)
    self.w('STAGE %s   %s   (v5 treatment and controls; errors clustered on country)'
           % (self.number, self.title.replace('_', ' ').upper()))
    self.w('=' * self.WIDTH)


for mod in (E, C, R):
    if hasattr(mod, 'ols'):
        mod.ols = ols_cl
E.Stage.head = head
E.Stage.wrap = lambda self, text, indent='  ': None
E.Stage.table = lambda self, header, rows, note='': _table(self, header, rows, '')

if __name__ == '__main__':
    M, U, D = E.load()
    ctx = dict(M=M, U=U, D=D, stage01=dict(N=len(D), G=int(D.ISO3.nunique())), d=D)
    ctx['adopt'], ctx['AD'] = E.adoption_years(M, D)
    for k in sys.argv[1:] or ['01', '02', '03', '04', '05', '10', '11', '12', '13', '15', 'C2', 'C3', 'S1', '14']:
        try:
            L.STAGES[k](ctx)
        except Exception:
            s = CUR[0]
            s.w(); s.w('STAGE STOPPED HERE: %s' % traceback.format_exc().strip().splitlines()[-1])
            s.path = s.path.replace('.txt', '_partial.txt')
            s.close()
