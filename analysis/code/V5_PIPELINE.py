"""v5 analyses that are new or replace v4 ones (SPEC_v5.md D3-D5 and the rebuilt items)."""
import os, sys, time
import numpy as np, pandas as pd, scipy.stats as sps, scipy.sparse as sp
import statsmodels.api as sm
import EARTHQUAKE_ANALYSIS as E

E.T = 'ln_gdp_pc'
E.HZ = E.HZ + ['ln_pop']
T, Y, M1, M2, HZ = E.T, E.Y, E.M1, E.M2, E.HZ
HERE = os.path.dirname(os.path.abspath(__file__))
CT = os.environ.get('EQ_CODETABLE', os.path.join(HERE, '..', 'GEM_NOMINAL_CODE_TABLE_FINAL.csv'))
OUT = os.environ.get('EQ_OUT_V5', os.path.join(HERE, '..', 'out'))
N_WILD, N_RI, SEED = int(os.environ.get('V5_WILD', 9999)), int(os.environ.get('V5_RI', 999)), 20261112
CAP = ['ln_density', 'WB_Urban_pct', 'VDem_Corruption']
WGI = ['WGI_RegulatoryQuality', 'WGI_ControlCorruption', 'WGI_GovEffectiveness']
LOG = []


def out(s=''):
    print(s); LOG.append(s)


def head(s):
    out(''); out(s); out('-' * len(s))


def cl(dd, xs, y=Y):
    return E.ols_cluster(dd, y, xs)


def row(lab, r, v):
    out('  %-58s %+.3f  SE %.3f  p %.3f  N %d  G %d' % (lab, r.params[v], r.bse[v], r.pvalues[v],
                                                      int(r.nobs), r.model.data.frame.ISO3.nunique()
                                                      if hasattr(r.model.data, 'frame') else 0))


def clr(dd, xs, v, lab, y=Y):
    r = cl(dd, xs, y)
    out('  %-58s %+.3f  SE %.3f  p %.3f  N %d  G %d' % (lab, r.params[v], r.bse[v], r.pvalues[v],
                                                      len(dd), dd.ISO3.nunique()))
    return r


# ---------- fixed-effect machinery ----------
class Absorber:
    def __init__(self, df, fes):
        n = len(df)
        blocks = []
        self.k = 0
        for f in fes:
            codes, uniq = pd.factorize(df[f].astype(str))
            blocks.append(sp.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, len(uniq))))
            self.k += len(uniq)
        self.D = sp.hstack(blocks).tocsr()
        DtD = (self.D.T @ self.D).toarray()
        self.K = np.linalg.pinv(DtD, rcond=1e-10, hermitian=True)

    def __call__(self, A):
        A = np.asarray(A, float)
        return A - self.D @ (self.K @ (self.D.T @ A))


def fe_fit(df, y, xs, fes, P=None, cluster='ISO3'):
    P = P or Absorber(df, fes)
    Ya, Xa = P(df[y].values), P(df[xs].values)
    A = np.linalg.pinv(Xa.T @ Xa)
    b = A @ Xa.T @ Ya
    e = Ya - Xa @ b
    g = pd.factorize(df[cluster])[0]
    G, n = g.max() + 1, len(df)
    S = np.zeros((G, Xa.shape[1]))
    np.add.at(S, g, Xa * e[:, None])
    corr = G / (G - 1.) * (n - 1.) / max(n - len(xs) - P.k, 1)
    V = corr * A @ (S.T @ S) @ A
    return dict(b=b, V=V, xs=list(xs), G=G, n=n, P=P, Xa=Xa, Ya=Ya, A=A, g=g, corr=corr)


def coef(f, v):
    i = f['xs'].index(v)
    se = np.sqrt(f['V'][i, i])
    return f['b'][i], se, 2 * sps.t.sf(abs(f['b'][i] / se), f['G'] - 1)


def wald(f, names):
    ix = [f['xs'].index(v) for v in names]
    b, V = f['b'][ix], f['V'][np.ix_(ix, ix)]
    w = float(b @ np.linalg.solve(V, b))
    return w, float(sps.chi2.sf(w, len(ix)))


def wild(f, names, B=N_WILD, seed=SEED):
    """Restricted wild cluster bootstrap (Rademacher), FE re-absorbed every draw."""
    rng = np.random.default_rng(seed)
    Xa, Ya, P, g, G = f['Xa'], f['Ya'], f['P'], f['g'], f['G']
    ix = [f['xs'].index(v) for v in names]
    keep = [j for j in range(Xa.shape[1]) if j not in ix]
    Xr = Xa[:, keep]
    br = np.linalg.lstsq(Xr, Ya, rcond=None)[0]
    fit, u = Xr @ br, Ya - Xr @ br
    w_obs = wald(f, names)[0] if len(ix) > 1 else (f['b'][ix[0]] ** 2 / f['V'][ix[0], ix[0]])
    A, corr, stats = f['A'], f['corr'], []
    for s in range(0, B, 250):
        m = min(250, B - s)
        v = rng.choice([-1., 1.], size=(G, m))[g]
        Ys = fit[:, None] + P(v * u[:, None])
        bs = A @ (Xa.T @ Ys)
        es = Ys - Xa @ bs
        for i in range(m):
            S = np.zeros((G, Xa.shape[1]))
            np.add.at(S, g, Xa * es[:, i][:, None])
            Vb = corr * A @ (S.T @ S) @ A
            bb = bs[ix, i]
            stats.append(float(bb @ np.linalg.solve(Vb[np.ix_(ix, ix)], bb)))
    return float((1 + np.sum(np.array(stats) >= w_obs)) / (B + 1))


# ---------- stacked event study ----------
def increases(ct):
    inc = {}
    for iso, g in ct.sort_values(['ISO3', 'Year_From']).groupby('ISO3'):
        lv, yr = g.GEM_Index.values, g.Year_From.values
        inc[iso] = [int(yr[i]) for i in range(1, len(lv)) if lv[i] > lv[i - 1]]
    return inc


def bins_for(W):
    b = [(-20, -16, 'pre16_20'), (-15, -6, 'pre6_15'), (0, 5, 'post0_5'),
         (6, 15, 'post6_15'), (16, 20, 'post16_20')]
    return [x for x in b if max(abs(x[0]), abs(x[1])) <= W]


def stack(D, inc, W=20, lo_year=1965, hi_year=2019, drop=None):
    countries = sorted(set(D.ISO3))
    parts = []
    for c in countries:
        L = inc.get(c, [])
        for a in L:
            if not lo_year <= a <= hi_year or (drop and (c, a) in drop):
                continue
            prev = max([x for x in L if x < a], default=-9999)
            nxt = min([x for x in L if x > a], default=9999)
            tr = D[(D.ISO3 == c) & (D.Year >= max(a - W, prev)) & (D.Year <= min(a + W, nxt - 1))]
            if tr.empty:
                continue
            ctrl_c = [k for k in countries if k != c and not any(a - W <= x <= a + W for x in inc.get(k, []))]
            co = D[D.ISO3.isin(ctrl_c) & (D.Year >= a - W) & (D.Year <= a + W)]
            s = pd.concat([tr.assign(treated=1.0), co.assign(treated=0.0)])
            s['stack'], s['a'] = '%s_%d' % (c, a), a
            parts.append(s)
    S = pd.concat(parts, ignore_index=True)
    S['rel'] = np.where(S.treated == 1, S.Year - S.a, np.nan)
    S['sc'] = S['stack'] + '|' + S.ISO3
    S['sp'] = S['stack'] + '|' + S.period5.astype(str)
    S['sy'] = S['stack'] + '|' + S.Year.astype(int).astype(str)
    cols = []
    for lo, hi, w in bins_for(W):
        S['B_' + w] = ((S.treated == 1) & (S.rel >= lo) & (S.rel <= hi)).astype(float)
        cols.append('B_' + w)
    return S, cols


def es_report(S, cols, lab, fes=('sc', 'sp'), do_wild=False, y=Y):
    f = fe_fit(S, y, [T, M1] + HZ + cols, fes)
    pre = [c for c in cols if 'pre' in c]
    post = [c for c in cols if 'post' in c]
    s = '  '.join('%s %+.2f (p %.3f)' % (c[2:], *[coef(f, c)[k] for k in (0, 2)]) for c in cols)
    wq, pq = wald(f, pre)
    wp, pp = wald(f, post)
    out('  %s  [%d rows, %d stacks, %d treated countries, %d countries]'
        % (lab, len(S), S['stack'].nunique(), S[S.treated == 1].ISO3.nunique(), S.ISO3.nunique()))
    out('     ' + s)
    msg = '     joint pre chi2 %.2f p %.3f | joint post chi2 %.2f p %.4f' % (wq, pq, wp, pp)
    if do_wild:
        f['wq'], f['wp'] = wild(f, pre), wild(f, post)
        msg += ' | wild: pre %.3f, post %.4f' % (f['wq'], f['wp'])
    out(msg)
    return f


def breakdown(f, cols, calib=1.0):
    pre = [c for c in cols if 'pre' in c]
    delta = max(abs(coef(f, c)[0]) for c in pre)
    z = sps.norm.ppf(0.975)
    res = {}
    for c in [c for c in cols if 'post' in c]:
        b, se, _ = coef(f, c)
        res[c[2:]] = max(0.0, (abs(b) - z * se * calib) / delta) if b < 0 else 0.0
    post = [c for c in cols if 'post' in c]
    ix = [f['xs'].index(c) for c in post]
    wv = np.ones(len(ix)) / len(ix)
    b = float(wv @ f['b'][ix]); se = float(np.sqrt(wv @ f['V'][np.ix_(ix, ix)] @ wv))
    res['average'] = max(0.0, (abs(b) - z * se * calib) / delta) if b < 0 else 0.0
    return delta, res, b, se


def ri(D, inc, cols, B=N_RI, seed=SEED):
    rng = np.random.default_rng(seed)
    countries = sorted(set(D.ISO3))
    S, _ = stack(D, inc)
    f = fe_fit(S, Y, [T, M1] + HZ + cols, ('sc', 'sp'))
    post = [c for c in cols if 'post' in c]
    w0 = wald(f, post)[0]
    ix = [f['xs'].index(c) for c in post]
    a0 = float(np.mean(f['b'][ix]))
    hist = [inc.get(c, []) for c in countries]
    ws, av = [], []
    for r in range(B):
        perm = rng.permutation(len(countries))
        inc_r = {countries[i]: hist[perm[i]] for i in range(len(countries))}
        try:
            Sr, _ = stack(D, inc_r)
            fr = fe_fit(Sr, Y, [T, M1] + HZ + cols, ('sc', 'sp'))
            ws.append(wald(fr, post)[0]); av.append(float(np.mean(fr['b'][[fr['xs'].index(c) for c in post]])))
        except Exception:
            continue
    ws, av = np.array(ws), np.array(av)
    return w0, a0, len(ws), (1 + np.sum(ws >= w0)) / (len(ws) + 1), (1 + np.sum(av <= a0)) / (len(av) + 1)


# ---------- Cinelli-Hazlett benchmark multiples ----------
def ch_k(dd, xs, target, bench):
    m = sm.OLS(dd[Y].astype(float), sm.add_constant(dd[xs].astype(float))).fit()
    b, se, df = m.params[target], m.bse[target], m.df_resid
    tj = m.tvalues[bench]
    r2y = tj ** 2 / (tj ** 2 + df)
    others = [x for x in xs if x != target]
    md = sm.OLS(dd[target].astype(float), sm.add_constant(dd[others].astype(float))).fit()
    td = md.tvalues[bench]
    r2d = td ** 2 / (td ** 2 + md.df_resid)
    tc = sps.t.ppf(0.975, df - 1)
    k_sig = k_zero = None
    for k in np.arange(0.01, 20, 0.01):
        if k * r2d >= 1:
            break
        r2dz = k * r2d / (1 - r2d)
        r2zx = k * r2d ** 2 / ((1 - k * r2d) * (1 - r2d))
        if r2dz >= 1 or r2zx >= 1:
            break
        r2yz = min(((np.sqrt(k) + np.sqrt(r2zx)) / np.sqrt(1 - r2zx)) ** 2 * r2y / (1 - r2y), 0.999)
        bias = se * np.sqrt(df) * np.sqrt(r2yz * r2dz / (1 - r2dz))
        sea = se * np.sqrt((1 - r2yz) / (1 - r2dz) * df / (df - 1))
        badj = b + np.sign(-b) * bias
        if k_sig is None and abs(badj) / sea < tc:
            k_sig = k
        if k_zero is None and np.sign(badj) != np.sign(b):
            k_zero = k
            break
    return b, r2y, r2d, k_sig, k_zero


def interp_v(row, year):
    ep = np.arange(1975, 2030, 5)
    vals = np.array([row['GHSL50_built_v_%d' % e] for e in ep], float)
    return float(np.interp(year, ep, vals))


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    M, U, D = E.load()
    D = D.reset_index(drop=True)
    ct = pd.read_csv(CT)
    inc = increases(ct)
    out('v5 PIPELINE   %s   input %s' % (time.strftime('%Y-%m-%d %H:%M'), E.DATA))
    out('treatment %s; controls %s; %d events, %d countries' % (T, ', '.join(HZ), len(D), D.ISO3.nunique()))

    head('1. Decomposition edges, standard errors clustered on country')
    for lab, y, xs, v in [('a1 wealth -> built-up volume', M1, [T] + HZ, T),
                          ('a2 wealth -> design class', M2, [T] + HZ, T),
                          ('b1 volume -> deaths', Y, [T, M1, M2] + HZ, M1),
                          ('b2 design class -> deaths', Y, [T, M1, M2] + HZ, M2),
                          ('theta direct', Y, [T, M1, M2] + HZ, T),
                          ('tau total', Y, [T] + HZ, T)]:
        clr(D, xs, v, lab, y)
    out('  secondary, v4 treatment (ln total GDP, no population control):')
    HZ0 = [h for h in HZ if h != 'ln_pop']
    for lab, y, xs, v in [('  tau total', Y, ['ln_gdp_total'] + HZ0, 'ln_gdp_total'),
                          ('  a1', M1, ['ln_gdp_total'] + HZ0, 'ln_gdp_total'),
                          ('  b2', Y, ['ln_gdp_total', M1, M2] + HZ0, M2)]:
        clr(D, xs, v, lab, y)

    head('2. Confounding of b2 by national capacity (SPEC D3)')
    base = [T, M1, M2] + HZ
    clr(D, base, M2, 'full sample, primary controls')
    dc = D.dropna(subset=CAP + ['BQCI_country_median']).reset_index(drop=True)
    clr(dc, base, M2, 'capacity-complete events, primary controls')
    clr(dc, base + CAP, M2, '  + density, urban share, V-Dem corruption')
    clr(dc, base + CAP + ['BQCI_country_median'], M2, '  + those and BQCI')
    dw = D.dropna(subset=CAP + WGI).reset_index(drop=True)
    clr(dw, base, M2, 'WGI subsample, primary controls')
    clr(dw, base + CAP, M2, 'WGI subsample + density, urban, V-Dem')
    clr(dw, base + CAP + WGI, M2, 'WGI subsample + density, urban, V-Dem, 3 WGI')
    dg = D.dropna(subset=CAP + WGI + ['GEM_Adm1_share_bldg_CDM_CDH']).reset_index(drop=True)
    clr(dg, base + CAP + WGI + ['GEM_Adm1_share_bldg_CDM_CDH'], M2,
        'WGI subsample + all of that + ductile share (bad control, contrast)')
    out('  Cinelli-Hazlett: multiple k of each benchmark at which b2 turns insignificant / zero')
    for dd, xs, lab in [(dc, base + CAP, 'full sample'), (dw, base + CAP + WGI, 'WGI subsample')]:
        for bench in [c for c in xs if c in CAP + WGI]:
            b, r2y, r2d, ks, kz = ch_k(dd, xs, M2, bench)
            out('    %-14s %-24s b2 %+.3f  R2y %.4f  R2d %.4f  k(insig) %s  k(zero) %s'
                % (lab, bench, b, r2y, r2d, ks and '%.2f' % ks, kz and '%.2f' % kz))

    head('3. Timing: stacked event study with clean controls (SPEC D4)')
    S, cols = stack(D, inc)
    f = es_report(S, cols, 'primary, window +/-20', do_wild=True)
    pre = [c for c in cols if 'pre' in c]
    post = [c for c in cols if 'post' in c]
    ratios = []
    for c in post:
        p_w = wild(f, [c])
        b, se, p = coef(f, c)
        ratios.append(abs(b / se) / sps.t.ppf(1 - p_w / 2, f['G'] - 1))
        out('     %s: %+.3f SE %.3f  cluster p %.4f  wild p %.4f  MDE80 %.2f' % (c[2:], b, se, p, p_w, 2.802 * se))
    calib = float(np.median(ratios))
    delta, bd, avb, avse = breakdown(f, cols)
    _, bdc, _, _ = breakdown(f, cols, calib)
    out('     average of post windows %+.3f (SE %.3f); largest pre departure %.3f; SE inflation to match wild %.2f'
        % (avb, avse, delta, calib))
    out('     breakdown M, cluster SE: ' + ', '.join('%s %.2f' % kv for kv in bd.items()))
    out('     breakdown M, wild-calibrated: ' + ', '.join('%s %.2f' % kv for kv in bdc.items()))
    tr = S[(S.treated == 0) | (S.rel < 0)].copy()
    tr['trel'] = np.where(tr.treated == 1, tr.rel, 0.0)
    fs = fe_fit(tr, Y, [T, M1] + HZ + ['trel'], ('sc', 'sp'))
    slope = coef(fs, 'trel')
    S2 = S.copy()
    S2['y_adj'] = S2[Y] - np.where(S2.treated == 1, slope[0] * S2.rel, 0.0)
    out('     pre-period slope of treated relative to controls: %+.4f per year (SE %.4f, p %.3f)' % slope)
    es_report(S2, cols, 'linear pre-trend removed (second step ignores first-step error)', y='y_adj')
    out('  robustness (fixed list):')
    es_report(S, cols, 'stack x year effects', fes=('sc', 'sy'))
    S15, c15 = stack(D, inc, W=15)
    es_report(S15, c15, 'window +/-15')
    mapped = set(ct[ct.Level_basis == 'mapped_by_definition'].ISO3)
    es_report(*stack(D[~D.ISO3.isin(mapped)], inc), 'countries with author-mapped tiers dropped')
    med = set(zip(ct[ct.Confidence == 'medium'].ISO3, ct[ct.Confidence == 'medium'].Year_From.astype(int)))
    es_report(*stack(D, inc, drop=med), 'medium-confidence increases dropped')
    es_report(*stack(D[~D.ISO3.isin(['IDN', 'CHN', 'IRN'])], inc), 'IDN, CHN, IRN dropped')
    out('  leave-one-treated-country-out, average of post windows:')
    avs = []
    for c in sorted(S[S.treated == 1].ISO3.unique()):
        Sx = S[~((S.treated == 1) & (S.ISO3 == c))]
        Sx = Sx[Sx['stack'].isin(Sx[Sx.treated == 1]['stack'].unique())]
        fx = fe_fit(Sx, Y, [T, M1] + HZ + cols, ('sc', 'sp'))
        avs.append((c, float(np.mean([coef(fx, k)[0] for k in post]))))
    av = np.array([a for _, a in avs])
    out('     range %+.3f (%s) to %+.3f (%s); all negative: %s'
        % (av.min(), avs[av.argmin()][0], av.max(), avs[av.argmax()][0], bool((av < 0).all())))
    out('  randomisation inference: increase histories permuted across countries, %d draws' % N_RI)
    w0, a0, nr, p_w, p_a = ri(D, inc, cols)
    out('     joint post chi2 %.2f: p %.3f | average post %+.3f: one-sided p %.3f | usable draws %d'
        % (w0, p_w, a0, p_a, nr))

    head('4. Mechanism and negative-control checks')
    rows = []
    for _, r in D.iterrows():
        L = [x for x in inc.get(r.ISO3, []) if x <= r.Year]
        if not L:
            rows.append(0.0); continue
        v_t = r['GHSL50_volume_at_event_year']
        v_a = interp_v(r, max(L[-1], 1975))
        rows.append(max(0.0, (v_t - v_a) / v_t) if v_t > 0 else np.nan)
    D['post_code_share'] = rows
    out('  post-code share: mean %.3f; correlation with design class %+.3f'
        % (D.post_code_share.mean(), D[['post_code_share', M2]].corr().iloc[0, 1]))
    for xs, lab in [([T, M1] + HZ + ['post_code_share'], 'share alone, country + period FE'),
                    ([T, M1, M2] + HZ + ['post_code_share'], 'share with design class, country + period FE')]:
        ff = fe_fit(D, Y, xs, ('ISO3', 'period5'))
        msg = '  %-46s share %+.3f (p %.3f)' % (lab, coef(ff, 'post_code_share')[0], coef(ff, 'post_code_share')[2])
        if M2 in xs:
            msg += '  class %+.3f (p %.3f)' % (coef(ff, M2)[0], coef(ff, M2)[2])
        out(msg)

    head('5. Measurement and specification checks')
    for v, lab in [('ln_pop_mmi6', 'exposure = population inside MMI VI')]:
        dd = D.dropna(subset=[v]).reset_index(drop=True)
        r = cl(dd, [T, v, M2] + HZ)
        out('  %-46s b1 %+.3f (p %.3f)  b2 %+.3f (p %.3f)  N %d G %d'
            % (lab, r.params[v], r.pvalues[v], r.params[M2], r.pvalues[M2], len(dd), dd.ISO3.nunique()))
    D['ln_pop_mmi7'] = np.log(pd.to_numeric(D.Pop_Exposed_MMI7plus, errors='coerce').where(lambda s: s > 0))
    dd = D.dropna(subset=['ln_pop_mmi7']).reset_index(drop=True)
    r = cl(dd, [T, 'ln_pop_mmi7', M2] + HZ)
    out('  %-46s b1 %+.3f (p %.3f)  b2 %+.3f (p %.3f)  N %d G %d'
        % ('exposure = population inside MMI VII', r.params['ln_pop_mmi7'], r.pvalues['ln_pop_mmi7'],
           r.params[M2], r.pvalues[M2], len(dd), dd.ISO3.nunique()))
    hr = (pd.to_numeric(D.Hr, errors='coerce') + D.Longitude / 15.0) % 24
    D['night'] = ((hr >= 22) | (hr < 6)).astype(float).where(hr.notna())
    dd = D.dropna(subset=['night']).reset_index(drop=True)
    r = cl(dd, [T, M1, M2, 'night'] + HZ)
    out('  %-46s night %+.3f (p %.3f)  b2 %+.3f (p %.3f)  N %d'
        % ('local night-time control (22-06 solar)', r.params['night'], r.pvalues['night'],
           r.params[M2], r.pvalues[M2], len(dd)))
    for order in [(M1, M2), (M2, M1)]:
        f1 = E.ols(D, order[0], [T] + HZ)
        f2 = E.ols_cluster(D, order[1], [T, order[0]] + HZ)
        fo = E.ols(D, Y, [T, M1, M2] + HZ)
        a_f, link, a_s = f1.params[T], f2.params[order[0]], f2.params[T]
        bf, bs = fo.params[order[0]], fo.params[order[1]]
        out('  sequential, %s first: first alone %+.3f, chain %+.4f, second alone %+.3f, link %+.3f (cluster p %.3f)'
            % (order[0], a_f * bf, a_f * link * bs, a_s * bs, link, f2.pvalues[order[0]]))
    d75 = D[D.Magnitude >= 7.5].reset_index(drop=True)
    r = E.decompose(d75)
    rc = cl(d75, [T, M1, M2] + HZ)
    out('  Mw >= 7.5 (inclusion independent of consequences): N %d G %d  total %+.3f  exposure %+.3f  '
        'regulation %+.3f  b2 %+.3f (cluster p %.3f)'
        % (r['N'], r['G'], r['tot'], r['exposure'], r['regulation'], rc.params[M2], rc.pvalues[M2]))
    wts = 1.0 / D.groupby('ISO3').ISO3.transform('size')
    rw = E.decompose(D, weights=wts)
    out('  countries weighted equally: total %+.3f exposure %+.3f regulation %+.3f b2 %+.3f (HC3 p %.3f)'
        % (rw['tot'], rw['exposure'], rw['regulation'], rw['b2'], rw['b2_p']))

    out('')
    out('finished in %.1f min' % ((time.time() - t0) / 60))
    with open(os.path.join(OUT, 'V5_REPORT.txt'), 'w') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
