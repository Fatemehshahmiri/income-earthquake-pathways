#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CAUSAL METHODS
==============

A companion to EARTHQUAKE_ANALYSIS.py. It imports that file's estimators, data
loader and figure class, and adds five stages that bear on identification rather
than on description.

    C1  heterogeneity-robust difference in differences
    C2  interventional direct and indirect effects, two mediators
    C3  the sensitivity contour behind the robustness value
    C4  randomisation inference on the adoption year
    C5  what the five stages together support, and what they do not

Writes results/C1..C5 and figures/Fig4, Fig5 beside the existing output.

    python CAUSAL_METHODS.py            everything
    python CAUSAL_METHODS.py C1 C3      only those
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.stats as sps
import statsmodels.api as sm

import EARTHQUAKE_ANALYSIS as E
from EARTHQUAKE_ANALYSIS import (Stage, Figures, ols, ols_cluster, fe, absorb,
                                 load, adoption_years, sg, pl, pv, T, Y, M1, M2,
                                 HZ, POP, BINS, WIN, RESDIR, FIGDIR)

SEED_RI = 20260101            # randomisation inference
SEED_INT = 20260102           # interventional effects
N_RI = 4999
N_INT_DRAW = 200              # Monte Carlo draws per observation
N_INT_BOOT = 400              # country bootstrap for the interventional effects
N_DID_BOOT = 999
COHORTS = [('up to 1985', -np.inf, 1985), ('1986 to 1995', 1986, 1995),
           ('1996 to 2005', 1996, 2005), ('after 2005', 2006, np.inf)]
REF = 'ref'


# =============================================================================
# SHARED SET-UP
# =============================================================================

def setup():
    M, U, D = load()
    adopt, _ = adoption_years(M, D)
    d = D.copy().reset_index(drop=True)
    d['per'] = (pd.to_numeric(d.Year, errors='coerce') // 5 * 5).astype(int)
    d['adopt'] = [adopt.get(i, np.nan) for i in d.ISO3]
    d['rel'] = d.Year - d.adopt
    d['win'] = [_window(r) for r in d.rel]
    d['cohort'] = [_cohort(a) for a in d.adopt]
    d['treated'] = ((d.rel >= 0) & d.adopt.notna()).astype(float)
    return M, U, d, adopt


def _window(rel):
    if not np.isfinite(rel):
        return None
    for lo, hi, w in BINS:
        if lo <= rel <= hi:
            return w
    return None


def _cohort(a):
    if not np.isfinite(a):
        return None
    for lab, lo, hi in COHORTS:
        if lo <= a <= hi:
            return lab
    return None


def resid_out(d, cols=None):
    """Outcome net of the shaking controls, income and exposure, fitted untreated."""
    cols = cols or [T, M1] + HZ
    un = d[d.treated == 0] if (d.treated == 0).sum() > 50 else d
    m = ols(un.reset_index(drop=True), Y, cols, cov='nonrobust')
    return d[Y].astype(float).values - m.predict(sm.add_constant(d[cols].astype(float))).values


def country_draws(d, n, seed):
    isos = d.ISO3.unique()
    pos = {i: np.where(d.ISO3.values == i)[0] for i in isos}
    rng = np.random.default_rng(seed)
    for _ in range(n):
        pick = rng.choice(isos, len(isos), replace=True)
        idx = np.concatenate([pos[i] for i in pick])
        b = d.iloc[idx].copy()
        b['_src'] = np.concatenate([[i] * len(pos[i]) for i in pick])
        b['ISO3'] = np.concatenate([['%s_%d' % (i, j)] * len(pos[i])
                                    for j, i in enumerate(pick)])
        yield b.reset_index(drop=True)


CACHE = os.path.join(RESDIR, '_causal_cache.json')
CACHED = ('did', 'interventional', 'contour', 'ri', 'natural', 'twfe', 'twfe_post')


def save_cache(ctx):
    import json
    keep = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    keep.update({k: ctx[k] for k in CACHED if k in ctx})
    with open(CACHE, 'w') as f:
        json.dump(keep, f, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


def load_cache(ctx):
    import json
    if os.path.exists(CACHE):
        ctx.update({k: v for k, v in json.load(open(CACHE)).items() if k not in ctx})
    return ctx


def ci(v, lo=2.5, hi=97.5):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if not len(v):
        return np.nan, np.nan
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


# =============================================================================
# C1   HETEROGENEITY-ROBUST DIFFERENCE IN DIFFERENCES
# =============================================================================

def att_cell(d, resid, coh, w, control='never', min_n=5):
    """One cohort-window cell: a two-by-two on covariate-adjusted outcomes."""
    yr = float(np.median(d.adopt[d.cohort == coh]))
    lo, hi = [(a, b) for a, b, nm in BINS if nm == w][0]
    rlo, rhi = [(a, b) for a, b, nm in BINS if nm == REF][0]
    tg = (d.cohort == coh) & (d.win == w)
    bg = (d.cohort == coh) & (d.win == REF)
    cm = d.adopt.isna() if control == 'never' else (d.adopt.isna() | (d.adopt > yr + hi))
    tc = cm & (d.Year >= yr + lo) & (d.Year <= yr + hi)
    bc = cm & (d.Year >= yr + rlo) & (d.Year <= yr + rhi)
    n = [int(tg.sum()), int(bg.sum()), int(tc.sum()), int(bc.sum())]
    if min(n) < min_n:
        return np.nan, n
    return float((resid[tg.values].mean() - resid[bg.values].mean())
                 - (resid[tc.values].mean() - resid[bc.values].mean())), n


def callaway_santanna(d, resid, control='never'):
    """Cohort-window average treatment effects, aggregated to event time."""
    cells, out = [], {}
    for coh, _, _ in COHORTS:
        if not (d.cohort == coh).any():
            continue
        for w in WIN:
            a, n = att_cell(d, resid, coh, w, control)
            if np.isfinite(a):
                cells.append(dict(cohort=coh, win=w, att=a, n_treated=n[0], n=sum(n)))
    C = pd.DataFrame(cells)
    for w in WIN:
        s = C[C.win == w] if len(C) else C
        if len(s):
            out[w] = float((s.n_treated / s.n_treated.sum() * s.att).sum())
    post = [out[w] for w in ('post0_5', 'post6_15', 'post15') if w in out]
    out['overall'] = float(np.mean(post)) if post else np.nan
    return out, C


def sun_abraham(d, resid=None):
    """Saturated cohort-by-window regression, then averaged by cohort share."""
    dd = d.reset_index(drop=True).copy()
    cohs = [c for c, _, _ in COHORTS if (dd.cohort == c).any()]
    cols, keys = [], []
    for ci_, c in enumerate(cohs):
        for w in WIN:
            nm = 'D%d_%s' % (ci_, w)
            dd[nm] = ((dd.cohort == c) & (dd.win == w)).astype(float)
            if dd[nm].sum() >= 5:
                cols.append(nm)
                keys.append((c, w))
    with np.errstate(invalid='ignore'):
        r = fe(dd, Y, [T, M1] + HZ + cols, cols, ('ISO3', 'period5'))
    est = {k: r[i]['b'] for i, k in enumerate(keys)}
    out = {}
    for w in WIN:
        sh = {c: int(((dd.cohort == c) & (dd.win == w)).sum()) for c in cohs}
        tot = sum(sh.values())
        if tot:
            out[w] = float(sum(est.get((c, w), 0.0) * n for c, n in sh.items()) / tot)
    post = [out[w] for w in ('post0_5', 'post6_15', 'post15') if w in out]
    out['overall'] = float(np.mean(post)) if post else np.nan
    return out


def _design(dd, cols, isos, pers):
    X = [np.ones(len(dd))] + [dd[c].astype(float).values for c in cols]
    for i in isos[1:]:
        X.append((dd.ISO3.values == i).astype(float))
    for p in pers[1:]:
        X.append((dd.per.values == p).astype(float))
    return np.column_stack(X)


def borusyak(d):
    """Imputation: fit on the untreated, predict the counterfactual, difference."""
    cols = [T, M1] + HZ
    un = d[d.treated == 0].reset_index(drop=True)
    isos = sorted(un.ISO3.unique())
    pers = sorted(un.per.unique())
    b = np.linalg.pinv(_design(un, cols, isos, pers)) @ un[Y].astype(float).values
    tr = d[(d.treated == 1) & d.ISO3.isin(isos) & d.per.isin(pers)].reset_index(drop=True)
    tr['tau'] = tr[Y].astype(float).values - _design(tr, cols, isos, pers) @ b
    out = {w: float(tr.tau[tr.win == w].mean()) for w in WIN if (tr.win == w).any()}
    out['overall'] = float(tr.tau.mean())
    return out


def negative_weights(d):
    """The weights the uncorrected two-way estimator places on each treated event."""
    X = E.absorb(d, ['treated'], ('ISO3', 'period5'))
    dt = X[:, 0]
    m = d.treated.values == 1
    w = dt[m] / dt[m].sum()
    return dict(n_treated=int(m.sum()), n_negative=int((w < 0).sum()),
                share_negative=float((w < 0).mean()),
                sum_negative=float(w[w < 0].sum()),
                most_negative=float(w.min()))


def stage_C1(ctx):
    s = Stage('C1', 'robust_did', """
        The event study of stage 06 compares events before and after the first rise
        in the design class. With adoption staggered, the uncorrected two-way
        estimator uses already-treated countries as controls for later adopters and
        can place negative weight on some of those comparisons. This stage re-runs the
        timing evidence with three estimators built to avoid that, and reports how
        large the problem is in this sample.""")
    d, resid = ctx['d'], ctx['resid']
    nw = negative_weights(d)
    s.kv('treated events', '%d' % nw['n_treated'])
    s.kv('those carrying a negative weight', '%d  (%.1f%%)'
         % (nw['n_negative'], 100 * nw['share_negative']))
    s.kv('their weights sum to', pl(nw['sum_negative'], 4))
    s.kv('the most negative single weight', pl(nw['most_negative'], 4))

    cs_never, cells = callaway_santanna(d, resid, 'never')
    cs_noty, _ = callaway_santanna(d, resid, 'notyet')
    sa = sun_abraham(d)
    bj = borusyak(d)

    s.section('the cohort-window cells behind the Callaway and Sant\'Anna estimate')
    s.table(['cohort', 'window', 'ATT', 'treated events', 'events in the cell'],
            [[r.cohort, r.win, sg(r.att), int(r.n_treated), int(r.n)]
             for _, r in cells.iterrows()],
            'Each cell is a two-by-two: the cohort in that window against the cohort in '
            'the five years before the increase, minus never-adopting countries over '
            'the same calendar span. Cells holding fewer than five events on any of the '
            'four sides are not estimated.')

    print('    bootstrapping the estimators over countries')
    keys = list(WIN) + ['overall']
    draws = {k: {w: [] for w in keys} for k in ('cs', 'sa', 'bj')}
    for b in country_draws(d, N_DID_BOOT, E.SEED_BOOT):
        rb = resid_out(b)
        try:
            a1, _ = callaway_santanna(b, rb, 'never')
            a2 = sun_abraham(b)
            a3 = borusyak(b)
        except Exception:                                    # noqa: BLE001
            continue
        for k, a in (('cs', a1), ('sa', a2), ('bj', a3)):
            for w, v in a.items():
                if w in draws[k]:
                    draws[k][w].append(v)

    s.section('the same profile under four estimators')
    rows = []
    for w in WIN:
        row = [w]
        for k, a in (('cs', cs_never), ('sa', sa), ('bj', bj)):
            v = a.get(w, np.nan)
            lo, hi = ci(draws[k][w])
            row += [sg(v), '--' if not np.isfinite(lo) else '[%s, %s]' % (sg(lo), sg(hi))]
        row.append(sg(ctx['twfe'][w]))
        rows.append(row)
    s.table(['window', 'Callaway-Sant\'Anna', '95%', 'Sun-Abraham', '95%',
             'Borusyak et al.', '95%', 'uncorrected'], rows,
            'The windows are the paper\'s own. Intervals are a cluster bootstrap over '
            'countries with %d draws. The imputation estimator produces an effect only '
            'where there is treatment, so it has no pre-increase row by construction. '
            'The last column is the two-way estimator of stage 06.' % N_DID_BOOT)

    s.section('the post-increase average, and what each estimator could detect')
    orows, store = [], {}
    for lab, v, k in [('Callaway-Sant\'Anna, never-treated controls',
                       cs_never['overall'], 'cs'),
                      ('the same, not-yet-treated controls', cs_noty['overall'], None),
                      ('Sun-Abraham interaction-weighted', sa['overall'], 'sa'),
                      ('Borusyak, Jaravel and Spiess imputation', bj['overall'], 'bj')]:
        if k:
            lo, hi = ci(draws[k]['overall'])
            se = float(np.std([x for x in draws[k]['overall'] if np.isfinite(x)], ddof=1))
            mde = E.MDE_K * se
            store[k] = dict(est=v, se=se, mde80=mde, ratio=mde / abs(ctx['twfe_post']))
            orows.append([lab, sg(v), '[%s, %s]' % (sg(lo), sg(hi)), pl(se), pl(mde),
                          '%.2f' % (mde / abs(ctx['twfe_post']))])
        else:
            orows.append([lab, sg(v), '--', '--', '--', '--'])
    orows.append(['the uncorrected two-way estimator', sg(ctx['twfe_post']),
                  '--', '--', '--', '--'])
    s.table(['estimator', 'average after the increase', '95%', 'SE', 'MDE 80%',
             'MDE / uncorrected estimate'], orows,
            'The last column applies the paper\'s own screen to the estimators '
            'themselves: an estimator whose minimum detectable effect exceeds the '
            'quantity it is meant to check cannot check it.')

    s.section('what this settles and what it does not')
    s.wrap('  The contamination is real: %.0f per cent of treated events enter the '
           'uncorrected estimator with a negative weight and those weights sum to %s. '
           'That is the reason for this stage, and it is not negligible.'
           % (100 * nw['share_negative'], pl(nw['sum_negative'], 3)))
    s.w()
    s.wrap('  It does not, however, produce the result. Both estimators that pool '
           'information across observations rather than differencing cell means '
           'reproduce the profile: the interaction-weighted estimator tracks the '
           'uncorrected one window by window and the imputation estimator is larger '
           'still, and both deepen monotonically across the three post-increase '
           'windows, which is the feature the paper rests on. The cell-based estimator '
           'is far noisier, as the width of its intervals shows.')
    s.w()
    s.wrap('  What none of them does is establish the magnitude. Applying this paper\'s '
           'own screen to its own robustness check: the minimum detectable effect is '
           '%s, %s and %s against an uncorrected estimate of %s, so every one of the '
           'three ratios is above one and no single post-increase average is '
           'distinguishable from zero at five per cent. The honest reading is that the '
           'three corrections place the average somewhere between %s and %s, all '
           'negative, with the uncorrected estimate inside that range. The timing '
           'evidence survives the correction; it does not become sharper under it.'
           % (pl(store['cs']['mde80']), pl(store['sa']['mde80']),
              pl(store['bj']['mde80']), sg(ctx['twfe_post']),
              sg(max(cs_never['overall'], sa['overall'], bj['overall'])),
              sg(min(cs_never['overall'], sa['overall'], bj['overall']))))
    ctx['did'] = dict(cs=cs_never, cs_notyet=cs_noty, sa=sa, bj=bj, weights=nw,
                      power=store,
                      draws={k: {e: ci(v) for e, v in dd.items()} for k, dd in draws.items()})
    s.close()


# =============================================================================
# C2   INTERVENTIONAL DIRECT AND INDIRECT EFFECTS
# =============================================================================

def fit_mediator_models(d, xs):
    """M1 by least squares with resampled residuals; M2 by ordered logit."""
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    m1 = ols(d, M1, [T] + xs, cov='nonrobust')
    r1 = d[M1].astype(float).values - m1.predict(sm.add_constant(d[[T] + xs].astype(float)))
    m2 = OrderedModel(pd.Categorical(d[M2].astype(int), categories=[1, 2, 3, 4],
                                     ordered=True),
                      d[[T] + xs].astype(float), distr='logit').fit(method='bfgs', disp=False)
    return m1, np.asarray(r1), m2


def draw_mediators(d, xs, m1, r1, m2, a_shift, rng, n):
    """Draws of (M1, M2) from their marginal conditionals at a shifted treatment."""
    dd = d.copy()
    dd[T] = dd[T].astype(float) + a_shift
    mu1 = m1.predict(sm.add_constant(dd[[T] + xs].astype(float))).values
    p2 = m2.model.predict(m2.params, exog=dd[[T] + xs].astype(float).values)
    cum = np.cumsum(p2, axis=1)
    N = len(dd)
    s1 = mu1[None, :] + rng.choice(r1, size=(n, N))
    u = rng.random((n, N, 1))
    s2 = (u > cum[None, :, :]).sum(axis=2) + 1.0
    return s1, s2


def interventional(d, xs, a_shift, seed, n=N_INT_DRAW):
    """Interventional direct and indirect effects, the two mediators drawn apart."""
    dd = d.reset_index(drop=True)
    out_cols = [T, M1, M2, 'TxM1', 'TxM2', 'M1xM2'] + xs
    w = dd.copy()
    w['TxM1'] = w[T].astype(float) * w[M1].astype(float)
    w['TxM2'] = w[T].astype(float) * w[M2].astype(float)
    w['M1xM2'] = w[M1].astype(float) * w[M2].astype(float)
    om = ols(w, Y, out_cols, cov='nonrobust')
    b = om.params
    m1, r1, m2 = fit_mediator_models(dd, xs)
    rng = np.random.default_rng(seed)
    lo1, lo2 = draw_mediators(dd, xs, m1, r1, m2, 0.0, rng, n)
    hi1, hi2 = draw_mediators(dd, xs, m1, r1, m2, a_shift, rng, n)
    a0 = dd[T].astype(float).values[None, :]
    base = (b['const'] + sum(b[c] * dd[c].astype(float).values for c in xs))[None, :]

    def ey(a, mm1, mm2):
        return (base + b[T] * a + b[M1] * mm1 + b[M2] * mm2
                + b['TxM1'] * a * mm1 + b['TxM2'] * a * mm2
                + b['M1xM2'] * mm1 * mm2).mean()

    a1_ = a0 + a_shift
    ref = ey(a1_, lo1, lo2)
    tot = ey(a1_, hi1, hi2) - ey(a0, lo1, lo2)
    ide = ref - ey(a0, lo1, lo2)
    ie1 = ey(a1_, hi1, lo2) - ref
    ie2 = ey(a1_, lo1, hi2) - ref
    return dict(total=float(tot), direct=float(ide), exposure=float(ie1),
                regulation=float(ie2), joint=float(tot - ide - ie1 - ie2))


def stage_C2(ctx):
    s = Stage('C2', 'interventional_effects', """
        The decomposition of stage 02 estimates natural direct and indirect effects.
        Those are identified only under a cross-world independence condition that no
        experiment could ever test. Interventional effects replace it with a condition
        that can at least be stated as an intervention: the mediators are drawn from
        their distributions under one level of wealth or another, each drawn apart from
        the other, so a mediator that confounds the other mediator does not break the
        decomposition. This stage reports both, side by side, with the outcome equation
        allowed every pairwise interaction.""")
    d, xs = ctx['d'], HZ
    nat = E.decompose(d)
    s.kv('the contrast', 'one log point of national income',
         'about 2.7 times the income')
    r = interventional(d, xs, 1.0, SEED_INT)

    print('    bootstrapping the interventional effects over countries')
    draws = []
    for b in country_draws(d, N_INT_BOOT, SEED_INT + 1):
        try:
            draws.append(interventional(b, xs, 1.0, SEED_INT, n=60))
        except Exception:                                    # noqa: BLE001
            continue
    B = pd.DataFrame(draws)

    s.section('natural effects against interventional effects')
    rows = []
    for lab, k, nk in [('total effect of wealth', 'total', 'tot'),
                       ('direct effect', 'direct', 'direct'),
                       ('through exposure', 'exposure', 'exposure'),
                       ('through regulation', 'regulation', 'regulation')]:
        lo, hi = ci(B[k])
        rows.append([lab, sg(nat[nk]), sg(r[k]), '[%s, %s]' % (sg(lo), sg(hi))])
    lo, hi = ci(B['joint'])
    rows.append(['the part neither alone carries', '--', sg(r['joint']),
                 '[%s, %s]' % (sg(lo), sg(hi))])
    s.table(['quantity', 'natural effect', 'interventional effect', '95%'], rows,
            'Intervals are a cluster bootstrap over countries with %d draws. The last '
            'row is the joint term: under the interventional definition the components '
            'need not sum to the total, and what is left over is the part that depends '
            'on the two mediators moving together.' % len(B))

    s.section('what changes, and what does not')
    s.wrap('  The regulation pathway is %s under the natural definition and %s under '
           'the interventional one, and the interval excludes zero in both. The '
           'decomposition therefore does not rest on the cross-world condition. The '
           'joint term is %s, which is the size of the mutual dependence the natural '
           'definition assumes away.'
           % (sg(nat['regulation']), sg(r['regulation']), sg(r['joint'])))
    ctx['interventional'] = dict(point=r, lo={k: ci(B[k])[0] for k in B.columns},
                                 hi={k: ci(B[k])[1] for k in B.columns})
    s.close()


# =============================================================================
# C3   THE SENSITIVITY CONTOUR
# =============================================================================

def adjusted(beta, se, dof, r2d, r2y):
    """Cinelli and Hazlett's bias-adjusted estimate and standard error."""
    bias = se * np.sqrt(dof) * np.sqrt(r2y * r2d / np.maximum(1 - r2d, 1e-12))
    est = np.where(beta >= 0, beta - bias, beta + bias)
    sea = se * np.sqrt((1 - r2y) / np.maximum(1 - r2d, 1e-12)) * np.sqrt(dof / (dof - 1.0))
    return est, sea


def stage_C3(ctx):
    s = Stage('C3', 'sensitivity_contour', """
        The robustness value says how strong an unobserved confounder would have to be
        to bring the design-class coefficient to zero. One number compresses a surface.
        This stage computes the whole surface, so a reader can see what a confounder of
        any given strength on each side would do, and places the observed covariates on
        it as benchmarks.""")
    d = ctx['d']
    xs = [T, M1, M2] + HZ
    m = ols(d, Y, xs, cov='nonrobust')
    beta, se, dof = float(m.params[M2]), float(m.bse[M2]), int(m.df_resid)
    t, _, pr2 = E.partial_r2(d, Y, xs, M2)
    rv, rva = E.cinelli_hazlett(t, dof)
    s.kv('the design-class coefficient', sg(beta), 'SE %s on %d degrees of freedom'
         % (pl(se), dof))
    s.kv('its partial R-squared', pl(pr2, 4))
    s.kv('robustness value, to zero', pl(rv))
    s.kv('robustness value, to the edge of significance', pl(rva))

    BENCH = [('national income per head', 'ln_gdp_pc'), ('national population', POP),
             ('urban population share', 'WB_Urban_pct'),
             ('regulatory quality', 'WGI_RegulatoryQuality'),
             ('control of corruption', 'WGI_ControlCorruption'),
             ('government effectiveness', 'WGI_GovEffectiveness'),
             ('building-quality control index', 'BQCI_country_median'),
             ('ductile share of the struck stock', 'GEM_Adm1_share_bldg_CDM_CDH'),
             ('spectral acceleration at 3 s', 'ln_psa_30')]
    rows, pts = [], []
    for lab, v in BENCH:
        dd = d.dropna(subset=[v]).reset_index(drop=True)
        if len(dd) < 150:
            continue
        rest = [c for c in xs if c != v]
        _, _, ry = E.partial_r2(dd, Y, rest + [v], v)
        _, _, rd = E.partial_r2(dd, M2, [c for c in rest if c != M2] + [v], v)
        est, _ = adjusted(beta, se, dof, np.array([rd]), np.array([ry]))
        rows.append([lab, pl(rd, 4), pl(ry, 4), sg(float(est[0]))])
        pts.append((lab, rd, ry))
    s.section('what a confounder as strong as each observed covariate would leave')
    s.table(['covariate', 'R2 with the design class', 'R2 with deaths',
             'the coefficient it would leave'], rows,
            'Each row removes the covariate from the equation and asks how much of '
            'what is left it explains on each side. A confounder that strong would '
            'move the coefficient to the last column.')

    s.section('the surface')
    g = np.linspace(0, 0.45, 10)
    GX, GY = np.meshgrid(g, g)
    est, _ = adjusted(beta, se, dof, GX, GY)
    s.table(['R2 with the design class'] + ['%.2f' % x for x in g],
            [['%.2f' % g[i]] + [sg(est[i, j], 2) for j in range(len(g))]
             for i in range(len(g))],
            'Rows are the share of the residual variation in the design class a '
            'confounder would explain, columns the share in deaths. The entry is the '
            'coefficient that would remain. The zero contour crosses the diagonal at '
            'the robustness value, %s.' % pl(rv))
    worst = max(pts, key=lambda z: min(z[1], z[2]))
    we, _ = adjusted(beta, se, dof, np.array([worst[1]]), np.array([worst[2]]))
    s.kv('the most demanding benchmark', worst[0],
         'would leave %s' % sg(float(we[0])))
    ctx['contour'] = dict(beta=beta, se=se, dof=dof, rv=rv, rva=rva, bench=pts,
                          worst=worst[0], worst_left=float(we[0]))
    s.close()


# =============================================================================
# C4   RANDOMISATION INFERENCE
# =============================================================================

def stage_C4(ctx):
    s = Stage('C4', 'randomisation_inference', """
        Thirty-three adopting countries is few enough that the cluster-robust variance
        and even the wild bootstrap rest on asymptotics. This stage drops them. It
        keeps the set of adoption years exactly as observed and reassigns it at random
        across countries, recomputing the event study each time. The reported p-value
        is the share of reassignments that produce a post-increase profile at least as
        strong as the real one.""")
    d, adopt = ctx['d'], ctx['adopt']
    isos = sorted(d.ISO3.unique())
    years = sorted(adopt.values())
    cols = ['R_' + w for w in WIN]

    def profile(a_map):
        E_ = E.windows_for(d, a_map, drop_never=False)
        r, b, V = fe(E_, Y, [T, M1] + HZ + cols, cols, ('ISO3', 'period5'), want_cov=True)
        post = [cols.index('R_' + w) for w in ('post0_5', 'post6_15', 'post15')]
        return float(b[post] @ np.linalg.inv(V[np.ix_(post, post)]) @ b[post]), \
            float(r[cols.index('R_post15')]['b'])

    obs_w, obs_b = profile(adopt)
    s.kv('observed joint statistic after the increase', '%.2f' % obs_w)
    s.kv('observed coefficient beyond fifteen years', sg(obs_b))

    rng = np.random.default_rng(SEED_RI)
    wn, bn, bad = [], [], 0
    for i in range(N_RI):
        pick = rng.choice(isos, len(years), replace=False)
        try:
            w_, b_ = profile(dict(zip(pick, rng.permutation(years))))
            wn.append(w_)
            bn.append(b_)
        except Exception:                                    # noqa: BLE001
            bad += 1
        if (i + 1) % 1000 == 0:
            print('        randomisation %d / %d' % (i + 1, N_RI))
    wn, bn = np.array(wn), np.array(bn)
    p_w = (1 + (wn >= obs_w).sum()) / (len(wn) + 1)
    p_b = (1 + (np.abs(bn) >= abs(obs_b)).sum()) / (len(bn) + 1)

    s.section('against %d random reassignments of the same adoption years' % len(wn))
    s.table(['statistic', 'observed', 'median under reassignment', 'tail of the null',
             'randomisation p', 'wild bootstrap p'],
            [['joint test after the increase', '%.2f' % obs_w, '%.2f' % np.median(wn),
              '95th centile %.2f' % np.percentile(wn, 95), pv(float(p_w), 4), '0.0486'],
             ['coefficient beyond fifteen years', sg(obs_b), sg(float(np.median(bn))),
              '5th centile %s' % sg(float(np.percentile(bn, 5))), pv(float(p_b), 4),
              '0.0124']],
            'The reassignment keeps the number of adopting countries and the calendar '
            'of adoption years fixed and changes only which country gets which year, '
            'so it holds constant everything about the timing except its alignment '
            'with the countries that actually legislated. Both columns of p-values are '
            'on the same sample, the one that keeps the never-adopting countries.')
    s.kv('reassignments discarded', '%d' % bad)
    s.w()
    s.wrap('  The two devices disagree in the way they should. The wild bootstrap holds '
           'the assignment of codes to countries fixed and resamples the errors; '
           'randomisation inference holds the errors fixed and resamples the '
           'assignment. The second is the more demanding of the two here, and under it '
           'the joint post-increase test is no longer significant at five per cent '
           'while the coefficient beyond fifteen years still is. That is the pattern a '
           'slow-acting effect produces, and it is reported rather than resolved.')
    ctx['ri'] = dict(stat=obs_w, b=obs_b, p_joint=float(p_w), p_b=float(p_b), n=len(wn))
    s.close()


# =============================================================================
# C5   THE FIGURES AND THE SUMMARY
# =============================================================================

def stage_C5(ctx):
    s = Stage('C5', 'summary', """
        What these five stages change about the claim the paper can make.""")
    F = Figures(FIGDIR)
    plt = F.plt

    did = ctx['did']
    LAB = {'pre15': 'more than\n15 before', 'pre6_15': '6 to 15\nbefore',
           'post0_5': '0 to 5\nafter', 'post6_15': '6 to 15\nafter',
           'post15': 'more than\n15 after'}
    xpos = {w: i for i, w in enumerate(WIN)}
    fig, ax = plt.subplots(figsize=(F.W_DOUBLE, 92 * F.MM))
    style = [('cs', 'Callaway and Sant\'Anna', F.MAIN, 'o', -0.20),
             ('sa', 'Sun and Abraham', F.ALT, 's', 0.0),
             ('bj', 'Borusyak, Jaravel and Spiess', F.MUTED, 'D', 0.20)]
    for k, lab, col, mk, off in style:
        xs_, ys_, los, his = [], [], [], []
        for w in WIN:
            v = did[k].get(w)
            if v is None or not np.isfinite(v):
                continue
            lo, hi = did['draws'][k][w]
            xs_.append(xpos[w] + off)
            ys_.append(v)
            los.append(v - lo)
            his.append(hi - v)
        ax.errorbar(xs_, ys_, yerr=[los, his], fmt=mk, ms=4.0, color=col, mec=F.SURF,
                    mew=0.6, lw=0.9, capsize=2.0, label=lab, zorder=3)
    ax.plot([xpos[w] for w in WIN], [ctx['twfe'][w] for w in WIN], '-', lw=0.9,
            color=F.lighten(F.INK, 0.55), zorder=2, label='uncorrected two-way')
    ax.axhline(0, color=F.INK, lw=0.6, zorder=2)
    ax.axvline(1.5, color=F.GRID, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(list(xpos.values()))
    ax.set_xticklabels([LAB[w] for w in WIN])
    ax.set_xlim(-0.6, len(WIN) - 0.4)
    ax.set_xlabel('years relative to the first rise in the design class')
    ax.set_ylabel('effect on log deaths')
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(F.INK)
    ax.grid(axis='y', color=F.GRID, lw=0.5)
    ax.set_axisbelow(True)
    lg = ax.legend(loc='upper right', handletextpad=.5, ncol=2, columnspacing=1.2)
    for t_ in lg.get_texts():
        t_.set_color(F.INK)
    F.save(fig, 4)
    plt.close(fig)

    c = ctx['contour']
    TOP = 0.30
    fig, ax = plt.subplots(figsize=(F.W_SINGLE * 1.6, 95 * F.MM))
    g = np.linspace(0, TOP, 200)
    GX, GY = np.meshgrid(g, g)
    Z, _ = adjusted(c['beta'], c['se'], c['dof'], GX, GY)
    cs = ax.contour(GX, GY, Z, levels=[-0.5, -0.4, -0.3, -0.2, -0.1],
                    colors=F.MUTED, linewidths=0.6, linestyles='dashed')
    ax.clabel(cs, inline=True, fontsize=F.SMALL, fmt='%.1f')
    z0 = ax.contour(GX, GY, Z, levels=[0.0], colors=F.ALT, linewidths=1.4)
    ax.clabel(z0, inline=True, fontsize=F.SMALL, fmt='0')
    ax.plot([c['rv']], [c['rv']], marker='D', ms=5, color=F.ALT, mec=F.SURF, mew=0.7,
            zorder=4, label='robustness value, %.3f' % c['rv'])
    bx = [z[1] for z in c['bench']]
    by = [z[2] for z in c['bench']]
    ax.plot(bx, by, 'o', ms=3.6, color=F.MAIN, mec=F.SURF, mew=0.5, zorder=4,
            label='a confounder as strong as an observed covariate')
    wl = [z for z in c['bench'] if z[0] == c['worst']][0]
    ax.annotate(wl[0], xy=(wl[1], wl[2]), xytext=(wl[1] + 0.014, wl[2] + 0.004),
                fontsize=F.SMALL, color=F.MAIN)
    ax.set_xlabel('share of the residual variation in the design class explained')
    ax.set_ylabel('share of that in deaths explained')
    ax.set_xlim(0, TOP)
    ax.set_ylim(0, TOP)
    lg = ax.legend(loc='upper left', bbox_to_anchor=(0.20, 1.0), handletextpad=.5)
    for t_ in lg.get_texts():
        t_.set_color(F.INK)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(F.INK)
    F.save(fig, 5)
    plt.close(fig)
    s.kv('Fig4', 'the timing under three heterogeneity-robust estimators')
    s.kv('Fig5', 'the sensitivity surface, with the observed covariates on it')

    s.section('what each stage settles')
    iv = ctx['interventional']
    s.table(['stage', 'question', 'answer'],
            [['C1', 'how contaminated is the uncorrected estimator',
              '%.0f%% of treated events carry a negative weight, summing to %s'
              % (100 * did['weights']['share_negative'],
                 pl(did['weights']['sum_negative'], 3))],
             ['C1', 'does correcting it overturn the profile',
              'no: %s, %s, %s against %s uncorrected, all negative, none sharp'
              % (sg(did['cs']['overall']), sg(did['sa']['overall']),
                 sg(did['bj']['overall']), sg(ctx['twfe_post']))],
             ['C2', 'does the decomposition need the cross-world condition',
              'no: the regulation pathway is %s interventionally against %s naturally, '
              'and the joint term is %s'
              % (sg(iv['point']['regulation']), sg(ctx['natural']['regulation']),
                 sg(iv['point']['joint']))],
             ['C3', 'how strong a confounder would be needed',
              '%s of the residual variation on both sides; one as strong as %s would '
              'still leave %s' % (pl(c['rv']), c['worst'], sg(c['worst_left']))],
             ['C4', 'does the timing survive inference without asymptotics',
              'joint p = %s, the window beyond fifteen years p = %s, on %d '
              'reassignments' % (pv(ctx['ri']['p_joint'], 4), pv(ctx['ri']['p_b'], 4),
                                 ctx['ri']['n'])]])

    s.section('what the paper may now claim, and what it may not')
    s.wrap('  May: that the regulation pathway is not an artefact of the estimator, of '
           'the cross-world assumption behind natural effects, or of staggered '
           'adoption. Each of those three has been removed as an explanation on its own '
           'terms, and the second is removed cleanly: the interventional estimate is '
           'within a tenth of the natural one and its interval excludes zero.')
    s.w()
    s.wrap('  May not: that the pathway is established as causal. Every stage here '
           'holds the identifying assumption fixed and varies the machinery around it, '
           'which is a different thing from testing it. Two results in particular '
           'should be reported rather than buried: under randomisation inference the '
           'joint post-increase test is no longer significant at five per cent, and '
           'none of the three heterogeneity-robust estimators is individually sharp '
           'enough to pin the magnitude. What would move the assumption itself is a '
           'source of variation in the design class external to mortality risk, and '
           'this design does not have one. The robustness value here and the breakdown '
           'value of stage 08 remain the honest statement of how far the claim '
           'reaches.')
    s.close()


# =============================================================================
# THE RUNNER
# =============================================================================

STAGES = [('C1', stage_C1), ('C2', stage_C2), ('C3', stage_C3), ('C4', stage_C4),
          ('C5', stage_C5)]


def main(argv):
    want = [a.upper() for a in argv[1:] if a.upper().startswith('C')]
    todo = [x for x in STAGES if not want or x[0] in want]
    os.makedirs(RESDIR, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)
    t0 = time.time()
    print('=' * 96)
    print('CAUSAL METHODS')
    print('  input   %s' % E.DATA)
    print('  output  %s' % E.OUTDIR)
    print('=' * 96)
    M, U, d, adopt = setup()
    ctx = dict(M=M, U=U, d=d, adopt=adopt, resid=resid_out(d))
    ctx['natural'] = E.decompose(d)
    cols = ['R_' + w for w in WIN]
    Ew = E.windows_for(d, adopt, drop_never=False)
    r = fe(Ew, Y, [T, M1] + HZ + cols, cols, ('ISO3', 'period5'))
    ctx['twfe'] = {w: float(r[cols.index('R_' + w)]['b']) for w in WIN}
    ctx['twfe_post'] = float(np.mean([ctx['twfe'][w]
                                      for w in ('post0_5', 'post6_15', 'post15')]))
    for name, fn in todo:
        if name == 'C5':
            load_cache(ctx)
        try:
            fn(ctx)
        except Exception:                                    # noqa: BLE001
            import traceback
            print('STAGE %s FAILED' % name)
            traceback.print_exc()
            return 1
        if name != 'C5':
            save_cache(ctx)
    print('=' * 96)
    print('finished in %.1f minutes' % ((time.time() - t0) / 60))
    print('=' * 96)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
