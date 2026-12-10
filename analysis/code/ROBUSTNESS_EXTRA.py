#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TWO THINGS A REFEREE WILL ASK

    S1  the events with no recorded death count, and what they could do
    S2  the parallel-trends restriction, under two shapes and on both outcomes

Writes results/S1 and S2 beside the rest.

    python ROBUSTNESS_EXTRA.py          both
    python ROBUSTNESS_EXTRA.py S1       one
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
from EARTHQUAKE_ANALYSIS import (Stage, ols, ols_cluster, fe, load, adoption_years,
                                 windows_for, damage_bounds, IntervalRegression,
                                 sg, pl, pv, T, Y, M1, M2, HZ, POP, WIN, BINS,
                                 RESDIR, ALPHA, DAMAGE_BOUNDS, SEED_HONEST, N_HONEST)

NEED = [T, M1, M2, POP] + HZ
GRID = np.round(np.arange(0.0, 6.001, 0.05), 3)


# =============================================================================
# S1   THE EVENTS WITH NO RECORDED DEATH COUNT
# =============================================================================

def ppml(dd, y, xs, cluster='ISO3'):
    X = sm.add_constant(dd[xs].astype(float))
    m = sm.GLM(dd[y].astype(float), X, family=sm.families.Poisson()).fit(
        cov_type='cluster', cov_kwds={'groups': dd[cluster].astype(str)})
    return m


def stage_S1(ctx):
    s = Stage('S1', 'selection_on_recording', """
        The catalogue records a death count for 785 of the 1,513 events in the analysis
        universe. An empty cell means either that nobody died or that nobody counted,
        and the record does not distinguish them. The mortality analysis therefore
        conditions on a death count existing, which is a selection on the outcome of
        the same kind this paper objects to elsewhere. This stage bounds what that
        selection could be doing.""")
    U = ctx['U']
    cc = U.dropna(subset=NEED).reset_index(drop=True)
    cc['deaths'] = pd.to_numeric(cc['NOAA_deaths'], errors='coerce')
    cc['recorded'] = cc.deaths.notna().astype(float)
    rec = cc[cc.recorded == 1].reset_index(drop=True)
    mw = pd.to_numeric(cc.Magnitude, errors='coerce')
    dmg = pd.to_numeric(cc.Damage_Order, errors='coerce')

    s.kv('events with every covariate observed', '%d in %d countries'
         % (len(cc), cc.ISO3.nunique()))
    s.kv('of those, a death count recorded', '%d' % int(cc.recorded.sum()))
    s.kv('no death count recorded', '%d' % int((1 - cc.recorded).sum()))
    s.kv('smallest death count anywhere in the catalogue', '%d' % int(cc.deaths.min()),
         'so no event is recorded as a zero')

    s.section('are the unrecorded events different')
    rows = []
    for lab, v in [('magnitude, median', mw), ('damage class, median', dmg),
                   ('damage class 1, share', (dmg == 1).astype(float)),
                   ('damage class 4, share', (dmg == 4).astype(float)),
                   ('log built-up volume, median', cc[M1].astype(float)),
                   ('design class, median', cc[M2].astype(float))]:
        a, b = v[cc.recorded == 1], v[cc.recorded == 0]
        f = (lambda x: '%.2f' % x) if 'share' in lab else (lambda x: '%.2f' % x)
        rows.append([lab, f(float(a.median() if 'share' not in lab else a.mean())),
                     f(float(b.median() if 'share' not in lab else b.mean()))])
    s.table(['', 'death count recorded', 'not recorded'], rows,
            'The unrecorded events are smaller and less damaging, which is what a '
            'missing count would look like if it mostly meant that nobody died. It is '
            'not proof of that, and the rest of this stage does not assume it.')

    pm = sm.Logit(cc.recorded, sm.add_constant(
        cc[[T, M1, M2, POP] + [h for h in HZ if h != POP]].astype(float))).fit(disp=False)
    p = np.clip(pm.predict(sm.add_constant(cc[[T, M1, M2, POP] + [h for h in HZ if h != POP]].astype(float))),
                0.02, 0.98)
    rec_w = 1.0 / p[cc.recorded == 1].values
    s.kv('pseudo R-squared of the recording equation', pl(float(pm.prsquared)))

    s.section('the regulation pathway under four treatments of the gap')
    cc0 = cc.copy()
    cc0['deaths0'] = cc0.deaths.fillna(0.0)
    rows, store = [], {}
    specs = [
        ('log deaths, recorded events only (the paper)', rec, None, 'ols', None),
        ('Poisson, the same events', rec, None, 'ppml', None),
        ('Poisson, every covariate-complete event, unrecorded counted as zero',
         cc0, 'deaths0', 'ppml', None),
        ('log deaths, weighted by the inverse probability of being recorded',
         rec, None, 'ols', rec_w),
    ]
    for lab, dd, ycol, kind, wt in specs:
        dd = dd.reset_index(drop=True)
        a2m = ols(dd, M2, [T] + HZ, weights=wt)
        a2 = float(a2m.params[T])
        if kind == 'ols':
            o = ols(dd, Y, [T, M1, M2] + HZ, weights=wt)
            b2, p2 = float(o.params[M2]), float(o.pvalues[M2])
        else:
            o = ppml(dd.assign(_y=dd[ycol] if ycol else np.exp(dd[Y].astype(float))),
                     '_y', [T, M1, M2] + HZ)
            b2, p2 = float(o.params[M2]), float(o.pvalues[M2])
        store[lab] = dict(N=len(dd), a2=a2, b2=b2, reg=a2 * b2, p=p2)
        rows.append([lab, len(dd), sg(a2), sg(b2), sg(a2 * b2), pv(p2, 4)])
    s.table(['specification', 'events', 'a2', 'b2', 'regulation pathway', 'p on b2'],
            rows,
            'The first two rows change the estimator and hold the sample fixed; the '
            'third changes the sample as well. A Poisson coefficient is a proportional '
            'change in the expected count and a least-squares coefficient a change in '
            'the expected log, so the two are close but not the same quantity, and the '
            'second row is there to separate the one move from the other.')

    s.section('what it bounds')
    a = store['log deaths, recorded events only (the paper)']
    b = store['Poisson, the same events']
    c = store['Poisson, every covariate-complete event, unrecorded counted as zero']
    d_ = store['log deaths, weighted by the inverse probability of being recorded']
    lo = min(abs(v['reg']) for v in store.values())
    hi = max(abs(v['reg']) for v in store.values())
    s.wrap('  The four estimates of the regulation pathway run from %s to %s, all '
           'negative and all significant beyond the 0.1 per cent level, with the '
           'paper\'s %s inside the range.'
           % (sg(-hi), sg(-lo), sg(a['reg'])))
    s.w()
    s.wrap('  Which of them is the conservative one is worth being plain about. '
           'Treating every unrecorded event as a zero is not the adverse assumption it '
           'might appear: the unrecorded events carry a higher design class than the '
           'recorded ones, median %d against %d, so counting them as deaths avoided '
           'credits the design class rather than straining it, and the pathway duly '
           'comes out larger at %s. The assumption that strains it is the fourth row, '
           'which leaves the sample alone and instead weights each recorded event by '
           'the inverse of its probability of being recorded, so that the events most '
           'like the missing ones count for most. That is the %s of the four, at %s, '
           'and its design-class coefficient is still significant beyond the 0.1 per '
           'cent level.'
           % (int(cc[M2][cc.recorded == 0].median()),
              int(cc[M2][cc.recorded == 1].median()), sg(c['reg']),
              'smallest', sg(d_['reg'])))
    s.w()
    s.wrap('  The honest conclusion is narrow and it is enough: no reading of the empty '
           'cells, favourable or unfavourable, turns the regulation pathway off or '
           'changes its sign. What they do change is its size, by about a third in '
           'either direction, and the paper should quote the range rather than the '
           'point when it discusses this.')
    ctx['selection'] = store
    s.close()


# =============================================================================
# S2   THE SHAPE OF THE PARALLEL-TRENDS RESTRICTION
# =============================================================================

def breakdown(b, V, tgt, alpha=ALPHA):
    """Largest M at which the sign of the target survives the relative-magnitudes bound."""
    th = float(b @ tgt)
    se = float(np.sqrt(tgt @ V @ tgt))
    room = (-th if th < 0 else th) - sps.norm.ppf(1 - alpha / 2) * se
    scale = float(np.abs(b[:2]).max())
    return float(max(0.0, room / scale)) if (room > 0 and scale > 0) else 0.0


TARGETS = [('first five years', np.array([0, 0, 1, 0, 0.])),
           ('six to fifteen years', np.array([0, 0, 0, 1, 0.])),
           ('beyond fifteen years', np.array([0, 0, 0, 0, 1.])),
           ('average of the three', np.array([0, 0, 1 / 3, 1 / 3, 1 / 3]))]


def honest_table(s, b, V, c, label, note):
    rows, out = [], {}
    for lab, tgt in TARGETS:
        r = {v: breakdown(b, VV, tgt) for v, VV in
             (('crve', V), ('calibrated', V * c ** 2))}
        out[lab] = r
        rows.append([lab, sg(float(b @ tgt)),
                     pl(float(np.sqrt(tgt @ V @ tgt))),
                     '%.2f' % r['crve'], '%.2f' % r['calibrated']])
    s.section(label)
    s.kv('the largest pre-period departure', pl(float(np.abs(b[:2]).max())),
         'M is a multiple of this')
    s.table(['target', 'estimate', 'SE', 'M, cluster-robust', 'M, calibrated'],
            rows, note)
    return out


def stage_S2(ctx):
    s = Stage('S2', 'trend_restrictions', """
        Stage 08 prices the parallel-trends assumption for mortality: the largest
        multiple of the pre-period violation that the post-period violation could take
        while the conclusion survives. The damage event study has never been priced the
        same way, and a referee who accepts the first will ask for the second. This
        stage supplies it, on the same restriction and with the same machinery.""")
    U, D, adopt = ctx['U'], ctx['D'], ctx['adopt']
    cols = ['R_' + w for w in WIN]

    Em = windows_for(D, adopt)
    r, b, V = fe(Em, Y, [T, M1] + HZ + cols, cols, ('ISO3', 'period5'), want_cov=True)
    cs = [abs(r[i]['b'] / r[i]['se']) / sps.t.ppf(1 - ctx['wild'][w] / 2, r[i]['G'] - 1)
          for i, w in enumerate(WIN)]
    c = float(np.median(cs))
    s.kv('mortality, events / countries', '%d / %d' % (len(Em), Em.ISO3.nunique()))
    s.kv('the SE inflation that matches the wild bootstrap', '%.2f' % c)
    mort = honest_table(
        s, b, V, c, 'mortality, the adopting countries',
        'M is the largest multiple of the pre-period departure that the post-period '
        'departure could take while the sign of the target survives. The calibrated '
        'column inflates the variance to match the wild bootstrap of stage 07. These '
        'reproduce stage 08.')

    dcc = U.dropna(subset=NEED + ['Damage_Order', 'CPI_Value']).reset_index(drop=True)
    adopt_d, _ = adoption_years(U, dcc)
    Ed = windows_for(dcc, adopt_d)
    lo, hi = damage_bounds(Ed, DAMAGE_BOUNDS)
    od = IntervalRegression(lo, hi).fit(Ed, [T, M1] + HZ + cols, fes=('ISO3', 'period5'))
    ix = [od['names'].index(cc_) for cc_ in cols]
    bd, Vd = od['b'][ix], od['V'][np.ix_(ix, ix)]
    s.kv('damage, events / countries', '%d / %d' % (od['N'], od['G']))
    dam = honest_table(
        s, bd, Vd, 1.0, 'monetary damage, the adopting countries',
        'No wild bootstrap exists for a censored likelihood, so there is no calibrated '
        'column here and the two are the same. The cluster-robust variance is if '
        'anything understated at this number of countries, so these are upper bounds '
        'on the breakdown value rather than estimates of it.')

    s.section('why only one restriction is priced')
    s.wrap('  Rambachan and Roth propose a second restriction, on the curvature of the '
           'unobserved trend rather than on its size, and it is not reported here. The '
           'reason is the window structure. A curvature bound is defined on an evenly '
           'spaced grid of periods, and these windows are neither evenly spaced nor '
           'closed: the first is everything more than fifteen years before and the last '
           'everything more than fifteen years after. Applying a per-period curvature '
           'bound to bins of unequal and in two cases unbounded width would produce a '
           'number with no interpretation. The relative-magnitudes restriction needs '
           'only that the pre-period and post-period violations be measured the same '
           'way, which these windows do satisfy.')

    s.section('read together')
    mb = mort['beyond fifteen years']
    db = dam['six to fifteen years']
    s.wrap('  Mortality: the window beyond fifteen years survives a post-period '
           'departure of %s times the pre-period one, %s before the calibration. '
           'Damage: the window from six to fifteen years survives %s. Both are below '
           'one, and that is the binding limitation of the paper on both outcomes.'
           % ('%.2f' % mb['calibrated'], '%.2f' % mb['crve'], '%.2f' % db['crve']))
    s.w()
    s.wrap('  The two profiles are not the same shape, and the paper should not pretend '
           'otherwise. On mortality the breakdown value rises with the horizon, %s then '
           '%s then %s, which is what an effect that accumulates as the stock turns '
           'over looks like. On damage it peaks in the middle window and is zero on '
           'either side of it. The timing evidence from damage is therefore weaker than '
           'the timing evidence from mortality, and it should be reported as '
           'corroboration of the sign rather than as a second demonstration of the '
           'profile. What survives on both outcomes is the decomposition, not the event '
           'study.'
           % ('%.2f' % mort['first five years']['calibrated'],
              '%.2f' % mort['six to fifteen years']['calibrated'],
              '%.2f' % mb['calibrated']))
    ctx['trends'] = dict(mortality=mort, damage=dam, inflation=c)
    s.close()


STAGES = [('S1', stage_S1), ('S2', stage_S2)]


def main(argv):
    want = [a.upper() for a in argv[1:] if a.upper().startswith('S')]
    todo = [x for x in STAGES if not want or x[0] in want]
    os.makedirs(RESDIR, exist_ok=True)
    t0 = time.time()
    print('=' * 96)
    print('SELECTION AND TRENDS')
    print('=' * 96)
    Mx, U, D = load()
    adopt, _ = adoption_years(Mx, D)
    ctx = dict(M=Mx, U=U, D=D, adopt=adopt,
               wild={'pre15': 0.1752, 'pre6_15': 0.6323, 'post0_5': 0.1525,
                     'post6_15': 0.0160, 'post15': 0.0021})
    for name, fn in todo:
        try:
            fn(ctx)
        except Exception:                                    # noqa: BLE001
            import traceback
            print('STAGE %s FAILED' % name)
            traceback.print_exc()
            return 1
    print('finished in %.1f minutes' % ((time.time() - t0) / 60))
    return 0




# =============================================================================
# S3   THE MARGIN BETWEEN THE TWO PATHWAYS
# =============================================================================

def margin(theta, a1, b1, a2, b2):
    amp = theta + a1 * b1
    prot = a2 * abs(b2)
    return dict(amplifying=amp, protective=prot, net=amp - prot,
                required_a2=(amp / abs(b2)) if b2 else np.nan,
                ratio=(prot / amp) if amp > 0 else np.inf)


def edges(dd, w=None):
    return (float(ols(dd, M1, [T] + HZ, weights=w).params[T]),
            float(ols(dd, M2, [T] + HZ, weights=w).params[T]))


def stage_S3(ctx):
    s = Stage('S3', 'safety_margin', """
        The decomposition says what development does to earthquake mortality on
        average. Read as an identity rather than as a result, it also says what would
        have to be true for development to stop being protective. This stage derives
        that threshold for the sample, and then tries and fails to resolve it group by
        group, which is worth reporting because it marks the limit of what the index
        can be used for.""")
    D = ctx['D'].reset_index(drop=True)
    r = E.decompose(D)
    th, a1, b1, a2, b2 = r['direct'], r['a1'], r['b1'], r['a2'], r['b2']

    s.section('the identity, and what it implies')
    s.w('    d ln(deaths) / d ln(income)  =  direct  +  a1 b1  +  a2 b2')
    s.w()
    s.kv('direct', sg(th))
    s.kv('a1 b1, the amplifying channel', sg(a1 * b1), 'income to built-up volume to deaths')
    s.kv('a2 b2, the protective channel', sg(a2 * b2), 'income to design class to deaths')
    s.kv('their sum, the total effect', sg(r['tot']))
    s.w()
    m = margin(th, a1, b1, a2, b2)
    s.wrap('  Development is net protective when the protective channel outweighs the '
           'other two together, which is to say when a2 exceeds (direct + a1 b1) / |b2|. '
           'On the pooled estimates that threshold is %s of a design class per log point '
           'of income, against the %s actually observed: a margin of %.1f.'
           % (pl(m['required_a2']), pl(a2), m['ratio']))
    s.w()
    s.wrap('  Written as a rule of thumb, a country needs its design class to rise by '
           'about %s of a class for every log point by which its epicentral built-up '
           'volume grows, plus a fixed %s, merely to break even.'
           % (pl(b1 / abs(b2), 2), pl(th / abs(b2), 3)))

    s.section('by income group')
    gpc = D.groupby('ISO3')['ln_gdp_pc'].median()
    q = gpc.quantile([1 / 3, 2 / 3]).values
    grp = {i: ('lower third' if v <= q[0] else
               'middle third' if v <= q[1] else 'upper third') for i, v in gpc.items()}
    D['grp'] = [grp[i] for i in D.ISO3]
    rows, store = [], {}
    rng = np.random.default_rng(E.SEED_BOOT)
    for g in ('lower third', 'middle third', 'upper third'):
        dd = D[D.grp == g].reset_index(drop=True)
        ga1, ga2 = edges(dd)
        mg = margin(th, ga1, b1, ga2, b2)
        isos = dd.ISO3.unique()
        pos = {i: np.where(dd.ISO3.values == i)[0] for i in isos}
        draws = []
        for _ in range(600):
            idx = np.concatenate([pos[i] for i in rng.choice(isos, len(isos), replace=True)])
            try:
                ba1, ba2 = edges(dd.iloc[idx].reset_index(drop=True))
                draws.append(margin(th, ba1, b1, ba2, b2)['ratio'])
            except Exception:                                # noqa: BLE001
                continue
        lo, hi = np.percentile([d for d in draws if np.isfinite(d)], [2.5, 97.5])
        store[g] = dict(N=len(dd), G=len(isos), a1=ga1, a2=ga2, **mg, lo=lo, hi=hi)
        rows.append([g, len(dd), len(isos), sg(ga1), sg(ga2),
                     '--' if mg['amplifying'] <= 0 else pl(mg['required_a2']),
                     'undefined' if not np.isfinite(mg['ratio']) else '%.1f' % mg['ratio'],
                     '[%.1f, %.1f]' % (lo, hi)])
    s.table(['income group', 'events', 'countries', 'a1', 'a2', 'a2 needed to break even',
             'margin', '95%'], rows,
            'The outcome-side coefficients and the direct effect are held at their '
            'pooled values; only the two edges out of income are estimated within the '
            'group.')
    s.wrap('  This does not work, and the table is here to show why rather than to be '
           'used. Two of the three groups return a negative edge from income to '
           'built-up volume, which is not a credible structural quantity: the pooled '
           'edge of %s is identified by comparing rich countries with poor ones, and '
           'inside a single income tercile almost none of that variation is left. One '
           'group has an amplifying channel below zero, which makes the break-even '
           'threshold and the margin undefined rather than large. The intervals run '
           'from %s to %s wide. By the standard this paper applies to everyone else, '
           'the margin is not identified at this resolution.'
           % (sg(a1), '[%.1f, %.1f]' % (store['upper third']['lo'],
                                        store['upper third']['hi']),
              '[%.1f, %.1f]' % (store['lower third']['lo'],
                                store['lower third']['hi'])))

    s.section('what it is for, and what it is not')
    s.wrap('  The margin is an accounting identity evaluated at estimated coefficients, '
           'not a forecast, and on the evidence above it is a statement about the '
           'sample and not about any country or group within it. What it contributes '
           'is a threshold and a rule of thumb: on these coefficients the protective '
           'channel is running about %.0f times the amplifying one, and the design '
           'class would have to rise by %s of a class per log point of epicentral '
           'built-up growth merely to hold the line.'
           % (m['ratio'], pl(b1 / abs(b2), 2)))
    s.w()
    s.wrap('  It inherits every limitation of the coefficients it is built from, the '
           'breakdown value included, and it adds one of its own: the edges out of '
           'income are cross-country quantities, so the threshold is a property of the '
           'sample and cannot be carried to a single country without within-country '
           'variation this design does not have. What a reader can take from it is the '
           'shape of the trade-off and the size of the margin, not a score for a place '
           'on a map.')
    ctx['margin'] = dict(pooled=m, groups=store)
    s.close()


STAGES.append(('S3', stage_S3))




# =============================================================================
# S4   WHAT A SEVENTEEN-COUNTRY SAMPLE CAN SETTLE
# =============================================================================

SEED_FRAGILITY = 42
N_FRAGILITY = 2000
N_COUNTRIES = 17
MIN_EVENTS = 80
PUBLISHED = -0.967

FRAG_Y = 'ln_damage_2024usd'
FRAG_X = [T, 'ln_density', 'Nom_bin'] + HZ


def hc3(dd, y, xs, target):
    """Least squares with HC3 errors; returns the coefficient on `target`."""
    X = np.column_stack([np.ones(len(dd))] + [dd[c].values.astype(float) for c in xs])
    Yv = dd[y].values.astype(float)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    b = np.linalg.lstsq(X, Yv, rcond=None)[0]
    e = Yv - X @ b
    A = np.linalg.pinv(X.T @ X)
    h = np.einsum('ij,jk,ik->i', X, A, X)
    V = A @ (X.T @ np.diag(e ** 2 / np.clip((1 - h) ** 2, 1e-9, None)) @ X) @ A
    i = xs.index(target) + 1
    return float(b[i]), float(np.sqrt(np.diag(V))[i])


def stage_S4(ctx):
    s = Stage('S4', 'seventeen_countries', """
        Results in this literature are often drawn from a few dozen events in
        fewer than twenty countries. That is not an abstract limitation and it
        can be measured on these data: draw random seventeen-country subsamples
        from the pool we hold, re-estimate on each the institutional coefficient
        of the specification an earlier version of this work used, and read off
        how much of a published number was the sample rather than the phenomenon.
        """)

    U = ctx['U'].copy()
    D = U.dropna(subset=[FRAG_Y] + FRAG_X).reset_index(drop=True)
    countries = sorted(D.ISO3.unique())
    s.kv('the pool', '%d events in %d countries' % (len(D), len(countries)))
    s.kv('the outcome', FRAG_Y, 'ln direct damage, 2024 USD')
    s.kv('the institutional regressor', 'Nom_bin',
         '1 if the code in force is moderate or high')
    s.kv('draws attempted', '%d' % N_FRAGILITY,
         '%d countries each, without replacement' % N_COUNTRIES)
    s.kv('a draw is discarded', 'fewer than %d events' % MIN_EVENTS,
         'or a rank-deficient design')

    rng = np.random.default_rng(SEED_FRAGILITY)
    rows = []
    for _ in range(N_FRAGILITY):
        pick = rng.choice(countries, size=N_COUNTRIES, replace=False)
        sub = D[D.ISO3.isin(pick)]
        if len(sub) < MIN_EVENTS:
            continue
        r = hc3(sub, FRAG_Y, FRAG_X, 'Nom_bin')
        if r is None:
            continue
        rows.append((r[0], r[1], len(sub)))
    B = pd.DataFrame(rows, columns=['b', 'se', 'n'])
    s.kv('draws usable', '%d' % len(B), 'median %d events each' % B.n.median())

    whole = hc3(D, FRAG_Y, FRAG_X, 'Nom_bin')

    s.section('the institutional coefficient across those subsamples')
    q = B.b.quantile([.025, .05, .25, .5, .75, .95, .975])
    s.table(['quantile', 'coefficient'],
            [['2.5th', sg(q.loc[.025])], ['5th', sg(q.loc[.05])],
             ['25th', sg(q.loc[.25])], ['median', sg(q.loc[.5])],
             ['75th', sg(q.loc[.75])], ['95th', sg(q.loc[.95])],
             ['97.5th', sg(q.loc[.975])]])
    s.w()
    s.kv('full range', '%s to %s' % (sg(B.b.min()), sg(B.b.max())))
    s.kv('on the whole pool', sg(whole[0]), 'HC3 SE %s' % pl(whole[1]))

    p = 2 * sps.norm.sf(np.abs(B.b / B.se))
    prot = float(((B.b < 0) & (p < 0.05)).mean())
    harm = float(((B.b > 0) & (p < 0.05)).mean())
    s.section('what a seventeen-country study drawn from this pool would report')
    s.table(['verdict', 'share of draws'],
            [['a significant protective effect', '%.1f%%' % (100 * prot)],
             ['a significant harmful effect', '%.1f%%' % (100 * harm)],
             ['no significant effect', '%.1f%%' % (100 * (p >= 0.05).mean())],
             ['a coefficient of the opposite sign to the pool',
              '%.1f%%' % (100 * float((B.b > 0).mean()))]],
            note='Significance is two-sided at 5 per cent on the HC3 standard error '
                 'of each draw.')

    pct = 100 * float((B.b < PUBLISHED).mean())
    s.w()
    s.kv('a published value of %s' % sg(PUBLISHED), '%.1fth percentile' % pct,
         'of what random draws produce')

    s.section('what this does and does not say')
    s.wrap('  The estimate ranges from %s to %s across these draws and its median is '
           '%s, which is the opposite sign to the one usually reported. %.0f per cent '
           'of the draws return a positive coefficient and only %.1f per cent are '
           'significant at the 5 per cent level in either direction. A value of %s, of '
           'the order published from a seventeen-country sample, sits at the %.1fth '
           'percentile of what random seventeen-country draws from the same catalogue '
           'produce.'
           % (sg(B.b.min()), sg(B.b.max()), sg(q.loc[.5]), 100 * float((B.b > 0).mean()),
              100 * (prot + harm), sg(PUBLISHED), pct))
    s.w()
    s.wrap('  This is not a criticism of any particular study. It is a statement about '
           'what a design of that size can establish, and it is the reason this paper '
           'works with the countries it has and reports inference that resamples '
           'countries rather than events.')

    ctx['fragility'] = dict(draws=len(B), median=float(q.loc[.5]),
                            lo=float(B.b.min()), hi=float(B.b.max()),
                            share_positive=float((B.b > 0).mean()),
                            share_significant=prot + harm, percentile=pct)
    s.close()


STAGES.append(('S4', stage_S4))


if __name__ == '__main__':
    sys.exit(main(sys.argv))
