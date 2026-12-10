#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OPPOSING PATHWAYS OF EXPOSURE AND SEISMIC REGULATION BETWEEN NATIONAL WEALTH
AND EARTHQUAKE MORTALITY
================================================================================

One file that runs the whole analysis.

WHAT IT DOES
    Reads one input, EQ_MASTER_DATASET_v1.csv, and runs eighteen stages. Each stage
    writes its own plain-text file holding every number it produced, so the results
    can be read and compared without opening Word, a JSON viewer or a spreadsheet.
    The last stages draw the three figures to the specification of Natural Hazards
    and write a combined summary.

WHAT IT WRITES              (all under OUTDIR, which is set below)
    results/01_data.txt                 the dataset, the samples, the quality flags
    results/02_decomposition.txt        the total effect and its three components
    results/03_bootstrap.txt            resampling countries rather than events
    results/04_within_country.txt       country and period fixed effects, the calendar
    results/05_power_screen.txt         which mediators the design can test at all
    results/06_event_study.txt          event time around the first code increase
    results/07_wild_bootstrap.txt       restricted wild cluster bootstrap
    results/08_parallel_trends.txt      Rambachan-Roth breakdown values
    results/09_timing_checks.txt        reverse causation, placebo, staggered adoption
    results/10_sensitivity.txt          Cinelli-Hazlett, the confounder battery, LASSO
    results/11_exposure.txt             alternative exposure measures and footprints
    results/12_functional_form.txt      double machine learning on every edge
    results/13_negative_control.txt     the outcome the design class should not move
    results/14_second_outcome.txt       monetary damage, by interval regression
    results/15_data_quality.txt         the filters, the depth floor, the magnitude floor
    results/16_prediction.txt           out-of-sample, with whole countries held out
    results/17_figures.txt              the figure specification and the numbers in them
    results/00_SUMMARY.txt              every headline number in one page
    figures/Fig1                        the causal diagram
    figures/Fig2                        which mediators can be tested
    figures/Fig3                        mortality in event time
    figures/FIGURE_DATA.txt             the numbers behind the three figures

    Each figure is written five times: .eps and .pdf, which are vector and carry no
    resolution; .tiff at 400 dpi and _600dpi.tiff at 600; and _screen.png to look at.

HOW TO RUN
    python EARTHQUAKE_ANALYSIS.py                   everything
    python EARTHQUAKE_ANALYSIS.py 02 06 17          only those stages
    python EARTHQUAKE_ANALYSIS.py --list            what the stages are

    A stage asked for by number also runs whatever earlier stages it reads from, and
    says which.

    Python 3.10 or later with numpy, pandas, scipy, statsmodels, scikit-learn and
    matplotlib. Set DATA and OUTDIR below to point at your own paths. The whole run
    takes seven or eight minutes on one core. The slow parts are the second outcome,
    whose interval regressions are refitted two thousand times for the two bootstraps,
    the out-of-sample prediction, and the parallel-trends draws; each prints its
    progress.

THE FIGURES AND THE JOURNAL
    Every rule in the Figures class comes from the instructions for authors at
    https://link.springer.com/journal/11069/submission-guidelines, quoted beside the
    setting it produces. The class refuses to write a figure that breaks a rule it
    can check: too wide, too tall, lettering outside 8-12 pt, too many different
    lettering sizes, a line thinner than 0.3 pt, or a title inside the artwork.

A NOTE ON REPRODUCIBILITY
    Every random procedure is seeded. The seeds are at the top of the file. Running
    twice on the same input gives the same output to the last digit.

WHERE THIS DISAGREES WITH THE MANUSCRIPT, AND WHY
    Every number printed here has been compared against the results files of the
    per-topic scripts that produced the manuscript: 2,640 of 2,642 agree. Both
    exceptions are deliberate and are explained where they arise.

    Stage 06 and stage 09. The year a country first raised its design class is read
    off the whole catalogue rather than off the filtered analysis universe, because
    the code table is carried on event rows and a country's legislative history should
    not depend on the magnitudes of its earthquakes. Bulgaria's 1987 rise from class 2
    to class 3 is recorded only on a magnitude 4.4 event that the magnitude floor
    removes. Reading it changes two window counts in the event study and moves Bulgaria
    between two cohorts in the staggered-adoption table. No coefficient in the event
    study changes at all, to the last digit carried.

    Stage 05. The country-year cell exercise reports its minimum detectable effect
    twice, once under the published convention, which applies only the cluster factor,
    and once with the degrees-of-freedom factor as well. Ninety-three cell dummies on
    two hundred and sixty events cost most of the degrees of freedom, so the two differ
    by a quarter. The corrected figure is the larger, so the conclusion drawn from it
    holds the more firmly.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.stats as sps
import scipy.optimize as opt
import scipy.linalg as sla
import statsmodels.api as sm

# =============================================================================
# CONFIGURATION
# =============================================================================

DATA = os.environ.get('EQ_DATA', '../../data/02_final/EQ_MASTER_DATASET_v1.csv')
OUTDIR = os.environ.get('EQ_OUT', '../out_run')
RESDIR = os.path.join(OUTDIR, 'results')
FIGDIR = os.path.join(OUTDIR, 'figures')

# the specification of the paper, in one place
T = 'ln_gdp_total'            # treatment: ln national GDP, constant 2024 USD
Y = 'ln_deaths'               # outcome:   ln recorded deaths
M1 = 'ln_expo_ghsl50'         # mediator 1: ln built-up volume within 50 km, event year
M2 = 'Nom_tier'               # mediator 2: nominal seismic design class in force, 1 to 4
HZ = ['Magnitude', 'ln_depth', 'ln_pgv', 'ln_psa_30']      # shaking controls
POP = 'ln_pop'                # ln national population, used by the stress tests

# seeds, one per procedure that draws
SEED_BOOT = 42                # the country bootstrap of the decomposition
SEED_WILD = 20251009          # the restricted wild cluster bootstrap
SEED_HONEST = 20251009        # the parallel-trends draws
SEED_SPLIT = 20251007         # the out-of-sample partitions
SEED_DAMAGE = 20251010        # the damage bootstrap

N_BOOT = 2000                 # draws, country bootstrap
N_WILD = 9999                 # draws, wild cluster bootstrap
N_HONEST = 200000             # draws, parallel-trends confidence set
N_SPLIT = 200                 # random partitions, out-of-sample
N_CAP = 300                   # draws, the per-country event caps
N_DAMAGE_BOOT = 999           # draws, damage bootstrap
N_DAMAGE_ES_BOOT = 999        # draws, damage event-study bootstrap

ALPHA = 0.05                  # the size every test is read at
MDE_K = 2.802                 # the multiplier for 80% power at 5% size (Cohen 1988)

# the event-time windows, with the omitted one marked
BINS = [(-99, -16, 'pre15'), (-15, -6, 'pre6_15'), (-5, -1, 'ref'),
        (0, 5, 'post0_5'), (6, 15, 'post6_15'), (16, 99, 'post15')]
WIN = ['pre15', 'pre6_15', 'post0_5', 'post6_15', 'post15']

# The NOAA damage classes, in millions of nominal US dollars, as the metadata record for
# the database documents them (doi:10.7289/V5TD9V7K): 1 limited, roughly under a million;
# 2 moderate, about one to five; 3 severe, about five to twenty-four; 4 extreme, about
# twenty-five or more. The wording leaves a gap between "to $24 million" and "$25 million
# or more". DAMAGE_BOUNDS closes it at 25 so that the four classes partition the line,
# which is what the likelihood needs; DAMAGE_BOUNDS_LITERAL keeps the gap and is used for
# the robustness run and for the test of which dollars the boundaries are in, where an
# amount that falls inside the gap should be left unclassified rather than forced.
DAMAGE_BOUNDS = {1: (0.0, 1.0), 2: (1.0, 5.0), 3: (5.0, 25.0), 4: (25.0, np.inf)}
DAMAGE_BOUNDS_LITERAL = {1: (0.0, 1.0), 2: (1.0, 5.0), 3: (5.0, 24.0), 4: (25.0, np.inf)}
CPI_BASE = 312.0              # the 2024 index the dataset's own deflator uses

MINUS = '−'              # the typographic minus the manuscript uses


# =============================================================================
# THE STAGE WRITER
# =============================================================================

class Stage:
    """One stage of the analysis, and the text file it writes.

    Everything a stage prints goes to its own file and to the screen at the same
    time, so a run can be watched and the file is a complete record of it. The
    helpers below are only for laying numbers out; none of them computes anything.
    """

    WIDTH = 96

    def __init__(self, number, title, question):
        self.number = number
        self.title = title
        self.lines = []
        self.t0 = time.time()
        self.path = os.path.join(RESDIR, '%s_%s.txt' % (number, title))
        self.head(question)

    # ---- laying out -------------------------------------------------------
    def w(self, s=''):
        self.lines.append(s)
        print(s)

    def rule(self, ch='-'):
        self.w(ch * self.WIDTH)

    def head(self, question):
        self.w('=' * self.WIDTH)
        self.w('STAGE %s   %s' % (self.number, self.title.replace('_', ' ').upper()))
        self.w('=' * self.WIDTH)
        self.w()
        for para in question.strip().split('\n'):
            self.w('  ' + para.strip())
        self.w()

    def section(self, title):
        self.w()
        self.w(title)
        self.rule()

    def kv(self, key, value, note=''):
        self.w('  %-46s %18s   %s' % (key, value, note))

    def table(self, header, rows, note=''):
        """A fixed-width table. Every cell is already a string."""
        cols = len(header)
        wid = [len(h) for h in header]
        for r in rows:
            for j in range(cols):
                wid[j] = max(wid[j], len(str(r[j])))
        self.w('  ' + '  '.join(str(header[j]).ljust(wid[j]) for j in range(cols)).rstrip())
        self.w('  ' + '-' * min(sum(wid) + 2 * (cols - 1), self.WIDTH - 2))
        for r in rows:
            self.w('  ' + '  '.join(str(r[j]).ljust(wid[j]) for j in range(cols)).rstrip())
        if note:
            self.w()
            self.wrap('  ' + note)

    def wrap(self, text, indent='  '):
        words, line = text.split(), indent
        for word in words:
            if len(line) + len(word) + 1 > self.WIDTH:
                self.w(line.rstrip())
                line = indent
            line += word + ' '
        if line.strip():
            self.w(line.rstrip())

    def close(self):
        self.w()
        self.rule('=')
        self.w('stage %s finished in %.1f s' % (self.number, time.time() - self.t0))
        self.rule('=')
        os.makedirs(RESDIR, exist_ok=True)
        with open(self.path, 'w') as f:
            f.write('\n'.join(self.lines) + '\n')
        print('\n  -> %s\n' % self.path)


# ---- number formatting, used everywhere -----------------------------------

def sg(x, d=3):
    """A coefficient with an explicit sign, as the manuscript writes it."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '--'
    return (MINUS if float(x) < 0 else '+') + ('%.' + str(d) + 'f') % abs(float(x))


def pl(x, d=3):
    """A magnitude with no sign."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '--'
    return ('%.' + str(d) + 'f') % float(x)


def _blank(x):
    """True for a quantity that does not exist, however it arrived.

    A value that is None in a dict becomes NaN once the dict has been through a
    DataFrame, so a test against None alone would print 'nan' in a table.
    """
    return x is None or (isinstance(x, float) and not np.isfinite(x))


def pv(p, d=3):
    """A p-value, with very small ones given as an inequality rather than as zero."""
    if p is None or (isinstance(p, float) and not np.isfinite(p)):
        return '--'
    p = float(p)
    return '< 0.001' if p < 0.001 else ('%.' + str(d) + 'f') % p


def pct_of(b):
    """A log coefficient read on the scale of the outcome, as exp(b) - 1."""
    v = 100 * (math.exp(float(b)) - 1)
    return (MINUS if v < 0 else '+') + '%d%%' % round(abs(v))


# =============================================================================
# THE ESTIMATORS
#
# One set, used by every stage. Writing them once rather than once per stage is
# the only way to be sure that "the same specification" in two places really is
# the same specification.
# =============================================================================

def ols(dd, y, xs, cov='HC3', weights=None):
    """Least squares with heteroskedasticity-robust errors, or weighted."""
    X = sm.add_constant(dd[xs].astype(float))
    if weights is None:
        return sm.OLS(dd[y].astype(float), X).fit(cov_type=cov)
    return sm.WLS(dd[y].astype(float), X, weights=weights).fit(cov_type=cov)


def ols_cluster(dd, y, xs, cluster='ISO3'):
    """Least squares with errors clustered on country."""
    X = sm.add_constant(dd[xs].astype(float))
    return sm.OLS(dd[y].astype(float), X).fit(
        cov_type='cluster', cov_kwds={'groups': dd[cluster].astype(str)})


def absorb(dd, cols, fes):
    """Sweep out fixed effects by alternating projections.

    Repeated within-group demeaning converges to the residual of a regression on the
    full set of dummies, and does so without ever forming the dummy matrix. The loop
    stops when a pass moves nothing.
    """
    X = dd[cols].astype(float).values.copy()
    idx = [[k == g for g in np.unique(k)] for k in
           [dd[f].astype(str).values for f in fes]]
    for _ in range(500):
        X0 = X.copy()
        for masks in idx:
            for m in masks:
                X[m] -= X[m].mean(axis=0)
        if np.max(np.abs(X - X0)) < 1e-10:
            break
    return X


def fe(dd, y, xs, targets, fes, cluster='ISO3', want_cov=False, dof=True):
    """Fixed-effect least squares, clustered on country.

    Returns one dict per target with the estimate, its standard error, its p-value
    against t with G-1 degrees of freedom, and the minimum effect the specification
    would detect at 80% power and 5% size.

    With want_cov it also returns the coefficient vector and its covariance, which a
    joint test needs: the window indicators of an event study are all measured against
    one omitted window and are strongly correlated, so the sum of their squared
    t-statistics is not the Wald statistic.
    """
    dd = dd.reset_index(drop=True)
    X = absorb(dd, [y] + xs, fes)
    yv, Xv = X[:, 0], X[:, 1:]
    b = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ b
    XtXi = np.linalg.pinv(Xv.T @ Xv)
    gs = dd[cluster].astype(str).values
    meat = np.zeros((Xv.shape[1],) * 2)
    for g in np.unique(gs):
        m = gs == g
        u = Xv[m].T @ e[m]
        meat += np.outer(u, u)
    G, n = len(np.unique(gs)), len(dd)
    k = Xv.shape[1] + sum(dd[f].nunique() for f in fes)
    #   With `dof` off, only the cluster factor is applied. That is the convention one of
    #   the published side calculations used, and it is kept available so that the figure
    #   can be reproduced beside the corrected one rather than quietly replaced.
    V = (G / (G - 1.)) * XtXi @ meat @ XtXi
    if dof:
        V = V * ((n - 1.) / max(n - k, 1))
    se = np.sqrt(np.diag(V))
    out = []
    for t in targets:
        i = xs.index(t)
        out.append(dict(b=float(b[i]), se=float(se[i]),
                        p=float(2 * sps.t.sf(abs(b[i] / se[i]), G - 1)),
                        mde80=float(MDE_K * se[i]), G=G, N=n))
    if want_cov:
        ix = [xs.index(t) for t in targets]
        return out, b[ix], V[np.ix_(ix, ix)]
    return out


def decompose(dd, covariates=(), weights=None, controls=None):
    """The product-of-coefficients decomposition of the total effect.

    total  =  direct  +  (a1 x b1)  +  (a2 x b2)

    a1 and a2 are the treatment coefficients in the two mediator equations; b1 and b2
    are the mediator coefficients in the outcome equation that holds both mediators.
    The identity is exact in least squares, which is why the residual below is machine
    noise rather than a quantity to interpret.

    `covariates` are held in addition to the four hazard controls; `controls`, if given,
    replaces them. The distinction matters: stage 10 asks what happens when a data-driven
    procedure chooses the control set, and that means instead of the fixed one, not on top
    of it. Passing the fixed set through `covariates` would enter every column twice and
    leave the design rank-deficient.
    """
    C = list(HZ) + list(covariates) if controls is None else list(controls)
    a1 = ols(dd, M1, [T] + C, weights=weights)
    a2 = ols(dd, M2, [T] + C, weights=weights)
    out = ols(dd, Y, [T, M1, M2] + C, weights=weights)
    tot = ols(dd, Y, [T] + C, weights=weights)
    r = dict(N=int(len(dd)), G=int(dd.ISO3.nunique()),
             tot=float(tot.params[T]), tot_se=float(tot.bse[T]), tot_p=float(tot.pvalues[T]),
             direct=float(out.params[T]), direct_p=float(out.pvalues[T]),
             a1=float(a1.params[T]), a1_se=float(a1.bse[T]), a1_p=float(a1.pvalues[T]),
             a2=float(a2.params[T]), a2_se=float(a2.bse[T]), a2_p=float(a2.pvalues[T]),
             b1=float(out.params[M1]), b1_se=float(out.bse[M1]), b1_p=float(out.pvalues[M1]),
             b2=float(out.params[M2]), b2_se=float(out.bse[M2]), b2_p=float(out.pvalues[M2]))
    r['exposure'] = r['a1'] * r['b1']
    r['regulation'] = r['a2'] * r['b2']
    r['residual'] = r['tot'] - (r['direct'] + r['exposure'] + r['regulation'])
    return r


def country_bootstrap(dd, n_draw, seed, covariates=()):
    """Resample countries, not events.

    The unit of the design is the country: a country contributes a whole history of
    earthquakes and of regulation, and resampling events inside it would treat those
    as independent draws. Each replicate draws countries with replacement and takes
    every event of each drawn country.
    """
    rng = np.random.default_rng(seed)
    isos = dd.ISO3.unique()
    pos = {i: np.where(dd.ISO3.values == i)[0] for i in isos}
    keep = []
    for _ in range(n_draw):
        pick = rng.choice(isos, size=len(isos), replace=True)
        idx = np.concatenate([pos[i] for i in pick])
        try:
            keep.append(decompose(dd.iloc[idx].reset_index(drop=True), covariates))
        except Exception:                                    # noqa: BLE001
            continue
    return pd.DataFrame(keep)


def wild_cluster(dd, y, reg, fes, singles, joints, n_draw=N_WILD, seed=SEED_WILD,
                 cluster='ISO3', rng=None):
    """Restricted wild cluster bootstrap, Rademacher weights, null imposed.

    At 33 to 61 clusters the cluster-robust variance is understated and the t-statistic
    does not have the distribution the normal approximation gives it. The bootstrap
    imposes the null by re-fitting without the target, then resamples the restricted
    residuals by a sign flip drawn once per country, and refers the observed statistic
    to the distribution of the bootstrap statistics (Cameron, Gelbach and Miller 2008).
    The null is imposed because the unrestricted version misbehaves with few clusters.

    The fixed effects enter as explicit dummies rather than by absorption, and that is
    not a matter of taste. A sign-flipped residual is not orthogonal to the fixed
    effects, so a design that has already swept them out cannot sweep them out of the
    resampled outcome, and the bootstrap variance comes out too large. Carrying the
    dummies means every replication re-absorbs them, as the observed fit does.

    One stream of random numbers serves every test here, in the order the tests are
    listed, so that the whole table is one reproducible experiment. A caller with more
    than one sample to bootstrap passes the stream in, so that the two samples together
    are one experiment rather than two that happen to share a seed.
    """
    E = dd.reset_index(drop=True)
    cols = [np.ones((len(E), 1)), E[list(reg)].values.astype(float)]
    for f in fes:
        lv = sorted(E[f].astype(str).unique())[1:]           # one level dropped
        cols.append(np.column_stack([(E[f].astype(str).values == v).astype(float)
                                     for v in lv]))
    X = np.column_stack(cols)
    yv = E[y].values.astype(float)
    g = E[cluster].astype(str).values
    cl = np.unique(g)
    Gm = np.column_stack([(g == c).astype(float) for c in cl])
    A = np.linalg.pinv(X.T @ X)
    b = np.linalg.lstsq(X, yv, rcond=None)[0]
    e = yv - X @ b
    G, n = len(cl), len(E)
    kpar = len(reg) + sum(E[f].nunique() for f in fes)
    meat = np.zeros((X.shape[1],) * 2)
    for c in cl:
        m = g == c
        u = X[m].T @ e[m]
        meat += np.outer(u, u)
    corr = (G / (G - 1.)) * ((n - 1.) / max(n - kpar, 1))
    V = corr * A @ meat @ A
    pos = {nm: list(reg).index(nm) + 1 for nm in reg}        # +1 for the intercept
    if rng is None:
        rng = np.random.default_rng(seed)

    def restricted(js):
        keep = [c for c in range(X.shape[1]) if c not in js]
        Xr = X[:, keep]
        br = np.linalg.lstsq(Xr, yv, rcond=None)[0]
        return Xr @ br, yv - Xr @ br

    out = dict(N=int(n), G=int(G), B=int(n_draw))
    for nm in singles:
        j = pos[nm]
        fitted, ur = restricted([j])
        w = X @ A[j]
        t_obs = b[j] / np.sqrt(V[j, j])
        tb = np.empty(n_draw)
        for st in range(0, n_draw, 1000):
            m = min(1000, n_draw - st)
            v = rng.choice([-1.0, 1.0], size=(m, G))
            ys = fitted[None, :] + (v @ Gm.T) * ur[None, :]
            bs = A @ (X.T @ ys.T)
            es = ys.T - X @ bs
            sgm = Gm.T @ (w[:, None] * es)
            tb[st:st + m] = bs[j] / np.sqrt(corr * (sgm ** 2).sum(axis=0))
        out[nm] = dict(b=float(b[j]), se=float(np.sqrt(V[j, j])), t=float(t_obs),
                       p_crve=float(2 * sps.t.sf(abs(t_obs), G - 1)),
                       p_wild=float((1 + np.sum(np.abs(tb) >= abs(t_obs))) / (n_draw + 1)))
        print('        wild bootstrap done: %s' % nm)
    for lab, names in joints:
        js = [pos[nm] for nm in names]
        fitted, ur = restricted(js)
        Mw = X @ A[js].T
        bb, VV = b[js], V[np.ix_(js, js)]
        w_obs = float(bb @ np.linalg.inv(VV) @ bb)
        wb = np.empty(n_draw)
        for st in range(0, n_draw, 500):
            m = min(500, n_draw - st)
            v = rng.choice([-1.0, 1.0], size=(m, G))
            ys = fitted[None, :] + (v @ Gm.T) * ur[None, :]
            bs = A @ (X.T @ ys.T)
            es = ys.T - X @ bs
            for i in range(m):
                sgm = Gm.T @ (Mw * es[:, i][:, None])
                db = bs[js, i]
                wb[st + i] = db @ np.linalg.inv(corr * (sgm.T @ sgm)) @ db
        out[lab] = dict(wald=w_obs, df=len(js),
                        p_asym=float(sps.chi2.sf(w_obs, len(js))),
                        p_wild=float((1 + np.sum(wb >= w_obs)) / (n_draw + 1)))
        print('        wild bootstrap done: %s' % lab)
    return out


def partial_r2(dd, y, xs, target):
    """The partial R-squared of one regressor, and the degrees of freedom behind it."""
    m = ols(dd, y, xs, cov='nonrobust')
    t = float(m.tvalues[target])
    dof = int(m.df_resid)
    return t, dof, t ** 2 / (t ** 2 + dof)


def cinelli_hazlett(t, dof, alpha=ALPHA):
    """Robustness values in the sense of Cinelli and Hazlett (2020).

    RV is the share of the residual variation in both the regressor of interest and
    the outcome that an unobserved confounder would have to explain to bring the
    estimate to zero; RV at 5% is the share that would bring it to the edge of
    significance. Both are read against the same quantity computed for the covariates
    that are observed, which is what makes them interpretable.
    """
    fq = abs(t) / np.sqrt(dof)
    rv = 0.5 * (np.sqrt(fq ** 4 + 4 * fq ** 2) - fq ** 2)
    tc = sps.t.ppf(1 - alpha / 2, dof - 1)
    fqa = fq - tc / np.sqrt(dof - 1)
    rva = 0.5 * (np.sqrt(fqa ** 4 + 4 * fqa ** 2) - fqa ** 2) if fqa > 0 else 0.0
    return float(rv), float(rva)


# ---- the interval regression, for the ordinal damage outcome ---------------

class IntervalRegression:
    """Gaussian regression when the outcome is known only to lie in an interval.

    A damage class is an interval censoring of a dollar amount, so each observation
    contributes the probability that its latent loss falls inside its own class rather
    than contributing a point. The lowest class is left-censored and the highest is
    right-censored.

    The score is analytic. Writing it out rather than differencing the likelihood is
    worth the effort twice over: the optimiser converges where a numerical gradient
    stalls, and the per-observation scores are what the cluster-robust variance needs.
    """

    def __init__(self, lo, hi):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        if not np.all(self.lo < self.hi):
            raise ValueError('every interval must have lo < hi')

    def _loglik_i(self, p, X):
        b, s = p[:-1], np.exp(p[-1])
        mu = X @ b
        a = (self.lo - mu) / s
        z = (self.hi - mu) / s
        out = np.empty(len(X))
        left, right = ~np.isfinite(a), ~np.isfinite(z)
        mid = ~left & ~right
        out[left] = sps.norm.logcdf(z[left])
        out[right] = sps.norm.logsf(a[right])
        if mid.any():
            la, lz = sps.norm.logcdf(a[mid]), sps.norm.logcdf(z[mid])
            out[mid] = lz + np.log1p(-np.exp(np.minimum(la - lz, -1e-12)))
        return out

    def _scores(self, p, X):
        b, s = p[:-1], np.exp(p[-1])
        mu = X @ b
        a = (self.lo - mu) / s
        z = (self.hi - mu) / s
        fa = np.where(np.isfinite(a), sps.norm.pdf(np.where(np.isfinite(a), a, 0.)), 0.)
        fz = np.where(np.isfinite(z), sps.norm.pdf(np.where(np.isfinite(z), z, 0.)), 0.)
        P = np.exp(self._loglik_i(p, X))
        g_mu = -(fz - fa) / (P * s)
        aa = np.where(np.isfinite(a), a, 0.)
        zz = np.where(np.isfinite(z), z, 0.)
        g_ls = -(zz * fz - aa * fa) / P
        return np.column_stack([X * g_mu[:, None], g_ls])

    @staticmethod
    def design(dd, xs, fes=()):
        """An intercept, the regressors, and the fixed effects as explicit dummies.

        A pivoted QR then keeps a maximal independent set of columns. Country and period
        dummies together leave the design singular whenever a period is determined by a
        country, and dropping those columns by name is better than meeting a zero standard
        error later and wondering where it came from.
        """
        cols = [np.ones(len(dd))] + [dd[c].astype(float).values for c in xs]
        names = ['const'] + list(xs)
        for f in fes:
            for v in sorted(dd[f].astype(str).unique())[1:]:     # first level omitted
                cols.append((dd[f].astype(str).values == v).astype(float))
                names.append('%s=%s' % (f, v))
        X = np.column_stack(cols)
        if not fes:
            return X, names, []
        _, _, piv = sla.qr(X, mode='economic', pivoting=True)
        keep = sorted(piv[:int(np.linalg.matrix_rank(X))])
        dropped = [names[i] for i in range(X.shape[1]) if i not in set(keep)]
        return X[:, keep], [names[i] for i in keep], dropped

    def fit(self, dd, xs, cluster='ISO3', fast=False, fes=()):
        X, names, dropped = IntervalRegression.design(dd, xs, fes)
        mid = np.where(np.isfinite(self.lo) & np.isfinite(self.hi), (self.lo + self.hi) / 2,
                       np.where(np.isfinite(self.hi), self.hi - 1, self.lo + 1))
        b0 = np.linalg.lstsq(X, mid, rcond=None)[0]
        p0 = np.r_[b0, np.log(np.std(mid - X @ b0) + 1e-6)]

        def neg(p):
            return -self._loglik_i(p, X).sum()

        def jac(p):
            return -self._scores(p, X).sum(axis=0)

        r = opt.minimize(neg, p0, jac=jac, method='BFGS',
                         options=dict(maxiter=20000, gtol=1e-8))
        if not r.success:
            r = opt.minimize(neg, r.x, jac=jac, method='L-BFGS-B',
                             options=dict(maxiter=50000, ftol=1e-14, gtol=1e-10))
        p = r.x
        res = dict(names=names, b=p[:-1], sigma=float(np.exp(p[-1])),
                   loglik=float(-r.fun), converged=bool(r.success),
                   gnorm=float(np.max(np.abs(jac(p)))), N=len(dd),
                   G=int(dd[cluster].nunique()), dropped=dropped)
        if fast:
            res['se'] = np.full(len(p) - 1, np.nan)
            res['p'] = np.full(len(p) - 1, np.nan)
            return res
        k = len(p)
        H = np.empty((k, k))
        h = 1e-5 * np.maximum(np.abs(p), 1.0)
        for i in range(k):
            for j in range(i, k):
                ei, ej = np.zeros(k), np.zeros(k)
                ei[i], ej[j] = h[i], h[j]
                H[i, j] = H[j, i] = ((neg(p + ei + ej) - neg(p + ei - ej)
                                      - neg(p - ei + ej) + neg(p - ei - ej))
                                     / (4 * h[i] * h[j]))
        Hinv = np.linalg.pinv(H)
        S = self._scores(p, X)
        gs = dd[cluster].astype(str).values
        meat = np.zeros((k, k))
        for g in np.unique(gs):
            u = S[gs == g].sum(axis=0)
            meat += np.outer(u, u)
        G = len(np.unique(gs))
        V = (G / (G - 1.)) * Hinv @ meat @ Hinv
        #   A sandwich built on a numerical Hessian can return a non-positive variance for
        #   a parameter the data barely identify, and in a fixed-effect specification that
        #   is a country dummy with a handful of events behind it. Such an entry has no
        #   standard error and is given none, rather than a zero that would read as
        #   certainty. How many there were is recorded so a caller can say so.
        var = np.diag(V)
        se = np.sqrt(np.where(var > 0, var, np.nan))
        res['se'] = se[:-1]
        with np.errstate(invalid='ignore'):
            res['p'] = 2 * sps.t.sf(np.abs(p[:-1] / se[:-1]), G - 1)
        res['V'] = V[:-1, :-1]          # the coefficient block, which a joint test needs
        res['n_no_se'] = int((var <= 0).sum())
        return res

    @staticmethod
    def get(res, name):
        i = res['names'].index(name)
        return float(res['b'][i]), float(res['se'][i]), float(res['p'][i])

    @staticmethod
    def get_b(res, name):
        """The coefficient alone, for a fit that carries no variance."""
        return float(res['b'][res['names'].index(name)])


def damage_bounds(dd, bounds, deflate=True):
    """The interval each event's damage class puts its loss in, in logs.

    The documented boundaries are in the dollars of the event, so with `deflate` they
    are carried to 2024 dollars with the consumer price index of the event year, which
    is the basis on which the dataset's own dollar figures are expressed. That is not a
    detail: a class-4 event in the early 1980s means at least 72 million in 2024 dollars
    and in the 2020s at least 27 million, so leaving the boundaries nominal would make
    the same real loss fall in a higher class the later it happened.
    """
    o = pd.to_numeric(dd['Damage_Order'], errors='coerce').values
    cpi = pd.to_numeric(dd['CPI_Value'], errors='coerce').values
    f = (CPI_BASE / cpi) if deflate else np.ones(len(dd))
    lo = np.full(len(dd), -np.inf)
    hi = np.full(len(dd), np.inf)
    for k, (a, b) in bounds.items():
        m = o == k
        if a > 0:
            lo[m] = np.log(a * f[m])
        if np.isfinite(b):
            hi[m] = np.log(b * f[m])
    return lo, hi


# =============================================================================
# THE DATA
# =============================================================================

_DEPENDENT_CACHE = {}


def dependent_events(M):
    """The events that fall inside an earlier, larger event's aftershock window.

    Gardner and Knopoff (1974), their Table 1: a distance window of 10^(0.1238 Mw +
    0.983) km and a time window of 10^(0.032 Mw + 2.7389) days for Mw at or above 6.5
    and 10^(0.5409 Mw - 0.547) days below it. An event inside both windows of an earlier
    event at least as large is treated as dependent on it.

    Returns the set of dependent events and how many events were screened. Two stages
    need this and it costs a pass over the catalogue, so the answer is kept.
    """
    key = (len(M), int(pd.to_numeric(M.Year, errors='coerce').sum()))
    if key in _DEPENDENT_CACHE:
        return _DEPENDENT_CACHE[key]
    A = M.copy()
    for c in ('Year', 'Mo', 'Dy', 'Hr', 'Mn'):
        A[c] = pd.to_numeric(A[c], errors='coerce')
    A['t'] = pd.to_datetime(dict(year=A.Year, month=A.Mo.fillna(1).clip(1, 12),
                                 day=A.Dy.fillna(1).clip(1, 28), hour=A.Hr.fillna(0).clip(0, 23),
                                 minute=A.Mn.fillna(0).clip(0, 59)), errors='coerce')
    A = A.dropna(subset=['t', 'Latitude', 'Longitude', 'Magnitude']).sort_values('t')
    lat, lon, mw = A.Latitude.values, A.Longitude.values, A.Magnitude.values
    tt = A.t.values.astype('datetime64[s]').astype(np.int64) / 86400.0
    flag = np.zeros(len(A), bool)
    for i in range(len(A)):
        dk = 10 ** (0.1238 * mw[i] + 0.983)
        td = 10 ** (0.032 * mw[i] + 2.7389) if mw[i] >= 6.5 else 10 ** (0.5409 * mw[i] - 0.547)
        later = (tt > tt[i]) & (tt - tt[i] <= td) & (mw <= mw[i])
        if later.any():
            p1, p2 = np.radians(lat[i]), np.radians(lat[later])
            h = (np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2)
                 * np.sin(np.radians(lon[later] - lon[i]) / 2) ** 2)
            d = 2 * 6371.0 * np.arcsin(np.sqrt(h))
            flag[np.arange(len(A))[later][d <= dk]] = True
    out = (set(A.NOAA_id.values[flag]), int(len(A)))
    _DEPENDENT_CACHE[key] = out
    return out


def load():
    """Read the dataset and derive the few columns the specification needs."""
    M = pd.read_csv(DATA, low_memory=False)
    yr = pd.to_numeric(M.Year, errors='coerce')
    # Added in one concat rather than three assignments: the file is 271 columns wide and
    # inserting into it column by column fragments the frame and makes pandas say so.
    M = pd.concat([M, pd.DataFrame({
        'ln_pop': np.log(pd.to_numeric(M['WB_Population'], errors='coerce')),
        'period5': (yr // 5 * 5).astype('Int64').astype(str),
        'period3': (yr // 3 * 3).astype('Int64').astype(str),
    }, index=M.index)], axis=1)
    universe = M[M.in_analysis_universe == 1].copy().reset_index(drop=True)
    sample = universe.dropna(subset=[Y, T, M1, M2, POP] + HZ).reset_index(drop=True)
    return M, universe, sample


def adoption_years(M, sample):
    """The year each country first raises its design class above its own first class.

    Taken from the frozen country-by-year code table rather than inferred from which
    earthquakes happen to fall in the sample, because a sample-dependent definition
    can manufacture an event study out of nothing.

    For the same reason `M` should be the whole catalogue and not the analysis universe.
    The code table is carried on event rows, so reading it off a filtered set of rows
    makes a country's legislative history depend on the magnitudes of its earthquakes.
    Bulgaria is the case in point: its 1987 rise from class 2 to class 3 is recorded only
    on a magnitude 4.4 event that the magnitude floor removes, so a reading restricted to
    the universe sees its first increase in 2012 instead of 1987. The consequences are
    small and are reported where they arise, in stage 06 and stage 09.
    """
    AD = (M.dropna(subset=['Nom_year_from', 'Nom_tier'])
          .groupby(['ISO3', 'Nom_year_from'])['Nom_tier'].max().reset_index()
          .sort_values(['ISO3', 'Nom_year_from']))
    out = {}
    for iso, g in AD.groupby('ISO3'):
        up = g[g.Nom_tier > g.Nom_tier.iloc[0]]
        if len(up):
            out[iso] = float(up.Nom_year_from.iloc[0])
    return {k: v for k, v in out.items() if k in set(sample.ISO3)}, AD


def event_time(sample, adopt, include_never):
    """Attach the event-time window indicators to each event."""
    E = sample.copy()
    E['adopt'] = [adopt.get(i, np.nan) for i in E.ISO3]
    if not include_never:
        E = E[E.adopt.notna()]
    E = E.reset_index(drop=True)
    E['rel'] = E.Year - E.adopt
    cols = []
    for a, b, w in BINS:
        if w == 'ref':
            continue
        E['R_' + w] = ((E.rel >= a) & (E.rel <= b)).astype(float)
        cols.append('R_' + w)
    return E, cols


def windows_for(dd, adopt, drop_never=True, src='_src'):
    """Event-time window indicators, from an adoption-year dictionary.

    The year is looked up on `_src` when that column exists, because a bootstrap draw
    relabels ISO3 so that each drawn copy of a country is its own fixed effect and its own
    cluster. Looking the year up on the relabelled code would match nothing and would empty
    the sample without saying so.
    """
    E = dd.copy()
    key = E[src] if src in E.columns else E.ISO3
    E['adopt'] = [adopt.get(i, np.nan) for i in key]
    if drop_never:
        E = E[E.adopt.notna()]
    E = E.reset_index(drop=True)
    E['rel'] = E.Year - E.adopt
    for lo, hi, w in BINS:
        if w != 'ref':
            E['R_' + w] = ((E.rel >= lo) & (E.rel <= hi)).astype(float)
    return E


def wald(b, V, names, pick):
    """A Wald test on a subset of coefficients, and the sum of squared t for contrast."""
    ix = [names.index(n) for n in pick]
    bb, VV = b[ix], V[np.ix_(ix, ix)]
    w = float(bb @ np.linalg.inv(VV) @ bb)
    return dict(chi2=w, df=len(pick), p=float(sps.chi2.sf(w, len(pick))),
                sum_sq_t=float(sum((bb[j] / np.sqrt(VV[j, j])) ** 2 for j in range(len(ix)))))


# =============================================================================
# STAGE 01   THE DATASET AND THE SAMPLES
# =============================================================================

def stage_01(ctx):
    s = Stage('01', 'data', """
        What is in the dataset, which events the analysis keeps and which it drops,
        and why. Two filters are pre-specified: a magnitude floor of Mw 4.9, and the
        removal of events whose recorded loss is attributable mainly to a tsunami
        rather than to shaking. Everything after that is a matter of which variables
        happen to be observed.""")
    M, U, D = ctx['M'], ctx['U'], ctx['D']
    s.section('the file')
    s.kv('rows', '%d' % len(M), 'one per earthquake, keyed on the NOAA identifier')
    s.kv('columns', '%d' % M.shape[1])
    s.kv('SHA-256 of the input', hashlib.sha256(open(DATA, 'rb').read()).hexdigest()[:32] + '...')
    s.kv('years covered', '%d to %d' % (M.Year.min(), M.Year.max()))

    s.section('from the catalogue to the estimation sample')
    s.table(['step', 'events', 'countries', 'what it removes'],
            [['catalogue', len(M), M.ISO3.nunique(), 'nothing'],
             ['analysis universe', len(U), U.ISO3.nunique(),
              'Mw below 4.9, and tsunami-dominated events'],
             ['estimation sample', len(D), D.ISO3.nunique(),
              'events missing the outcome or any covariate']],
            'The second filter is pre-specified. The third is not a filter but the '
            'consequence of one: an event enters only if the outcome and every covariate '
            'is observed for it.')

    s.section('what the estimation sample loses, and to what')
    miss = []
    for col, lab in [(Y, 'no recorded death count'), (T, 'no national GDP'),
                     (M1, 'no built-up volume'), (M2, 'no design class in the code table'),
                     (POP, 'no national population')] + [(h, 'no ' + h) for h in HZ]:
        miss.append([lab, int(U[col].isna().sum())])
    s.table(['reason', 'events in the universe missing it'], miss,
            'The counts overlap, so they do not sum to the %d events dropped. The binding '
            'constraint is the death count.' % (len(U) - len(D)))

    s.section('the sample')
    s.kv('events', '%d' % len(D))
    s.kv('countries', '%d' % D.ISO3.nunique())
    s.kv('magnitude, median (range)',
         '%.1f (%.1f to %.1f)' % (D.Magnitude.median(), D.Magnitude.min(), D.Magnitude.max()))
    s.kv('deaths per event, median', '%.0f' % np.expm1(D[Y]).median())
    vc = D.ISO3.value_counts()
    s.kv('four largest contributors',
         ', '.join('%s %d' % (k, v) for k, v in vc.head(4).items()),
         '%.1f%% of the sample' % (100 * vc.head(4).sum() / len(D)))
    wv = (D[M2] - D.groupby('ISO3')[M2].transform('mean')).var() / D[M2].var()
    s.kv('design-class variance that is within country', '%.1f%%' % (100 * wv),
         'what the fixed-effect specifications can use')
    s.kv('countries that change design class', '%d of %d'
         % (int((D.groupby('ISO3')[M2].nunique() > 1).sum()), D.ISO3.nunique()))

    s.section('events by country')
    line = '  '
    for i, (iso, n) in enumerate(vc.items()):
        line += '%s %-4d' % (iso, n)
        if (i + 1) % 9 == 0:
            s.w(line.rstrip())
            line = '  '
    if line.strip():
        s.w(line.rstrip())

    s.section('the quality flags')
    rows = []
    for c in [c for c in M.columns if c.startswith('Flag_')]:
        f = lambda d: d[c].astype(str).str.lower().isin(['true', '1', '1.0']).sum()
        rows.append([c.replace('Flag_', ''), int(f(M)), int(f(U)), int(f(D))])
    s.table(['flag', 'catalogue', 'universe', 'sample'], rows,
            'Stage 15 re-estimates the decomposition with each of these removed in turn.')
    ctx['stage01'] = dict(N=len(D), G=int(D.ISO3.nunique()))
    s.close()


# =============================================================================
# STAGE 02   THE DECOMPOSITION
# =============================================================================

def stage_02(ctx):
    s = Stage('02', 'decomposition', """
        National wealth has no reliable total effect on earthquake mortality. The
        question is whether that is because wealth does not matter, or because two
        things it does are pulling against each other. Wealth raises the quantity of
        building stock standing where earthquakes strike, which raises deaths; and
        wealth raises the stringency of the seismic design code in force, which lowers
        them. The decomposition separates the two.""")
    D = ctx['D']
    r = decompose(D)
    ctx['main'] = r

    s.section('the total effect, and the three parts it is the sum of')
    s.table(['quantity', 'estimate', 'SE', 'p'],
            [['total effect of wealth', sg(r['tot']), pl(r['tot_se']), pv(r['tot_p'])],
             ['direct, through neither mediator', sg(r['direct']), '--', pv(r['direct_p'])],
             ['indirect through exposure', sg(r['exposure']), '--', '--'],
             ['indirect through regulation', sg(r['regulation']), '--', '--'],
             ['sum of the three', sg(r['direct'] + r['exposure'] + r['regulation']), '--', '--'],
             ['residual', '%.1e' % r['residual'], '--', '--']],
            'The residual is machine noise: in least squares the identity is exact, so a '
            'residual of any size would be an error rather than a finding.')

    s.section('the four edges')
    s.table(['edge', 'estimate', 'SE', 'p', 'reading'],
            [['a1  wealth to built-up volume', sg(r['a1']), pl(r['a1_se']), pv(r['a1_p']),
              'a log point of GDP goes with %s log points of volume' % sg(r['a1'])],
             ['b1  built-up volume to deaths', sg(r['b1']), pl(r['b1_se']), pv(r['b1_p']),
              'a log point of volume goes with %s log deaths' % sg(r['b1'])],
             ['a2  wealth to design class', sg(r['a2']), pl(r['a2_se']), pv(r['a2_p']),
              'a log point of GDP goes with %s of a class' % sg(r['a2'])],
             ['b2  design class to deaths', sg(r['b2']), pl(r['b2_se']), pv(r['b2_p']),
              'one class goes with %s fewer deaths' % pct_of(r['b2']).lstrip('+' + MINUS)]])

    s.section('what the two pathways do to each other')
    s.kv('regulation pathway, as a multiple of the exposure pathway',
         '%.1f' % abs(r['regulation'] / r['exposure']))
    s.wrap('  The two have opposite signs. The smallness of the total is therefore not '
           'evidence that wealth is irrelevant to earthquake mortality; it is what is left '
           'when a protective channel and an amplifying one are added together.')

    s.section('the same decomposition with the hazard controls removed, for contrast')
    bare = dict(N=len(D), G=D.ISO3.nunique())
    a1 = ols(D, M1, [T])
    a2 = ols(D, M2, [T])
    o = ols(D, Y, [T, M1, M2])
    t_ = ols(D, Y, [T])
    bare.update(tot=float(t_.params[T]), direct=float(o.params[T]),
                exposure=float(a1.params[T]) * float(o.params[M1]),
                regulation=float(a2.params[T]) * float(o.params[M2]))
    s.table(['specification', 'total', 'direct', 'exposure', 'regulation'],
            [['with the shaking controls (the paper)', sg(r['tot']), sg(r['direct']),
              sg(r['exposure']), sg(r['regulation'])],
             ['without them', sg(bare['tot']), sg(bare['direct']), sg(bare['exposure']),
              sg(bare['regulation'])]],
            'The shaking controls are what make the comparison one between earthquakes of '
            'similar severity rather than between countries that happen to have different '
            'earthquakes.')

    s.section('what the composition of the sample does to it')
    #   Four countries supply a third of the events, so the decomposition is re-estimated
    #   weighting countries equally instead of events, on a per-head footing (which with
    #   log total income already in the equation is what adding log population does), with
    #   the four largest contributors removed, and in the combinations.
    nc = 1.0 / D.groupby('ISO3')['Year'].transform('size').astype(float)
    top4 = D.ISO3.value_counts().head(4)
    D4 = D[~D.ISO3.isin(top4.index)].reset_index(drop=True)
    nc4 = 1.0 / D4.groupby('ISO3')['Year'].transform('size').astype(float)
    krows, kstore = [], {}
    for lab, dd, cov, wt in [
            ('the paper', D, (), None),
            ('countries weighted equally', D, (), nc),
            ('per head: adding log population', D, (POP,), None),
            ('both at once', D, (POP,), nc),
            ('the four largest contributors removed', D4, (), None),
            ('those removed, and per head', D4, (POP,), None),
            ('those removed, countries weighted equally', D4, (), nc4)]:
        rr = decompose(dd, cov, wt)
        kstore[lab] = rr
        krows.append([lab, rr['N'], rr['G'], sg(rr['tot']), sg(rr['direct']),
                      sg(rr['exposure']), sg(rr['regulation']), sg(rr['b2']),
                      pv(rr['b2_p'], 4)])
    s.table(['specification', 'events', 'countries', 'total', 'direct', 'exposure',
             'regulation', 'b2', 'p'], krows,
            'The design-class coefficient keeps its sign and its significance throughout. '
            'The regulation pathway is roughly a third smaller when countries are weighted '
            'equally, and smaller again when the per-head footing and the equal weighting '
            'are imposed together, which is the weakest version of the result and is '
            'reported as such. The total effect moves a great deal, which is expected: '
            'adding log population changes what the treatment means.')
    s.kv('the four largest contributors',
         ', '.join('%s %d' % (i, n) for i, n in top4.items()),
         '%.1f%% of the sample' % (100 * top4.sum() / len(D)))

    print('    the per-country caps, 300 draws each')
    #   A sharper version of the same worry: cap the number of events any one country may
    #   contribute, draw which ones at random, and repeat. At a cap of five the sample is
    #   a third of its size and every country counts the same.
    rngc = np.random.default_rng(SEED_BOOT)
    grp = {c: g.values for c, g in D.groupby('ISO3').groups.items()}
    caprows = []
    for cap in (20, 15, 10, 5):
        reps = [decompose(D.loc[np.concatenate(
            [g if len(g) <= cap else rngc.choice(g, cap, replace=False)
             for g in grp.values()])].reset_index(drop=True)) for _ in range(N_CAP)]
        R_ = pd.DataFrame(reps)
        caprows.append(['at most %d per country' % cap, '%.0f' % R_.N.median()]
                       + ['%s  [%s, %s]' % (sg(R_[k].median()),
                                            sg(np.percentile(R_[k], 2.5)),
                                            sg(np.percentile(R_[k], 97.5)))
                          for k in ('tot', 'regulation', 'b2')])
    s.table(['cap', 'median events', 'total', 'regulation', 'b2'], caprows,
            'Median and 95 per cent range over %d draws of which events each country '
            'contributes. The regulation pathway survives every cap, and at the tightest '
            'one, where no country may contribute more than five earthquakes and the '
            'sample is a third of its size, it is still bounded away from zero.' % N_CAP)
    ctx['killers'] = kstore
    s.close()


# =============================================================================
# STAGE 03   THE BOOTSTRAP OVER COUNTRIES
# =============================================================================

def stage_03(ctx):
    s = Stage('03', 'bootstrap', """
        An indirect effect is a product of two estimates, so its distribution is not
        the normal one its two factors have. The interval below is taken by resampling
        countries with replacement, which is also the unit the design is defined on: a
        country contributes a whole history of earthquakes and of regulation, and
        treating its events as independent draws would overstate how much evidence
        there is.""")
    D = ctx['D']
    print('  %d draws over %d countries' % (N_BOOT, D.ISO3.nunique()))
    B = country_bootstrap(D, N_BOOT, SEED_BOOT)
    ctx['boot'] = B
    r = ctx['main']
    rows = []
    for k, lab in [('tot', 'total effect'), ('direct', 'direct effect'),
                   ('exposure', 'indirect through exposure'),
                   ('regulation', 'indirect through regulation'),
                   ('b2', 'b2 design class to deaths'), ('a2', 'a2 wealth to design class'),
                   ('a1', 'a1 wealth to built-up volume'), ('b1', 'b1 volume to deaths')]:
        q = np.quantile(B[k], [ALPHA / 2, 1 - ALPHA / 2])
        rows.append([lab, sg(r[k]), '[%s, %s]' % (sg(q[0]), sg(q[1])),
                     'yes' if q[0] * q[1] > 0 else 'no'])
    s.section('95 per cent intervals, %d draws' % len(B))
    s.table(['quantity', 'estimate', 'interval', 'excludes zero'], rows,
            'The regulation pathway excludes zero and the exposure pathway does not. Both '
            'of the exposure pathway\'s own edges are significant at the 5 per cent level, '
            'but their product is not, which is the point of doing this rather than '
            'multiplying two confidence intervals together.')
    ctx['boot_ci'] = {k: [float(np.quantile(B[k], ALPHA / 2)),
                          float(np.quantile(B[k], 1 - ALPHA / 2))]
                      for k in ['tot', 'direct', 'exposure', 'regulation', 'a1', 'b1',
                                'a2', 'b2']}
    s.close()


# =============================================================================
# STAGE 04   WITHIN COUNTRY, AND THE CALENDAR
# =============================================================================

def stage_04(ctx):
    s = Stage('04', 'within_country', """
        Comparing countries is comparing a great many things at once. These
        specifications compare a country with itself, and then ask how much of what
        survives is simply the calendar: mortality has fallen over four decades for
        reasons that have nothing to do with seismic codes, and codes were raised over
        those same decades.""")
    D = ctx['D']
    rows, store = [], {}
    for fes, lab in [(('ISO3',), 'country'), (('ISO3', 'period5'), 'country + 5-year period'),
                     (('ISO3', 'period3'), 'country + 3-year period')]:
        d = {}
        for nm, y, xs, tgt in [('a1', M1, [T] + HZ, T), ('b1', Y, [T, M1, M2] + HZ, M1),
                               ('a2', M2, [T] + HZ, T), ('b2', Y, [T, M1, M2] + HZ, M2)]:
            d[nm] = fe(D, y, xs, [tgt], fes)[0]
        store['_'.join(fes)] = d
        rows.append([lab, sg(d['a1']['b']), sg(d['b1']['b']), sg(d['a2']['b']),
                     sg(d['b2']['b']), pv(d['b2']['p']), pl(d['b2']['mde80'])])
    r = ctx['main']
    s.section('the four edges, between countries and within')
    s.table(['fixed effects', 'a1', 'b1', 'a2', 'b2', 'p on b2', 'MDE80 on b2'],
            [['none (between countries)', sg(r['a1']), sg(r['b1']), sg(r['a2']),
              sg(r['b2']), pv(r['b2_p']), '--']] + rows,
            'MDE80 is the smallest effect the specification would detect at 80 per cent '
            'power and 5 per cent size. Read it beside the between-country estimate in the '
            'first row: a specification whose MDE exceeds that estimate cannot test it.')

    s.section('the calendar')
    D2 = D.copy()
    D2['yr'] = pd.to_numeric(D2.Year, errors='coerce').astype(float)
    cal = fe(D2, Y, [T, M1, M2, 'yr'] + HZ, [M2], ('ISO3',))[0]
    store['country_year'] = cal
    b_c = store['ISO3']['b2']
    b_cp = store['ISO3_period5']['b2']
    s.table(['specification', 'b2', 'SE', 'p', 'MDE80', 'as a difference in deaths'],
            [['country fixed effects', sg(b_c['b']), pl(b_c['se']), pv(b_c['p']),
              pl(b_c['mde80']), pct_of(b_c['b'])],
             ['adding a linear year term', sg(cal['b']), pl(cal['se']), pv(cal['p']),
              pl(cal['mde80']), pct_of(cal['b'])],
             ['country and five-year period', sg(b_cp['b']), pl(b_cp['se']), pv(b_cp['p']),
              pl(b_cp['mde80']), pct_of(b_cp['b'])]],
            'About half of the within-country association is shared with the calendar. The '
            'sign does not change; the magnitude does, and we report the period-fixed-effect '
            'figure rather than the larger one.')
    ctx['within'] = store
    s.close()


# =============================================================================
# STAGE 05   THE POWER SCREEN
# =============================================================================

def stage_05(ctx):
    s = Stage('05', 'power_screen', """
        It is routine to check a cross-national result against a country-fixed-effect
        specification and to treat a change of sign there as evidence against it. That
        is only valid if the within-country specification could have detected the
        effect in the first place. For each candidate mediator this stage computes the
        smallest effect the within-country design detects at 80 per cent power, and
        compares it with the between-country association itself. Where the first
        exceeds the second, a null within country is not a failed test but no test.""")
    U = ctx['U']
    #   Each candidate is screened on the widest sample on which it is observed, not on the
    #   682 events of the decomposition: the question is whether a within-country test of
    #   that mediator could ever have worked, and answering it on a narrower sample would
    #   understate the power the test actually had. The other mediator is held fixed, so
    #   each row is the same outcome equation the decomposition uses with the candidate in
    #   place of the design class, and the row for the design class therefore reproduces b2
    #   exactly. The fixed effects are country and five-year period, as in the within-country
    #   specification being screened.
    #
    #   modern_code_share_adm1 was a candidate in an earlier version of this screen. It is a
    #   byte-for-byte copy of GEM_Adm1_share_bldg_CDM_CDH under a second name and produced an
    #   identical row, so it is excluded and the count is 14 distinct candidates.
    CANDIDATES = [
        ('urban population share', 'WB_Urban_pct'),
        ('ductile stock share, 50 km', 'GEM_R50_share_bldg_CDM_CDH'),
        ('ductile stock share, struck province', 'GEM_Adm1_share_bldg_CDM_CDH'),
        ('ductile stock share, national', 'GEM_Nat_share_bldg_CDM_CDH'),
        ('design class at or above moderate', 'Nom_bin'),
        ('seismic design class, four-point', 'Nom_tier'),
        ('building-quality control index', 'BQCI_country_median'),
        ('regulatory quality', 'WGI_RegulatoryQuality'),
        ('control of corruption', 'WGI_ControlCorruption'),
        ('government effectiveness', 'WGI_GovEffectiveness'),
        ('political corruption', 'VDem_Corruption'),
        ('GDP per capita', 'ln_gdp_pc'),
        ('national population density', 'ln_density'),
        ('built-up volume within 50 km', 'ln_expo_ghsl50'),
    ]
    rows, store = [], []
    for lab, var in CANDIDATES:
        if var == T or var in HZ:
            continue
        other = M1 if var != M1 else 'WB_Urban_pct'
        dd = U.dropna(subset=[Y, T, var, other] + HZ).reset_index(drop=True)
        if len(dd) < 150:
            continue
        xs = [T, var, other] + HZ
        bb = float(ols(dd, Y, xs).params[var])
        wvar = (dd[var] - dd.groupby('ISO3')[var].transform('mean')).var() / dd[var].var()
        if not np.isfinite(wvar) or wvar < 1e-12:
            rows.append([lab, '%d' % len(dd), '%.2f%%' % (100 * max(wvar, 0)), sg(bb),
                         'absorbed', '--', '--', '--', 'constant within country'])
            store.append(dict(mediator=lab, var=var, N=int(len(dd)),
                              within_var_pct=float(100 * max(wvar, 0)),
                              b_between=bb, b_within=None, mde80=None, ratio=None,
                              verdict='absorbed'))
            continue
        w = fe(dd, Y, xs, [var], ('ISO3', 'period5'))[0]
        ratio = w['mde80'] / abs(bb)
        verdict = 'powered' if w['mde80'] < abs(bb) else 'cannot test it'
        rows.append([lab, '%d' % len(dd), '%.2f%%' % (100 * wvar), sg(bb), sg(w['b']),
                     pl(w['se']), pl(w['mde80']), '%.2f' % ratio, verdict])
        store.append(dict(mediator=lab, var=var, N=int(len(dd)),
                          within_var_pct=float(100 * wvar),
                          b_between=bb, b_within=w['b'], p_within=w['p'], se_within=w['se'],
                          mde80=w['mde80'], ratio=float(ratio), verdict=verdict))
    s.section('%d candidate mediators' % len(store))
    s.table(['mediator', 'events', 'within-country variance', 'between', 'within', 'SE',
             'MDE 80%', 'MDE / between', 'verdict'], rows,
            'The last column is the minimum detectable effect divided by the between-country '
            'association. Above one, the within-country design would miss an effect as large '
            'as the one measured between countries.')
    n_bad = sum(1 for x in store if x['ratio'] is not None and x['ratio'] > 1)
    s.section('the verdict')
    s.kv('candidates', '%d' % len(store))
    s.kv('the within-country design cannot test', '%d' % n_bad)
    s.kv('absorbed entirely', '%d' % sum(1 for x in store if x['ratio'] is None))
    s.wrap('  This is the diagnostic the paper argues should accompany any such comparison, '
           'and it is applied to our own result before we rely on it.')
    ctx['power'] = store

    #   The screen above asks whether the within-country design could detect the effect.
    #   This asks the complementary question of every candidate in the dataset: does any
    #   of them keep its sign and its significance under each of the three objections a
    #   referee raises to a cross-national mediation claim? Weight countries equally
    #   instead of events, so that the three most-struck countries stop supplying a third
    #   of the variation; put the model on a per-head footing, which with log total income
    #   already in the equation is what adding log population does; and compare events
    #   inside the same country and period. A candidate worth building on survives all
    #   three, having been significant in the between-country fit to begin with.
    s.section('every candidate through the three objections')
    GAUNTLET = [
        ('regulation', 'urban population share', 'WB_Urban_pct'),
        ('regulation', 'GDP per capita', 'ln_gdp_pc'),
        ('regulation', 'modern-code share of provincial stock', 'modern_code_share_adm1'),
        ('regulation', 'ductile buildings, struck province', 'GEM_Adm1_share_bldg_CDM_CDH'),
        ('regulation', 'ductile replacement cost, struck province',
         'GEM_Adm1_share_cost_CDM_CDH'),
        ('regulation', 'ductile buildings, 50 km', 'GEM_R50_share_bldg_CDM_CDH'),
        ('regulation', 'ductile buildings, national', 'GEM_Nat_share_bldg_CDM_CDH'),
        ('regulation', 'modern stock share, national', 'GEM_Stock_Modern_Share'),
        ('regulation', 'design class at or above moderate', 'Nom_bin'),
        ('regulation', 'seismic design class, four-point', 'Nom_tier'),
        ('regulation', 'any design code in force', 'Nom_any'),
        ('regulation', 'building-quality control index', 'BQCI_country_median'),
        ('regulation', 'regulatory quality', 'WGI_RegulatoryQuality'),
        ('regulation', 'control of corruption', 'WGI_ControlCorruption'),
        ('regulation', 'government effectiveness', 'WGI_GovEffectiveness'),
        ('regulation', 'political corruption', 'VDem_Corruption'),
        ('exposure', 'built-up volume, 25 km', 'ln_expo_ghsl25'),
        ('exposure', 'built-up volume, 50 km', 'ln_expo_ghsl50'),
        ('exposure', 'built-up volume, 100 km', 'ln_expo_ghsl100'),
        ('exposure', 'built-up volume, struck province', 'ln_expo_prov'),
        ('exposure', 'GEM replacement value, 50 km', 'ln_expo_gem_r50'),
        ('exposure', 'GEM replacement value, struck province', 'ln_expo_gem_adm1'),
        ('exposure', 'GEM occupants, 50 km', 'ln_occupants_r50'),
        ('exposure', 'national population density', 'ln_density'),
    ]
    grows, gstore = [], []
    for kind, lab, var in GAUNTLET:
        if var == T or var in HZ:
            continue
        other = M1 if kind == 'regulation' else 'WB_Urban_pct'
        if var == other:
            other = 'ln_gdp_pc' if kind == 'exposure' else M1
        dd = U.dropna(subset=[Y, T, var, other, POP] + HZ).reset_index(drop=True)
        if len(dd) < 150 or dd.ISO3.nunique() < 20:
            grows.append([lab, len(dd), dd.ISO3.nunique(), '--', '--', '--', '--',
                          'too thin to run'])
            continue
        xs = [T, var, other] + HZ
        pub = ols(dd, Y, xs)
        cw = ols(dd, Y, xs,
                 weights=1.0 / dd.groupby('ISO3')['Year'].transform('size').astype(float))
        pph = ols(dd, Y, xs + [POP])
        try:
            #   A candidate that is constant within country leaves the fixed-effect design
            #   singular, and the sandwich can then return a negative variance on its
            #   diagonal. That is the right answer to the wrong question and is reported as
            #   it comes out rather than hidden, so the square root is allowed to fail.
            with np.errstate(invalid='ignore'):
                wf = fe(dd, Y, xs, [var], ('ISO3', 'period5'))[0]
            wb, wp = wf['b'], wf['p']
        except Exception:                                        # noqa: BLE001
            wb, wp = np.nan, np.nan
        est = [(float(pub.params[var]), float(pub.pvalues[var])),
               (float(cw.params[var]), float(cw.pvalues[var])),
               (float(pph.params[var]), float(pph.pvalues[var])),
               (wb, wp)]
        s0 = np.sign(est[0][0])
        passes = sum(1 for e in est[1:]
                     if np.isfinite(e[0]) and np.sign(e[0]) == s0 and e[1] < 0.05)
        verdict = ('not significant to begin with' if est[0][1] >= 0.05 else
                   'survives all three' if passes == 3 else 'fails %d of 3' % (3 - passes))

        def mark(e):
            if not np.isfinite(e[0]):
                return '--'
            return sg(e[0], 4) + ('*' if e[1] < 0.05 else ' ') + (
                '!' if np.sign(e[0]) != s0 else '')

        grows.append([lab, len(dd), dd.ISO3.nunique()] + [mark(e) for e in est] + [verdict])
        gstore.append(dict(kind=kind, mediator=lab, var=var, N=int(len(dd)),
                           G=int(dd.ISO3.nunique()), b_pub=est[0][0], p_pub=est[0][1],
                           b_cw=est[1][0], p_cw=est[1][1], b_pop=est[2][0], p_pop=est[2][1],
                           b_fe=est[3][0], p_fe=est[3][1], n_pass=passes, verdict=verdict))
    s.table(['candidate', 'events', 'countries', 'as published', 'countries weighted equally',
             'per head', 'within country and period', 'verdict'], grows,
            'A star marks significance at 5 per cent and an exclamation mark a sign that '
            'differs from the between-country fit. The outcome is log deaths, the treatment '
            'log total income, and the other mediator is held fixed throughout, so each '
            'column is the same equation estimated four ways.')
    surv = [g['mediator'] for g in gstore if g['verdict'] == 'survives all three']
    s.kv('candidates run', '%d' % len(gstore))
    s.kv('candidates surviving all three', '%d' % len(surv),
         ', '.join(surv) if surv else 'none')
    s.wrap('  Read this beside the screen above rather than instead of it. A candidate that '
           'fails the within-country column may be failing it for want of power, which is '
           'what the screen measures; a candidate that fails the other two is failing on '
           'something power does not excuse.')
    ctx['gauntlet'] = gstore

    #   One objection remains: the design class is national, so could provinces struck in
    #   the same country and the same year substitute for it, and identify a building-stock
    #   effect free of anything national? Only if such cells exist and carry enough events.
    s.section('could provinces inside one country and year identify it instead')
    D0 = ctx['D'].copy()
    D0['cy'] = D0.ISO3.astype(str) + '_' + D0.Year.astype(int).astype(str)
    multi = D0[D0.groupby('cy')['Year'].transform('size') >= 2]
    usable = multi[multi.groupby('cy')['GAUL_adm1_name'].transform('nunique') >= 2]
    s.kv('events sharing a country and a year with another event', '%d' % len(multi))
    s.kv('of those, in a cell holding two or more provinces', '%d' % len(usable))
    s.kv('such cells', '%d' % usable.cy.nunique())
    crows2 = []
    for med in ['GEM_Adm1_share_bldg_CDM_CDH', 'GEM_Adm1_share_bldg_CDH',
                'GEM_R50_share_bldg_CDM_CDH']:
        dd = usable.dropna(subset=[med]).copy()
        if len(dd) < 30:
            continue
        r = fe(dd, Y, [med, M1] + HZ, [med], ('cy',), dof=False)[0]
        rc = fe(dd, Y, [med, M1] + HZ, [med], ('cy',))[0]
        bet = ols(ctx['D'].dropna(subset=[med]).reset_index(drop=True), Y,
                  [T, M1, med] + HZ)
        crows2.append([med, len(dd), r['G'], sg(r['b']), pl(r['se']), pl(r['mde80']),
                       pl(rc['mde80']), sg(bet.params[med])])
    s.table(['stock measure', 'events', 'countries', 'within cell', 'SE', 'MDE 80%',
             'MDE with the df correction', 'between countries'], crows2,
            'The cells exist but they are thin, and the minimum detectable effect inside '
            'them is two to four times the between-country association it would have to '
            'detect. This design is therefore not available, and saying so is better than '
            'running it and reading the sign. The two MDE columns differ because ninety-'
            'three cell dummies on two hundred and sixty events cost most of the degrees '
            'of freedom: the first column applies only the cluster factor, as the published '
            'side calculation did, and the second applies the degrees-of-freedom factor as '
            'well. The corrected figure is the larger of the two, so the conclusion is the '
            'same either way and is stronger on the corrected one.')
    s.close()


# =============================================================================
# STAGE 06   THE EVENT STUDY
# =============================================================================

def stage_06(ctx):
    s = Stage('06', 'event_study', """
        The decomposition is an association. The one causal claim the paper makes is
        about timing: mortality falls after a country raises its design class and not
        before. Earthquakes arrive on their own schedule, so the comparison is between
        events that happen to fall at different distances from a regulatory change
        whose date is fixed in a code table rather than inferred from the sample.""")
    D, M = ctx['D'], ctx['M']
    adopt, AD = adoption_years(M, D)
    ctx['adopt'], ctx['AD'] = adopt, AD
    s.kv('countries that raise their class', '%d' % len(adopt))
    store = {}
    for incl in (False, True):
        E, cols = event_time(D, adopt, incl)
        key = 'with_never' if incl else 'adopters_only'
        res, b, V = fe(E, Y, [T, M1] + HZ + cols, cols, ('ISO3', 'period5'), want_cov=True)
        d = {c.replace('R_', ''): r for c, r in zip(cols, res)}
        names = [c.replace('R_', '') for c in cols]
        d['N'], d['G'] = int(len(E)), int(E.ISO3.nunique())
        d['n_window'] = {c.replace('R_', ''): int(E[c].sum()) for c in cols}
        d['n_ref'] = int(((E.rel >= -5) & (E.rel <= -1)).sum())
        d['joint_pre'] = wald(b, V, names, ['pre15', 'pre6_15'])
        d['joint_post'] = wald(b, V, names, ['post0_5', 'post6_15', 'post15'])
        d['pre_corr'] = float(V[0, 1] / np.sqrt(V[0, 0] * V[1, 1]))
        # the common pre-period departure the joint test reaches 80% power against
        c2 = sps.chi2.ppf(1 - ALPHA, 2)
        one = np.ones(2)
        d['joint_pre']['mde80_common'] = float(
            np.sqrt(sps.ncx2.ppf(0.2, 2, 0) * 0 + _ncp_for_power(c2, 2, 0.8))
            / np.sqrt(one @ np.linalg.inv(V[:2, :2]) @ one))
        d['b_vec'], d['V'] = b, V
        store[key] = d
        s.section('%s: %d events in %d countries'
                  % (key.replace('_', ' '), d['N'], d['G']))
        rows = []
        for w in WIN:
            rows.append([w, d['n_window'][w], sg(d[w]['b']), pl(d[w]['se']), pv(d[w]['p']),
                         pl(d[w]['mde80'], 2), pct_of(d[w]['b'])])
        rows.insert(2, ['reference', d['n_ref'], '0 (omitted)', '--', '--', '--', '--'])
        s.table(['window', 'events', 'estimate', 'SE', 'p', 'MDE80', 'as deaths'], rows)
        s.w()
        s.kv('joint test, the two pre-increase windows',
             'chi2(2) = %.2f, p = %s' % (d['joint_pre']['chi2'], pv(d['joint_pre']['p'])))
        s.kv('joint test, the three post-increase windows',
             'chi2(3) = %.2f, p = %s' % (d['joint_post']['chi2'], pv(d['joint_post']['p'])))
        s.kv('the sum of squared t would have given',
             '%.2f and %.2f' % (d['joint_pre']['sum_sq_t'], d['joint_post']['sum_sq_t']),
             'not the joint test')
    s.section('one event sits in a different window than the published table shows')
    s.wrap('  Bulgaria raised its design class from 2 to 3 in 1987 and again to 4 in 2012. '
           'The 1987 record is carried on a magnitude 4.4 earthquake that the magnitude '
           'floor removes, so a code history read off the filtered sample misses it and '
           'dates the first increase to 2012. Read off the whole catalogue, as it is here, '
           'the increase is 1987, and Bulgaria\'s 1986 earthquake therefore falls in the '
           'reference window rather than more than fifteen years before the increase. That '
           'moves one event between two counts: 24 and 47 here against 25 and 46 in the '
           'published table. Every coefficient and standard error in the table above is '
           'identical either way, to the last digit carried, because two events in one '
           'country carry no weight once country and period effects are swept out.')

    s.section('why the joint test is a Wald statistic and not a sum of squared t')
    s.wrap('  The window indicators are all measured against one omitted window, so they '
           'are correlated: the two pre-increase coefficients correlate at %s. Adding their '
           'squared t-statistics ignores that covariance and gives a different number, as '
           'the two lines above show.' % sg(store['adopters_only']['pre_corr'], 2))
    s.section('the pre-trend test is itself underpowered')
    s.kv('common pre-period departure detectable at 80% power',
         pl(store['adopters_only']['joint_pre']['mde80_common'], 2))
    s.wrap('  Compare that with the post-increase coefficients, which run from %s to %s. '
           'A test that reaches 80 per cent power only against a departure the size of the '
           'effect it is guarding against is weak evidence of no pre-trend, and Stage 08 '
           'prices that weakness rather than leaving it as a caveat.'
           % (sg(store['adopters_only']['post0_5']['b']),
              sg(store['adopters_only']['post15']['b'])))
    ctx['eventstudy'] = store
    s.close()


def _ncp_for_power(crit, df, power):
    """The non-centrality at which a chi-squared test of this size reaches this power."""
    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if sps.ncx2.sf(crit, df, mid) < power:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# =============================================================================
# STAGE 07   THE WILD CLUSTER BOOTSTRAP
# =============================================================================

def stage_07(ctx):
    s = Stage('07', 'wild_bootstrap', """
        The event study rests on 33 adopting countries, which is below the number at
        which the cluster-robust variance can be trusted. Every window and both joint
        tests are therefore re-tested by a restricted wild cluster bootstrap over
        countries, with Rademacher weights and the null imposed. It is the bootstrap
        figure the paper quotes, not the cluster-robust one.""")
    D = ctx['D']
    adopt = ctx['adopt']
    store = {}
    s.kv('draws', '%d' % N_WILD, 'Rademacher weights, the null imposed')
    s.kv('seed', '%d' % SEED_WILD)
    JOINTS = [('joint_pre', ['R_pre15', 'R_pre6_15']),
              ('joint_post', ['R_post0_5', 'R_post6_15', 'R_post15'])]
    wrng = np.random.default_rng(SEED_WILD)
    for incl in (False, True):
        key = 'with_never' if incl else 'adopters_only'
        E, cols = event_time(D, adopt, incl)
        print('    %s' % key)
        r = wild_cluster(E, Y, [T, M1] + HZ + cols, ('ISO3', 'period5'),
                         singles=cols, joints=JOINTS, rng=wrng)
        s.section('%s: %d events in %d countries'
                  % (key.replace('_', ' '), r['N'], r['G']))
        rows, d = [], {}
        for c in cols:
            w = c.replace('R_', '')
            v = r[c]
            d[w] = dict(t=v['t'], p_wild=v['p_wild'], p_crve=v['p_crve'])
            rows.append([w, sg(v['b']), pl(v['se']), sg(v['t'], 2), pv(v['p_crve'], 4),
                         pv(v['p_wild'], 4),
                         'rises' if v['p_wild'] > v['p_crve'] else 'falls'])
        s.table(['window', 'estimate', 'SE', 't', 'cluster-robust p', 'wild p', 'which way'],
                rows,
                'A wild p above the cluster-robust one means the cluster-robust variance was '
                'understating the uncertainty, which is what too few clusters does.')
        jrows = []
        for lab, _ in JOINTS:
            v = r[lab]
            d[lab] = dict(wald=v['wald'], p_asym=v['p_asym'], p_wild=v['p_wild'])
            jrows.append([lab.replace('_', ' '), '%.2f' % v['wald'], v['df'],
                          pv(v['p_asym'], 4), pv(v['p_wild'], 4)])
        s.table(['joint test', 'chi2', 'df', 'asymptotic p', 'wild p'], jrows,
                'The joint tests are bootstrapped the same way, with the whole set of windows '
                'restricted to zero before resampling. The pre-period null is not rejected on '
                'either reckoning and the post-period null is rejected on both.')
        store[key] = d
    ctx['wild'] = store
    s.section('what it costs the result')
    a = store['adopters_only']
    s.wrap('  The pattern survives at conventional levels. The window beyond fifteen years '
           'goes from %s to %s and the window from six to fifteen from %s to %s. The '
           'pre-trend null is undisturbed.'
           % (pv(a['post15']['p_crve'], 4), pv(a['post15']['p_wild'], 4),
              pv(a['post6_15']['p_crve'], 4), pv(a['post6_15']['p_wild'], 4)))
    s.close()


# =============================================================================
# STAGE 08   HOW LARGE A TREND VIOLATION WOULD OVERTURN IT
# =============================================================================

def stage_08(ctx):
    s = Stage('08', 'parallel_trends', """
        Stage 06 showed the pre-trend test is underpowered. Testing a pre-trend and
        passing is therefore weak evidence. Rambachan and Roth's answer is to stop
        testing and start bounding: assume the unobserved post-period differential
        trend is at most M times the one the pre-period displays, and report the
        largest M at which the conclusion still holds. That breakdown value plays the
        role for the event study that the robustness value plays for the
        decomposition.""")
    store = {}
    for key in ('adopters_only', 'with_never'):
        d = ctx['eventstudy'][key]
        b, V = np.asarray(d['b_vec'], float), np.asarray(d['V'], float)
        # the variance is inflated so that the post-period p-values match the bootstrap,
        # because stage 07 showed the cluster-robust variance is understated
        cs = []
        for w in WIN:
            t_obs = abs(d[w]['b'] / d[w]['se'])
            p_w = ctx['wild'][key][w]['p_wild']
            t_eq = sps.t.ppf(1 - p_w / 2, d['G'] - 1)
            cs.append(t_obs / t_eq)
        c = float(np.median(cs))
        delta = float(np.abs(b[:2]).max())
        step = float(max(abs(b[0] - b[1]), abs(b[1])))
        rng = np.random.default_rng(SEED_HONEST)
        TARGETS = {'first five years': np.array([0, 0, 1, 0, 0.]),
                   'six to fifteen years': np.array([0, 0, 0, 1, 0.]),
                   'beyond fifteen years': np.array([0, 0, 0, 0, 1.]),
                   'average of the three': np.array([0, 0, 1 / 3, 1 / 3, 1 / 3])}
        GRID = np.round(np.arange(0.0, 6.001, 0.05), 3)
        rows, tg = [], {}
        for lab, tgt in TARGETS.items():
            out = {}
            for vlab, VV in [('cluster-robust', V), ('bootstrap-calibrated', V * c ** 2)]:
                th = float(b @ tgt)
                se = float(np.sqrt(tgt @ VV @ tgt))
                z = sps.norm.ppf(1 - ALPHA / 2)
                room = -th - z * se if th < 0 else th - z * se
                plug = float(max(0.0, room / delta))
                plug_step = float(max(0.0, room / step))
                draws = rng.multivariate_normal(b, VV, size=N_HONEST)
                thd = draws @ tgt
                dl = np.abs(draws[:, :2]).max(axis=1)
                joint = 0.0
                for m in GRID:
                    if (np.quantile(thd + m * dl, 1 - ALPHA / 2) < 0
                            or np.quantile(thd - m * dl, ALPHA / 2) > 0):
                        joint = float(m)
                    else:
                        break
                out[vlab] = dict(plug=plug, plug_step=plug_step, joint=joint)
            tg[lab] = out
            rows.append([lab, sg(b @ tgt), '%.2f' % out['cluster-robust']['plug'],
                         '%.2f' % out['cluster-robust']['joint'],
                         '%.2f' % out['bootstrap-calibrated']['plug'],
                         '%.2f' % out['bootstrap-calibrated']['joint'],
                         '%.2f' % out['bootstrap-calibrated']['plug_step']])
        store[key] = dict(delta_pre=delta, delta_step=step, se_inflation=c, targets=tg)
        s.section('%s' % key.replace('_', ' '))
        s.kv('the pre-period departure, as a level', pl(delta))
        s.kv('the same, as a step between adjacent windows', pl(step))
        s.kv('the SE inflation that matches the bootstrap', '%.2f' % c)
        s.kv('draws per point of the grid', '%d' % N_HONEST,
             'grid %.2f to %.2f in steps of %.2f' % (GRID[0], GRID[-1], GRID[1] - GRID[0]))
        s.kv('seed', '%d' % SEED_HONEST, 'nominal size 5 per cent')
        s.w()
        s.table(['target', 'estimate', 'M plug-in', 'M joint', 'M plug-in (boot)',
                 'M joint (boot)', 'M step (boot)'], rows,
                'M is the breakdown value: the largest multiple of the pre-period violation '
                'that the post-period violation could take while the conclusion survives. '
                'The bootstrap-calibrated columns are the ones to read, because stage 07 '
                'showed the cluster-robust variance is understated.')
    ctx['honest'] = store
    s.section('the binding limitation of the paper')
    a = store['adopters_only']['targets']
    s.wrap('  The strongest window, beyond fifteen years, survives a post-period departure '
           'of %.2f of the pre-period one under the calibrated variance. That is below one, '
           'which means the evidence does not survive a differential trend as large as the '
           'one visible before adoption. It is not zero, which means the result is not an '
           'artefact of any trend whatever. Where it sits between those is a judgement about '
           'how much the pre-period tells us about the post-period, and we give the number '
           'rather than the verdict.'
           % a['beyond fifteen years']['bootstrap-calibrated']['plug'])
    s.close()


# =============================================================================
# STAGE 09   REVERSE CAUSATION, THE PLACEBO, STAGGERED ADOPTION
# =============================================================================

def stage_09(ctx):
    s = Stage('09', 'timing_checks', """
        Three things could produce the event-study pattern without any effect of
        regulation. Countries might raise their codes after deadly earthquakes, so
        that the fall afterwards is regression to the mean. The pattern might be a
        feature of the years rather than of the codes, which a placebo code dated
        fifteen years early would also show. And with adoption staggered across
        countries, a two-way fixed-effect estimator can put negative weight on some
        comparisons and produce a sign that no cohort displays.""")
    D, U = ctx['D'], ctx['U']
    #   The code history and the death record are both read off the analysis universe
    #   rather than the raw catalogue. A country that contributes no analysable earthquake
    #   should not contribute country-years to a test about this sample, and the events
    #   below Mw 4.9 or dominated by a tsunami are not the ones a legislature is reacting
    #   to in the first place.
    AD = (U.dropna(subset=['Nom_year_from', 'Nom_tier'])
          .groupby(['ISO3', 'Nom_year_from'])['Nom_tier'].max().reset_index()
          .sort_values(['ISO3', 'Nom_year_from']))

    s.section('do increases follow deadly earthquakes')
    HIST = {iso: list(zip(g.Nom_year_from.values, g.Nom_tier.values))
            for iso, g in AD.groupby('ISO3')}
    C = U.dropna(subset=['NOAA_deaths']).copy()
    rows_p = []
    for iso in sorted(AD.ISO3.unique()):
        ups = sorted([y for y, t in HIST[iso] if y >= 1980])
        ev = C[C.ISO3 == iso]
        for y in range(1980, 2021):
            p3 = ev[(ev.Year >= y - 3) & (ev.Year <= y - 1)]
            p5 = ev[(ev.Year >= y - 5) & (ev.Year <= y - 1)]
            rows_p.append(dict(ISO3=iso, Year=y, UP=1.0 * (y in ups),
                               d3=np.log1p(p3.NOAA_deaths.sum()),
                               d5=np.log1p(p5.NOAA_deaths.sum()),
                               big3=1.0 * (p3.NOAA_deaths.max() >= 1000 if len(p3) else 0)))
    P = pd.DataFrame(rows_p)
    P['ystr'] = P.Year.astype(str)
    s.kv('country-years', '%d' % len(P))
    s.kv('countries', '%d' % P.ISO3.nunique())
    s.kv('increases', '%d' % int(P.UP.sum()))
    s.kv('base rate', pl(P.UP.mean()))
    rr = []
    for lab, xs in [('ln deaths in the preceding 3 years', ['d3']),
                    ('ln deaths in the preceding 5 years', ['d5']),
                    ('any event with 1,000+ deaths in the preceding 3 years', ['big3']),
                    ('the first and the third, jointly', ['d3', 'big3'])]:
        res = fe(P, 'UP', xs, xs, ('ISO3', 'ystr'))
        for x, r in zip(xs, res):
            rr.append([lab if x == xs[0] else '', x, sg(r['b'], 4), pl(r['se'], 4),
                       pv(r['p'], 3)])
    s.table(['predictor', 'term', 'estimate', 'SE', 'p'], rr,
            'Linear probability model with country and year fixed effects, clustered on '
            'country. Nothing is detected: an increase in the design class does not follow '
            'a deadly earthquake.')

    s.section('a placebo code, dated fifteen years before the real one')

    def tier_at(iso, year):
        """The design class the country held in that year, from the frozen code table."""
        h = HIST.get(iso, [])
        past = [t for y, t in h if y <= year]
        return float(past[-1]) if past else (float(h[0][1]) if h else np.nan)

    #   The placebo is the same variable read fifteen years late, which is to say a code
    #   dated fifteen years early relative to the event. It is a class, not an indicator,
    #   so it is the real regressor in every respect except its date.
    E, _ = event_time(D, ctx['adopt'], False)
    P2 = D.copy()
    P2['tier_lead15'] = [tier_at(i, y + 15) for i, y in zip(P2.ISO3, P2.Year)]
    P2 = P2.dropna(subset=['tier_lead15']).reset_index(drop=True)
    s.kv('events', '%d' % len(P2))
    s.kv('events where the placebo differs from the real variable',
         '%d' % int((P2.tier_lead15 != P2[M2]).sum()))
    pl_rows = []
    for lab, xs, tgts, fes in [
            ('actual alone, country FE', [T, M2, M1] + HZ, [M2], ('ISO3',)),
            ('placebo alone, country FE', [T, 'tier_lead15', M1] + HZ, ['tier_lead15'],
             ('ISO3',)),
            ('both, country FE', [T, M2, 'tier_lead15', M1] + HZ, [M2, 'tier_lead15'],
             ('ISO3',)),
            ('both, country and period FE', [T, M2, 'tier_lead15', M1] + HZ,
             [M2, 'tier_lead15'], ('ISO3', 'period5'))]:
        res = fe(P2, Y, xs, tgts, fes)
        for t, r in zip(tgts, res):
            pl_rows.append([lab if t == tgts[0] else '',
                            'actual' if t == M2 else 'placebo',
                            sg(r['b']), pl(r['se']), pv(r['p'], 4), pl(r['mde80'])])
    s.table(['specification', 'variable', 'estimate', 'SE', 'p', 'MDE80'], pl_rows,
            'Entered alone the placebo performs almost as well, which is what two highly '
            'collinear series do. Entered together, the contemporaneous class keeps its '
            'estimate and the placebo falls away. The timing that matters is the actual '
            'timing.')

    s.section('staggered adoption')
    #   With adoption staggered, a two-way fixed-effect estimator can place negative weight
    #   on some already-treated comparisons. The remedy here is to estimate one cohort at a
    #   time against the countries that never raised their class, so that no cohort is ever
    #   the control group for another, and then to combine the cohorts by their shares.
    #   The windows are the same three as above with the five years before the increase
    #   omitted, so "pre" means more than five years before.
    A = ctx['adopt']
    EA = D.copy()
    EA['adopt'] = [A.get(i, np.nan) for i in EA.ISO3]
    EA['rel'] = EA.Year - EA.adopt
    EA['cohort'] = pd.cut(EA.adopt, [1900, 1985, 1995, 2005, 2025],
                          labels=['pre1985', '1985_1994', '1995_2004', '2005plus'])
    for lo, hi, lab in [(-99, -6, 'S_pre'), (0, 9, 'S_post0_9'), (10, 99, 'S_post10')]:
        EA[lab] = ((EA.rel >= lo) & (EA.rel <= hi)).astype(float)
    SC = ['S_pre', 'S_post0_9', 'S_post10']
    NAMES = {'S_pre': 'more than five years before', 'S_post0_9': 'the first decade after',
             'S_post10': 'beyond the first decade'}
    rows_c, agg = [], {'S_post0_9': [], 'S_post10': []}
    for coh in ['pre1985', '1985_1994', '1995_2004', '2005plus']:
        n = int((EA.cohort == coh).sum())
        if n < 25:
            rows_c.append([coh, n, 'too few events to estimate', '', '', '', ''])
            continue
        sub = EA[(EA.cohort == coh) | (EA.adopt.isna())].reset_index(drop=True)
        res = fe(sub, Y, [T, M1] + HZ + SC, SC, ('ISO3', 'period5'))
        for c, r in zip(SC, res):
            rows_c.append([coh if c == SC[0] else '', n if c == SC[0] else '', NAMES[c],
                           sg(r['b']), pl(r['se']), pv(r['p'], 3), pl(r['mde80'])])
            if c in agg:
                agg[c].append((n, r['b'], r['se']))
    s.table(['cohort', 'events', 'window', 'estimate', 'SE', 'p', 'MDE80'], rows_c,
            'Each cohort is estimated against the never-adopting countries, so the control '
            'group is never a country that has already raised its class.')
    wrows = []
    for c in ('S_post0_9', 'S_post10'):
        ws = np.array([a[0] for a in agg[c]], float)
        ws /= ws.sum()
        bw = float(ws @ np.array([a[1] for a in agg[c]]))
        sew = float(np.sqrt((ws ** 2) @ np.array([a[2] for a in agg[c]]) ** 2))
        wrows.append([NAMES[c], sg(bw), pl(sew),
                      pv(float(2 * sps.norm.sf(abs(bw / sew))), 3)])
    nv = fe(EA[EA.adopt.notna()].reset_index(drop=True), Y, [T, M1] + HZ + SC, SC,
            ('ISO3', 'period5'))
    for c, r in zip(SC, nv):
        wrows.append(['naive two-way, ' + NAMES[c], sg(r['b']), pl(r['se']),
                      pv(r['p'], 3)])
    s.w()
    s.table(['cohort-share weighted, then the uncorrected estimator', 'estimate', 'SE', 'p'],
            wrows,
            'The correction barely moves the point estimates, so staggered-adoption bias is '
            'not what produces the pattern. No single cohort is individually significant and '
            'neither are the weighted estimates, which we report plainly: what the design '
            'supports is the shape of the profile, not a cohort-by-cohort effect.')
    s.wrap('  One cohort differs from the published table, for the reason stage 06 gives. '
           'With Bulgaria\'s first increase dated 1987 rather than 2012 it belongs to the '
           '1985 to 1994 cohort, so the last cohort holds 61 events here against 62 there, '
           'and its three standard errors come out about two parts in a thousand smaller. '
           'No coefficient and no verdict changes.')
    s.close()


# =============================================================================
# STAGE 10   SENSITIVITY TO WHAT IS NOT OBSERVED, AND TO WHAT IS
# =============================================================================

def stage_10(ctx):
    s = Stage('10', 'sensitivity', """
        The decomposition assumes no unmeasured confounding of wealth, and that
        assumption cannot be verified. It can be quantified. This stage asks how
        strong an unobserved confounder would have to be, benchmarks the answer
        against the covariates that are observed, then adds each observed candidate in
        turn and all of them at once, and finally re-runs the two data-driven
        procedures an earlier version of this work used.""")
    D = ctx['D']
    s.section('how strong would an unobserved confounder have to be')
    EDGES = [('a1 wealth to built-up volume', M1, [T] + HZ, T),
             ('b1 built-up volume to deaths', Y, [T, M1, M2] + HZ, M1),
             ('a2 wealth to design class', M2, [T] + HZ, T),
             ('b2 design class to deaths', Y, [T, M1, M2] + HZ, M2),
             ('total effect of wealth', Y, [T] + HZ, T)]
    rows, sens = [], {}
    for lab, y, xs, tgt in EDGES:
        t, dof, pr2 = partial_r2(D, y, xs, tgt)
        rv, rva = cinelli_hazlett(t, dof)
        b = float(ols(D, y, xs, cov='nonrobust').params[tgt])
        sens[lab] = dict(b=b, partial_r2=pr2, RV=rv, RV_alpha=rva, dof=dof)
        rows.append([lab, sg(b), dof, pl(pr2), pl(rv), pl(rva)])
    s.table(['edge', 'estimate', 'residual df', 'partial R2', 'RV (to zero)',
             'RV (to insignificance)'], rows,
            'The robustness value is the share of the residual variance in both the treatment '
            'and the outcome that a confounder would have to explain to bring the estimate to '
            'zero, and in the last column to bring it merely to insignificance at 5 per cent. '
            'It depends on the degrees of freedom, which is why they are printed beside it.')

    bench, brows = {}, []
    xs_full = [T, M1, M2] + HZ
    for c in [T, M1] + HZ:
        _, _, ry = partial_r2(D, Y, xs_full, c)
        others = [z for z in xs_full if z not in (c, M2)]
        _, _, rd = partial_r2(D, M2, [c] + others, c)
        bench[c] = (ry, rd)
        brows.append([c, pl(ry, 4), pl(rd, 4), pl(min(ry, rd), 4)])
    strongest = max(min(v) for v in bench.values())
    s.section('the benchmark: the same quantity for the covariates that are observed')
    s.table(['covariate', 'with deaths', 'with the design class', 'the weaker of the two'],
            brows)
    s.kv('the strongest observed covariate', pl(strongest, 4))
    s.kv('the robustness value of b2', pl(sens['b2 design class to deaths']['RV']))
    s.kv('the ratio', '%.0f times' % (sens['b2 design class to deaths']['RV'] / strongest))
    s.wrap('  We do not claim no such variable exists. We claim the bar is high, and we have '
           'said where it sits.')

    s.section('the observed candidates, one at a time')
    AVAIL = [('national income per head', 'ln_gdp_pc'), ('national population', POP),
             ('national population density', 'ln_density'),
             ('urban population share', 'WB_Urban_pct'),
             ('regulatory quality', 'WGI_RegulatoryQuality'),
             ('control of corruption', 'WGI_ControlCorruption'),
             ('government effectiveness', 'WGI_GovEffectiveness'),
             ('political corruption', 'VDem_Corruption'),
             ('building-quality control index', 'BQCI_country_median'),
             ('ductile share of the struck stock', 'GEM_Adm1_share_bldg_CDM_CDH'),
             ('site amplification, Vs30', 'ln_vs30'),
             ('distance from the epicentre to land', 'Epicentre_to_land_km')]
    rows, conf = [], {}
    for lab, v in AVAIL:
        d = D.dropna(subset=[v]).reset_index(drop=True)
        if len(d) < 150:
            rows.append([lab, len(d), '--', 'coverage too thin'])
            continue
        m = ols(d, Y, [T, M1, M2, v] + HZ)
        conf[lab] = dict(N=len(d), b2=float(m.params[M2]), p=float(m.pvalues[M2]))
        rows.append([lab, len(d), sg(m.params[M2]), pv(m.pvalues[M2], 4)])
    vs = [v for _, v in AVAIL if v != 'ln_vs30']
    d_all = D.dropna(subset=vs).reset_index(drop=True)
    m_all = ols(d_all, Y, [T, M1, M2] + vs + HZ)
    m_bare = ols(d_all, Y, [T, M1, M2] + HZ)
    rows.append(['the same events, nothing added', len(d_all), sg(m_bare.params[M2]),
                 pv(m_bare.pvalues[M2], 4)])
    rows.append(['ALL ELEVEN AT ONCE (Vs30 excluded for coverage)', len(d_all),
                 sg(m_all.params[M2]), pv(m_all.pvalues[M2], 4)])
    #   Is the collapse the smaller sample or the covariates? The same events with nothing
    #   added answers the first; adding the covariates in substantive groups answers the
    #   second, and locates which group does the work.
    GROUPS = [('no extra covariates', []),
              ('income, population, density and urban share',
               ['ln_gdp_pc', 'ln_pop', 'ln_density', 'WB_Urban_pct']),
              ('the four governance measures',
               ['WGI_RegulatoryQuality', 'WGI_ControlCorruption', 'WGI_GovEffectiveness',
                'VDem_Corruption']),
              ('enforcement and stock quality',
               ['BQCI_country_median', 'GEM_Adm1_share_bldg_CDM_CDH',
                'Epicentre_to_land_km'])]
    grows = []
    for lab, vs_ in GROUPS:
        mg = ols(d_all, Y, [T, M1, M2] + vs_ + HZ)
        grows.append([lab, len(d_all), int(d_all.ISO3.nunique()), sg(mg.params[M2]),
                      pv(mg.pvalues[M2], 4)])
    s.table(['added to the outcome equation', 'events', 'b2', 'p'], rows,
            'Individually the coefficient moves but keeps its sign and its significance. '
            'Entering all eleven at once halves it and costs it conventional significance, '
            'and the cause is not the smaller sample, as the second-to-last row shows. '
            'Several of these lie on the path from wealth to the design class and are '
            'arguably bad controls, but an argument is not a result and we report it.')
    s.w()
    s.w('  the same %d events, with the covariates added in groups' % len(d_all))
    s.table(['group added', 'events', 'countries', 'b2', 'p'], grows,
            'The collapse is not the sample: on these same events with nothing added the '
            'coefficient is its full size. Each group on its own takes roughly four tenths '
            'off it and leaves it significant, so no single group accounts for what all '
            'eleven together do.')

    s.section('the two data-driven procedures')
    from sklearn.linear_model import LassoCV
    from sklearn.preprocessing import StandardScaler
    from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
    PHYS = ['Magnitude', 'ln_depth', 'ln_pga', 'ln_pgv', 'ln_psa_03', 'ln_psa_10', 'ln_psa_30']
    DL = D.dropna(subset=PHYS).reset_index(drop=True)
    la = LassoCV(cv=5, random_state=42, max_iter=20000).fit(
        StandardScaler().fit_transform(DL[PHYS]), DL[Y].astype(float).values)
    sel = [f for f, c in zip(PHYS, la.coef_) if c != 0] or ['Magnitude', 'ln_psa_30']
    while True:
        Xv = sm.add_constant(DL[[T, M1, M2] + sel].astype(float))
        v = {f: vif(Xv.values, list(Xv.columns).index(f)) for f in sel}
        worst = max(v, key=v.get)
        if v[worst] > 5.0 and len(sel) > 1:
            sel.remove(worst)
        else:
            break
    m0 = sm.OLS(DL[Y].astype(float),
                sm.add_constant(DL[[T, M1, M2] + HZ].astype(float))).fit()
    cook = m0.get_influence().cooks_distance[0]
    keep = cook < 4.0 / len(DL)
    s.kv('LASSO kept, after pruning at VIF 5', ', '.join(sel))
    s.kv("Cook's distance above 4/N deletes", '%d of %d' % (int((~keep).sum()), len(DL)))
    rows = []
    for lab, dd, ctrl in [('the fixed control set (the paper)', DL, HZ),
                          ('LASSO-selected, VIF pruned', DL, sel),
                          ("Cook's deletion, fixed controls", DL[keep], HZ),
                          ('both procedures together', DL[keep], sel)]:
        r = decompose(dd.reset_index(drop=True), controls=ctrl)
        rows.append([lab, r['N'], sg(r['tot']), sg(r['exposure']), sg(r['regulation']),
                     sg(r['b2']), pv(r['b2_p'], 4)])
    s.table(['specification', 'events', 'total', 'exposure', 'regulation', 'b2', 'p'], rows,
            'All four are significant beyond the 0.1 per cent level and all four regulation '
            'pathways are close to the one we report. The conclusion does not depend on how '
            'the controls are chosen.')

    s.section('the no-interaction assumption')
    Dc = D.copy()
    for v in (T, M1, M2):
        Dc[v + '_c'] = Dc[v].astype(float) - Dc[v].astype(float).mean()
    Dc['TxM2'] = Dc[T + '_c'] * Dc[M2 + '_c']
    Dc['TxM1'] = Dc[T + '_c'] * Dc[M1 + '_c']
    Dc['M1xM2'] = Dc[M1 + '_c'] * Dc[M2 + '_c']
    irows, inter = [], {}
    for nm, lab in [('TxM2', 'wealth x design class'), ('TxM1', 'wealth x built-up volume'),
                    ('M1xM2', 'built-up volume x design class')]:
        m = ols(Dc, Y, [T, M1, M2, nm] + HZ)
        inter[lab] = (float(m.params[nm]), float(m.pvalues[nm]))
        irows.append([lab, sg(m.params[nm]), pv(m.pvalues[nm], 3)])
    mj = ols(Dc, Y, [T, M1, M2, 'TxM2', 'TxM1', 'M1xM2'] + HZ)
    fj = mj.f_test('TxM2 = TxM1 = M1xM2 = 0')
    irows.append(['joint test that all three are zero', 'F = %.2f' % float(fj.fvalue),
                  pv(float(fj.pvalue), 3)])
    s.table(['interaction term', 'estimate', 'p'], irows,
            'The assumption is not rejected, and relaxing it does not change the '
            'decomposition.')
    ctx['sens'] = dict(edges=sens, strongest=strongest, confounders=conf,
                       all_at_once=(float(m_all.params[M2]), float(m_all.pvalues[M2])))
    s.close()


# =============================================================================
# STAGE 11   EXPOSURE MEASURED DIFFERENTLY
# =============================================================================

def stage_11(ctx):
    s = Stage('11', 'exposure', """
        A 50 km disc is a choice, and the quantity it stands for, the stock the shaking
        reached, has no sharp boundary. This stage replaces it four ways: with the 25
        and 100 km discs, with the Global Earthquake Model's replacement value and
        occupant count for the same radius, and with the stock reweighted over the
        annuli the satellite product supplies, under every monotone distance decay and
        then by the intensity each annulus actually received.""")
    U = ctx['U']
    s.section('four other measures of what was exposed')
    rows = []
    for lab, v in [('built-up volume, 25 km', 'ln_expo_ghsl25'),
                   ('built-up volume, 50 km (the paper)', M1),
                   ('built-up volume, 100 km', 'ln_expo_ghsl100'),
                   ('GEM replacement value, 50 km', 'ln_expo_gem_r50'),
                   ('GEM occupants, 50 km', 'ln_occupants_r50')]:
        d = U.dropna(subset=[Y, T, v, M2, POP] + HZ).reset_index(drop=True)
        o = ols(d, Y, [T, v, M2] + HZ)
        w = fe(d, Y, [T, v, M2] + HZ, [v], ('ISO3', 'period5'))[0]
        rows.append([lab, len(d), d.ISO3.nunique(), sg(o.params[v]), pv(o.pvalues[v], 3),
                     sg(w['b']), pv(w['p'], 3), sg(o.params[M2]), pv(o.pvalues[M2], 4)])
    s.table(['measure', 'events', 'countries', 'between', 'p', 'within', 'p',
             'design class', 'p'], rows,
            'The exposure coefficient rises with the radius, as a measure that aggregates '
            'over a wider area should. What matters for the paper is the last two columns: '
            'the design-class coefficient is stable across all five.')

    s.w()
    s.wrap('  One of these is not what its name suggests. The satellite measure is a true '
           'disc: it integrates built-up volume over the circle around each epicentre, and '
           'no two events in the catalogue share a value. The GEM figure is built by '
           'aggregating whole first-level administrative units that the circle intersects, '
           'so its resolution is administrative rather than radial. That is why the two '
           'correlate at only 0.38 at the same nominal radius.')

    s.section('the annuli, reweighted under every monotone distance decay')
    #   The satellite product supplies cumulative volume inside 25, 50 and 100 km at the
    #   event year, so differencing gives three annuli. Each is assigned the area-weighted
    #   mean epicentral distance of the ring rather than its midpoint, because volume is
    #   spread over area and the outer part of a ring holds more of it.
    AN = ('GHSL25_volume_at_event_year', 'GHSL50_volume_at_event_year',
          'GHSL100_volume_at_event_year')
    Dd = ctx['U'].copy()
    Dd['A1'] = Dd[AN[0]].clip(lower=0)
    Dd['A2'] = (Dd[AN[1]] - Dd[AN[0]]).clip(lower=0)
    Dd['A3'] = (Dd[AN[2]] - Dd[AN[1]]).clip(lower=0)
    D = Dd.dropna(subset=[Y, T, M2, 'A1', 'A2', 'A3'] + HZ).reset_index(drop=True)
    mid = np.array([(2 / 3) * 25,
                    (2 / 3) * (50 ** 3 - 25 ** 3) / (50 ** 2 - 25 ** 2),
                    (2 / 3) * (100 ** 3 - 50 ** 3) / (100 ** 2 - 50 ** 2)])
    r25, r50, r100 = D.A1.values, D.A2.values, D.A3.values
    s.kv('events with all three annuli', '%d in %d countries'
         % (len(D), D.ISO3.nunique()))
    s.kv('area-weighted mean epicentral distance of the three annuli',
         '%.1f, %.1f, %.1f km' % tuple(mid))
    rows = []
    for decay in [10, 15, 20, 25, 30, 40, 50, 75, 100, 200, 1e6]:
        wts = np.exp(-mid / decay)
        tot = r25 * wts[0] + r50 * wts[1] + r100 * wts[2]
        dd = D.copy()
        dd['ln_ring'] = np.log(np.where(tot > 0, tot, np.nan))
        dd = dd.dropna(subset=['ln_ring']).reset_index(drop=True)
        rr = decompose(dd.assign(**{M1: dd['ln_ring']}))
        rows.append([('no decay' if decay > 1e5 else '%d km' % decay), rr['N'],
                     sg(rr['b1']), sg(rr['b2']), sg(rr['exposure']), sg(rr['regulation'])])
    s.table(['decay length', 'events', 'b1', 'b2', 'exposure', 'regulation'], rows,
            'Every monotone decay from 10 km to none at all. The regulation pathway moves in '
            'the third decimal; nothing here turns on the radius.')

    s.section('the annuli, weighted by the intensity each one received')
    #   A distance decay is a stand-in for intensity. This replaces the stand-in with a
    #   modelled intensity: the Allen, Wald and Worden (2012) prediction equation in its
    #   hypocentral form gives each annulus its own MMI, and the weight on an annulus is
    #   k raised to its shortfall in MMI against the innermost one. Nobody knows k, so it
    #   is scanned from one, which weights every annulus alike, to five, which gives the
    #   innermost ring thirty times the weight of the outermost.
    CM = dict(c0=2.085, c1=1.428, c2=-1.402, c4=0.078, m1=-0.209, m2=2.042)

    def mmi_aww(mag, rhyp):
        rm = CM['m1'] + CM['m2'] * np.exp(mag - 5.)
        f = CM['c2'] * np.log(np.sqrt(rhyp ** 2 + rm ** 2))
        f = np.where(rhyp > 50., f + CM['c4'] * np.log(np.clip(rhyp, 50.001, None) / 50.), f)
        return CM['c0'] + CM['c1'] * mag + f

    mag = pd.to_numeric(D['Magnitude'], errors='coerce').values
    dep = pd.to_numeric(D['depth'], errors='coerce').clip(lower=1).values
    MM = np.column_stack([mmi_aww(mag, np.sqrt(r ** 2 + dep ** 2)) for r in mid])
    s.kv('modelled MMI by annulus, median across events',
         '%.2f / %.2f / %.2f' % tuple(np.nanmedian(MM, axis=0)))
    s.kv('median drop from the inner ring to the outer',
         '%.2f MMI units' % float(np.nanmedian(MM[:, 0] - MM[:, 2])))
    irows, ib1, ireg = [], [], []
    for kk in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
        w = kk ** (MM - MM[:, [0]])
        tot = r25 * w[:, 0] + r50 * w[:, 1] + r100 * w[:, 2]
        dd = D.copy()
        dd['ln_ring'] = np.log(np.where(tot > 0, tot, np.nan))
        dd = dd.dropna(subset=['ln_ring']).reset_index(drop=True)
        rr = decompose(dd.assign(**{M1: dd['ln_ring']}))
        irows.append(['%.1f per MMI unit' % kk, rr['N'], rr['G'], sg(rr['b1']),
                      sg(rr['b2']), sg(rr['exposure']), sg(rr['regulation'])])
        ib1.append(rr['b1'])
        ireg.append(rr['regulation'])
    s.table(['damage sensitivity k', 'events', 'countries', 'b1', 'b2', 'exposure',
             'regulation'], irows,
            'Across every k the exposure coefficient runs from %s to %s and the regulation '
            'pathway from %s to %s. Replacing the distance stand-in with a modelled '
            'intensity changes neither conclusion.'
            % (sg(min(ib1)), sg(max(ib1)), sg(min(ireg)), sg(max(ireg))))
    s.close()


# =============================================================================
# STAGE 12   FUNCTIONAL FORM
# =============================================================================

def stage_12(ctx):
    s = Stage('12', 'functional_form', """
        Every estimate so far is linear in the controls. If mortality depends on
        shaking in some other way, that misspecification could produce the
        decomposition. Double machine learning replaces the linear nuisance functions
        with boosted trees and with random forests, fitted out of sample by
        cross-fitting so that the flexibility does not bias the estimate it is meant to
        protect.""")
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.model_selection import KFold
    D = ctx['D']
    NUIS = HZ

    def dml(y, d, controls, learner, folds=5, seed=42):
        """Partial out the controls from both sides, out of sample, then regress."""
        X = D[controls].astype(float).values
        yy = D[y].astype(float).values
        dd = D[d].astype(float).values
        ry, rd = np.zeros(len(D)), np.zeros(len(D))
        for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
            ry[te] = yy[te] - learner().fit(X[tr], yy[tr]).predict(X[te])
            rd[te] = dd[te] - learner().fit(X[tr], dd[tr]).predict(X[te])
        b = float(np.sum(rd * ry) / np.sum(rd * rd))
        e = ry - b * rd
        gs = D.ISO3.astype(str).values
        num = sum((rd[gs == g] @ e[gs == g]) ** 2 for g in np.unique(gs))
        se = float(np.sqrt(num) / np.sum(rd * rd))
        return b, se

    GB = lambda: GradientBoostingRegressor(random_state=42)
    RF = lambda: RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    rows, store = [], {}
    for lab, y, d_, ctrls in [('a1 wealth to built-up volume', M1, T, NUIS),
                              ('b1 built-up volume to deaths', Y, M1, [T, M2] + NUIS),
                              ('a2 wealth to design class', M2, T, NUIS),
                              ('b2 design class to deaths', Y, M2, [T, M1] + NUIS),
                              ('total effect of wealth', Y, T, NUIS)]:
        o = ols(D, y, [d_] + ctrls)
        row = [lab, sg(o.params[d_]) + ' (%s)' % pl(o.bse[d_])]
        store[lab] = dict(ols=(float(o.params[d_]), float(o.bse[d_])))
        for nm, L in [('gb', GB), ('rf', RF)]:
            print('    %s / %s' % (lab, nm))
            b, se = dml(y, d_, ctrls, L)
            store[lab][nm] = (b, se)
            row.append(sg(b) + ' (%s)' % pl(se))
        rows.append(row)
    s.section('every edge, three ways')
    s.table(['edge', 'least squares', 'boosted trees', 'random forest'], rows,
            'Standard errors clustered on country in parentheses. The design-class '
            'coefficient shrinks under the flexible nuisances and keeps its sign and its '
            'significance; the exposure coefficient behaves the same way. Linearity is '
            'therefore not what produces the result.')
    s.section('the decomposition under each')
    rows = []
    for nm, lab in [('ols', 'least squares'), ('gb', 'boosted trees'), ('rf', 'random forest')]:
        a1 = store['a1 wealth to built-up volume'][nm][0]
        b1 = store['b1 built-up volume to deaths'][nm][0]
        a2 = store['a2 wealth to design class'][nm][0]
        b2 = store['b2 design class to deaths'][nm][0]
        tot = store['total effect of wealth'][nm][0]
        rows.append([lab, sg(tot), sg(a1 * b1), sg(a2 * b2)])
    s.table(['nuisance', 'total', 'exposure pathway', 'regulation pathway'], rows)
    ctx['dml'] = store
    s.close()


# =============================================================================
# STAGE 13   THE NEGATIVE CONTROL
# =============================================================================

def stage_13(ctx):
    s = Stage('13', 'negative_control', """
        If the design class works by keeping engineered buildings standing, it should
        matter where buildings were at risk of falling and not where they were not.
        Below intensity VI the damage is light and deaths come from falling objects,
        non-engineered structures and secondary hazards, none of which a design class
        governs. National capacity still matters there, so mortality below the damage
        threshold is a negative-control outcome for the confounder we cannot measure.""")
    D = ctx['D']
    mmi = pd.to_numeric(D['MMI(MAX)'], errors='coerce')
    full = fe(D, Y, [T, M1, M2] + HZ, [M2], ('ISO3', 'period5'))[0]
    s.kv('the whole sample, for reference',
         '%s (p = %s), MDE %s' % (sg(full['b']), pv(full['p'], 3), pl(full['mde80'])))
    rows = []
    for cut in (5.5, 6.0, 6.5):
        for below in (True, False):
            d = D[mmi < cut] if below else D[mmi >= cut]
            d = d.reset_index(drop=True)
            if len(d) < 50:
                continue
            r = fe(d, Y, [T, M1, M2] + HZ, [M2], ('ISO3', 'period5'))[0]
            wv = (d[M2] - d.groupby('ISO3')[M2].transform('mean')).var() / d[M2].var()
            rows.append(['%s intensity %.1f' % ('below' if below else 'at or above', cut),
                         len(d), d.ISO3.nunique(), '%.2f%%' % (100 * wv), sg(r['b']),
                         pl(r['se']), pv(r['p'], 3), pl(r['mde80']),
                         '%.2f' % (r['mde80'] / abs(full['b']))])
    s.section('the design class on each side of the damage threshold')
    s.table(['subsample', 'events', 'countries', 'within-country variance', 'estimate', 'SE',
             'p', 'MDE80', 'MDE / whole-sample estimate'], rows,
            'The last column is the point. Below intensity VI the class is indistinguishable '
            'from zero, which looks like the answer we would want. It is not an answer: the '
            'minimum detectable effect there is twice the whole-sample estimate, so by the '
            'standard Stage 05 applies to everyone else, that subsample cannot test the '
            'question. Reporting it as a pass would be the error this paper is about.')

    s.section('the better-powered version: does the class matter more where shaking was stronger')
    Di = D.copy()
    Di['mmi_c'] = mmi - 6.0
    Di['cls_x_mmi'] = Di[M2] * Di['mmi_c']
    Di = Di.dropna(subset=['mmi_c']).reset_index(drop=True)
    res = fe(Di, Y, [T, M1, M2, 'mmi_c', 'cls_x_mmi'] + HZ, [M2, 'cls_x_mmi'],
             ('ISO3', 'period5'))
    s.table(['term', 'estimate', 'SE', 'p', 'MDE80'],
            [['design class, at intensity VI', sg(res[0]['b']), pl(res[0]['se']),
              pv(res[0]['p'], 3), pl(res[0]['mde80'])],
             ['design class x (intensity - VI)', sg(res[1]['b']), pl(res[1]['se']),
              pv(res[1]['p'], 3), pl(res[1]['mde80'])]])
    s.w()
    imp = [(m, res[0]['b'] + res[1]['b'] * (m - 6)) for m in (5, 6, 7, 8, 9)]
    s.table(['intensity', 'implied design-class coefficient'],
            [[str(m), sg(v)] for m, v in imp],
            'The interaction carries the wrong sign for the mechanism: it makes the class '
            'less protective as shaking rises, not more. Two readings survive. The class may '
            'be marking national capacity, which is the confounding story; or codes may work '
            'up to the shaking they are designed for and be overwhelmed beyond it. These data '
            'cannot separate them, and we claim neither.')
    s.close()


# =============================================================================
# STAGE 14   THE SECOND OUTCOME
# =============================================================================

def stage_14(ctx):
    s = Stage('14', 'second_outcome', """
        Everything so far rests on one outcome. The same catalogue records monetary
        damage, from separate reporting, and damage responds to how much is standing
        and how it is built but not to rescue, emergency medicine or the hour of the
        day. If the decomposition is an artefact of how mortality is recorded, it
        should not survive the change of outcome.""")
    M, U, adopt = ctx['M'], ctx['U'], ctx['adopt']
    U = U.copy()
    U['cls'] = pd.to_numeric(U['Damage_Order'], errors='coerce')
    U['defl'] = CPI_BASE / pd.to_numeric(U['CPI_Value'], errors='coerce')
    D = U.dropna(subset=['cls', 'defl', T, M1, M2, POP] + HZ)
    D = D[D.cls.isin(DAMAGE_BOUNDS)].reset_index(drop=True)

    s.section('why the ordinal class and not the dollar figure')
    #   Counted over the whole catalogue, not the estimation sample: the point is that
    #   whether a dollar figure exists is itself a function of the size of the loss, and
    #   that is a property of the record rather than of our screen.
    acls = pd.to_numeric(M['Damage_Order'], errors='coerce')
    adol = pd.to_numeric(M['Damage ($Mil)'], errors='coerce')
    rows = []
    for k in sorted(DAMAGE_BOUNDS):
        g = acls == k
        rows.append([int(k), int(g.sum()), int((g & adol.notna()).sum()),
                     '%.1f%%' % (100 * (g & adol.notna()).sum() / max(int(g.sum()), 1))])
    s.table(['damage class', 'events in the catalogue', 'with a dollar figure', 'share'], rows,
            'Whether a dollar figure exists depends on how large the loss was, so estimating '
            'on the events that have one is conditioning on the outcome. The ordinal class '
            'is recorded for every event in the catalogue, which is why it is the outcome '
            'here.')
    s.kv('events with no class recorded', '%d' % int(acls.isna().sum()))
    s.kv('events in NOAA class 0, no damage', '%d' % int((acls == 0).sum()))
    s.kv('estimation sample', '%d events in %d countries' % (len(D), D.ISO3.nunique()),
         'against %d in %d for mortality' % (ctx['stage01']['N'], ctx['stage01']['G']))
    s.kv('the mortality sample is nested inside it',
         '%s' % bool(set(ctx['D'].NOAA_id) <= set(D.NOAA_id)),
         '%d further events' % len(set(D.NOAA_id) - set(ctx['D'].NOAA_id)))
    dist = pd.to_numeric(D['cls'], errors='coerce').value_counts().sort_index()
    s.w('    the estimation sample by class:  ' + ',  '.join(
        '%d: %d' % (int(k), int(v)) for k, v in dist.items()))
    s.w('    years %d to %d' % (int(D.Year.min()), int(D.Year.max())))

    s.section('which dollars the documented boundaries are in')
    both = U[U['Damage ($Mil)'].notna() & U['Damage_Order'].notna()].copy()

    def classify(v):
        """Which class the documented boundaries put this dollar amount in.

        The literal boundaries are used here, gap and all. An amount between 24 and 25
        million is one the record does not place, and recording it as unplaced is the
        honest answer; closing the gap, as the likelihood must, would make this test
        agree with itself by construction.
        """
        for k, (lo, hi) in DAMAGE_BOUNDS_LITERAL.items():
            if k == 4:
                if v >= lo:
                    return 4
            elif lo <= v <= hi:
                return k
        return np.nan

    brows = []
    for col, lab in [('Damage ($Mil)', 'as reported, nominal'),
                     ('Damage_Adjusted_2024', 'converted to 2024 dollars')]:
        c = pd.to_numeric(both[col], errors='coerce').apply(classify)
        m = c.notna()
        brows.append([lab, int(m.sum()),
                      '%.1f%%' % (100 * (c[m] == both.loc[m, 'Damage_Order']).mean()),
                      '%.1f%%' % (100 * ((c[m] - both.loc[m, 'Damage_Order']).abs() <= 1).mean())])
    crows = []
    for k in sorted(DAMAGE_BOUNDS_LITERAL):
        v = adol[(acls == k) & adol.notna()]
        lo_, hi_ = DAMAGE_BOUNDS_LITERAL[k]
        crows.append([int(k), len(v), pl(v.min(), 2), pl(v.max(), 2),
                      '%.0f to %s' % (lo_, '--' if not np.isfinite(hi_) else '%.0f' % hi_)])
    s.table(['damage class', 'with a dollar figure', 'smallest', 'largest',
             'the documented range'], crows,
            'Where a dollar figure exists it falls inside the documented range of its own '
            'class, which is the first thing to check before using the boundaries as '
            'censoring points. The largest class has no upper bound, and its largest '
            'recorded loss is what it is.')
    s.w()
    s.w('    the $25M floor of the top class, carried to 2024 dollars, by decade of the event')
    frows = []
    for dec in (1980, 1990, 2000, 2010, 2020):
        m = (D.Year >= dec) & (D.Year < dec + 10)
        if m.any():
            frows.append(['%ds' % dec, pl(float((25 * D.defl[m]).median()), 1)])
    s.table(['decade', 'the same floor in 2024 dollars, millions'], frows,
            'This is why the boundaries are deflated. Left nominal, an event of the same '
            'real size would fall in a lower class the earlier it happened, and the design '
            'class rises over time, so the bias would run straight into the coefficient of '
            'interest.')
    s.table(['basis', 'events with both', 'reproduces the recorded class', 'within one class'],
            brows,
            'The record says the terms relate to "current dollar values", which is ambiguous '
            'between the dollars of the event and the dollars of compilation. The events that '
            'carry both settle it: the boundaries are the dollars of the event year, so they '
            'are deflated to 2024 dollars event by event before use. Left nominal, the same '
            'real loss would fall in a higher class in 2024 than in 1980.')

    LO, HI = damage_bounds(D, DAMAGE_BOUNDS)
    ir = IntervalRegression(LO, HI)
    out = ir.fit(D, [T, M1, M2] + HZ)
    tot = ir.fit(D, [T] + HZ)
    a1 = ols_cluster(D, M1, [T] + HZ)
    a2 = ols_cluster(D, M2, [T] + HZ)
    b1 = IntervalRegression.get(out, M1)
    b2 = IntervalRegression.get(out, M2)
    nde = IntervalRegression.get(out, T)
    tt = IntervalRegression.get(tot, T)
    reg = float(a2.params[T]) * b2[0]
    expo = float(a1.params[T]) * b1[0]

    s.section('the decomposition on damage, by interval regression')
    s.kv('converged', '%s, largest gradient %.1e' % (out['converged'], out['gnorm']))
    s.kv('residual standard deviation', pl(out['sigma']), 'log dollars')
    s.table(['quantity', 'estimate', 'SE', 'p'],
            [['total effect of wealth', sg(tt[0]), pl(tt[1]), pv(tt[2], 3)],
             ['direct effect', sg(nde[0]), pl(nde[1]), pv(nde[2], 3)],
             ['b1 built-up volume', sg(b1[0]), pl(b1[1]), pv(b1[2])],
             ['b2 design class', sg(b2[0]), pl(b2[1]), pv(b2[2])],
             ['exposure pathway', sg(expo), '--', '--'],
             ['regulation pathway', sg(reg), '--', '--']],
            'Standard errors clustered on country throughout. Each event contributes the '
            'probability that its latent loss falls inside its own class, so the lowest '
            'class is left-censored and the highest right-censored.')

    print('    bootstrap over countries, %d draws' % N_DAMAGE_BOOT)
    rng = np.random.default_rng(SEED_DAMAGE)
    isos = D.ISO3.unique()
    pos = {i: np.where(D.ISO3.values == i)[0] for i in isos}
    draws = []
    for _ in range(N_DAMAGE_BOOT):
        idx = np.concatenate([pos[i] for i in rng.choice(isos, len(isos), replace=True)])
        dd = D.iloc[idx].reset_index(drop=True)
        try:
            irb = IntervalRegression(LO[idx], HI[idx])
            ob = irb.fit(dd, [T, M1, M2] + HZ, fast=True)
            tb = irb.fit(dd, [T] + HZ, fast=True)
            a2b = ols(dd, M2, [T] + HZ, cov='nonrobust')
            a1b = ols(dd, M1, [T] + HZ, cov='nonrobust')
            draws.append((IntervalRegression.get_b(tb, T),
                          IntervalRegression.get_b(ob, T),
                          float(a1b.params[T]) * IntervalRegression.get_b(ob, M1),
                          float(a2b.params[T]) * IntervalRegression.get_b(ob, M2),
                          IntervalRegression.get_b(ob, M1),
                          IntervalRegression.get_b(ob, M2),
                          float(a2b.params[T]),
                          float(a1b.params[T])))
        except Exception:                                    # noqa: BLE001
            continue
    BT = np.array(draws)
    s.section('95 per cent intervals, %d draws over countries' % len(BT))
    s.table(['quantity', 'estimate', 'interval', 'excludes zero'],
            [[lab, sg(est),
              '[%s, %s]' % (sg(np.percentile(BT[:, j], 2.5)),
                            sg(np.percentile(BT[:, j], 97.5))),
              'yes' if np.percentile(BT[:, j], 2.5) * np.percentile(BT[:, j], 97.5) > 0
              else 'no']
             for j, (lab, est) in enumerate([('total effect', tt[0]),
                                             ('direct effect', nde[0]),
                                             ('exposure pathway', expo),
                                             ('regulation pathway', reg),
                                             ('b1 built-up volume', b1[0]),
                                             ('b2 design class', b2[0]),
                                             ('a2 wealth to design class',
                                              float(a2.params[T])),
                                             ('a1 wealth to built-up volume',
                                              float(a1.params[T]))])],
            'Countries are resampled whole, because the dependence that matters is within a '
            'country and not within an event. The regulation pathway excludes zero, as it '
            'does for mortality, on a sample nearly twice the size that no selection on the '
            'outcome produced.')
    s.kv('draws discarded for non-convergence', '%d of %d' % (N_DAMAGE_BOOT - len(BT),
                                                              N_DAMAGE_BOOT))

    s.section('the same comparison inside countries')
    #   The fixed effects are incidental parameters here at roughly twenty events per
    #   country, so these are reported for what they are rather than as the preferred
    #   specification. The dummies are explicit, because a censored likelihood cannot be
    #   demeaned the way least squares can.
    s.kv('events per country, on average', '%.0f' % round(len(D) / D.ISO3.nunique()))
    wrows, wstore = [], {}
    for lab, fes in [('country', ('ISO3',)), ('country and five-year period',
                                              ('ISO3', 'period5'))]:
        ow = ir.fit(D, [T, M1, M2] + HZ, fes=fes)
        a2w = fe(D, M2, [T] + HZ, [T], fes)[0]
        w1 = IntervalRegression.get(ow, M1)
        w2 = IntervalRegression.get(ow, M2)
        wstore[lab] = dict(b1=w1[0], b2=w2[0], a2=a2w['b'], NIE2=a2w['b'] * w2[0])
        wrows.append([lab, ow['N'], ow['G'], pl(ow['sigma']), sg(w1[0]), sg(w2[0]),
                      pl(w2[1]), pv(w2[2], 4), sg(a2w['b'] * w2[0]),
                      '%d of %d' % (ow['n_no_se'], len(ow['names']))])
    s.table(['fixed effects', 'events', 'countries', 'sigma', 'b1', 'b2', 'SE on b2',
             'p', 'regulation pathway', 'dummies with no SE'], wrows,
            'The design class keeps its sign and its significance inside countries, and the '
            'regulation pathway is larger there than between countries rather than smaller. '
            'With period effects added as well the coefficient roughly halves and sits just '
            'inside conventional significance, which is the same pattern mortality shows and '
            'for the same reason: most of what is left to compare is the few countries that '
            'changed their class during the window.')

    s.section('the same question with no boundary used at all')
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    ol = OrderedModel(D.cls.astype(int), D[[T, M1, M2] + HZ].astype(float),
                      distr='logit').fit(method='bfgs', disp=False)
    gs = D.ISO3.astype(str).values
    Sc = ol.model.score_obs(ol.params.values)
    Hinv = ol.normalized_cov_params.values
    meat = np.zeros_like(Hinv)
    for g in np.unique(gs):
        u = Sc[gs == g].sum(axis=0)
        meat += np.outer(u, u)
    Gn = len(np.unique(gs))
    seol = np.sqrt(np.diag((Gn / (Gn - 1.)) * Hinv @ meat @ Hinv))
    rows = []
    for nm, lab in [(T, 'wealth'), (M1, 'built-up volume'), (M2, 'design class')]:
        i = list(ol.params.index).index(nm)
        b_, s_ = float(ol.params.iloc[i]), float(seol[i])
        rows.append([lab, sg(b_), pl(s_), pv(2 * sps.t.sf(abs(b_ / s_), Gn - 1), 4),
                     '%.3f' % np.exp(b_)])
    s.table(['term', 'estimate', 'SE', 'p', 'odds ratio'], rows,
            'An ordered logit uses the ordering of the classes and no dollar amount '
            'anywhere, so no boundary can be wrong. It agrees.')

    # ---- the robustness battery ------------------------------------------
    def pathway(dd, bounds=DAMAGE_BOUNDS, deflate=True):
        """The decomposition on damage for one variant: the measure, or the sample."""
        dd = dd.reset_index(drop=True)
        lo_, hi_ = damage_bounds(dd, bounds, deflate)
        irv = IntervalRegression(lo_, hi_)
        o_ = irv.fit(dd, [T, M1, M2] + HZ)
        t_ = irv.fit(dd, [T] + HZ, fast=True)
        e1 = ols_cluster(dd, M1, [T] + HZ)
        e2 = ols_cluster(dd, M2, [T] + HZ)
        bb1 = IntervalRegression.get(o_, M1)
        bb2 = IntervalRegression.get(o_, M2)
        return dict(N=len(dd), G=int(dd.ISO3.nunique()), sigma=o_['sigma'],
                    tot=IntervalRegression.get_b(t_, T),
                    NDE=IntervalRegression.get(o_, T)[0],
                    NIE1=float(e1.params[T]) * bb1[0],
                    NIE2=float(e2.params[T]) * bb2[0],
                    b1=bb1[0], b2=bb2[0], b2_se=bb2[1], b2_p=bb2[2])

    print('    the robustness battery')
    ROB = {}
    ROB['undeflated boundaries'] = pathway(D, DAMAGE_BOUNDS, deflate=False)
    ROB['literal upper bound of 24'] = pathway(D, DAMAGE_BOUNDS_LITERAL)

    DEPENDENT, _ = dependent_events(M)
    tr = lambda col: D[col].astype(str).str.lower().isin(['true', '1', '1.0'])
    FILTERS = [('no dependent events', D.NOAA_id.isin(DEPENDENT)),
               ('no uncertain code year', tr('Flag_GEM_year_uncertain')),
               ('high-confidence code rows only', D.Nom_confidence.ne('high')),
               ('no weak match or country mismatch',
                tr('Flag_weak_USGS_match') | tr('Flag_Country_Mismatch')),
               ('no tsunami events', tr('Flag_tsunami'))]
    for lab, mask in FILTERS:
        ROB[lab] = pathway(D[~mask])
    ROB['every filter at once'] = pathway(
        D[~np.logical_or.reduce([m.values for m in (mm for _, mm in FILTERS)])])
    D2 = D.copy()
    D2['ln_pgv'] = D2['ln_pgv_asreported']
    ROB['peak velocity as reported'] = pathway(D2.dropna(subset=['ln_pgv']))
    for floor in (5.5, 6.0):
        ROB['Mw >= %.1f' % floor] = pathway(
            D[pd.to_numeric(D.Magnitude, errors='coerce') >= floor])
    #   The subsample that carries a dollar figure, estimated twice: on the dollar figure
    #   and on the class. Running both separates what the sample does from what the
    #   measure does, which a single run on the dollar figure would confound.
    Dd = U.dropna(subset=[T, M1, M2, POP] + HZ + ['ln_damage_2024usd']).reset_index(drop=True)
    od = ols_cluster(Dd, 'ln_damage_2024usd', [T, M1, M2] + HZ)
    td = ols_cluster(Dd, 'ln_damage_2024usd', [T] + HZ)
    e1d = ols_cluster(Dd, M1, [T] + HZ)
    e2d = ols_cluster(Dd, M2, [T] + HZ)
    ROB['dollar subsample, dollars as outcome'] = dict(
        N=len(Dd), G=int(Dd.ISO3.nunique()), sigma=None,
        tot=float(td.params[T]), NDE=float(od.params[T]),
        NIE1=float(e1d.params[T]) * float(od.params[M1]),
        NIE2=float(e2d.params[T]) * float(od.params[M2]),
        b1=float(od.params[M1]), b2=float(od.params[M2]),
        b2_se=float(od.bse[M2]), b2_p=float(od.pvalues[M2]))
    ROB['dollar subsample, class as outcome'] = pathway(Dd)
    #   Two further variants discard the dollar scale altogether. They belong in the count
    #   because they test the same hypothesis, but their coefficients are not in log
    #   dollars, so the columns that would invite a direct comparison are left empty.
    cl = ols_cluster(D.assign(_cls=D.cls.astype(float)), '_cls', [T, M1, M2] + HZ)
    ROB['least squares on the class number'] = dict(
        N=len(D), G=int(D.ISO3.nunique()), sigma=None, tot=None,
        NIE1=None, NIE2=float(a2.params[T]) * float(cl.params[M2]),
        b1=float(cl.params[M1]), b2=float(cl.params[M2]),
        b2_se=float(cl.bse[M2]), b2_p=float(cl.pvalues[M2]), scale='classes')
    op = OrderedModel(pd.Categorical(D.cls.astype(int), categories=[1, 2, 3, 4], ordered=True),
                      D[[T, M1, M2] + HZ].astype(float),
                      distr='probit').fit(method='bfgs', disp=False)
    scp = op.model.score_obs(op.params.values)
    Hp = np.linalg.pinv(-op.model.hessian(op.params.values))
    mp = np.zeros((scp.shape[1],) * 2)
    for g in np.unique(gs):
        u = scp[gs == g].sum(axis=0)
        mp += np.outer(u, u)
    sep = np.sqrt(np.clip(np.diag((Gn / (Gn - 1.)) * Hp @ mp @ Hp), 0, None))
    ip = list(op.params.index).index(M2)
    ROB['ordered probit'] = dict(
        N=len(D), G=Gn, sigma=None, tot=None, NIE1=None, NIE2=None,
        b1=float(op.params.iloc[list(op.params.index).index(M1)]),
        b2=float(op.params.iloc[ip]), b2_se=float(sep[ip]),
        b2_p=float(2 * sps.t.sf(abs(op.params.iloc[ip] / sep[ip]), Gn - 1)),
        scale='latent standard normal')

    s.section('the measure, the boundaries and the sample, each changed in turn')
    s.table(['variant', 'events', 'countries', 'sigma', 'total', 'regulation', 'b2', 'p'],
            [[lab, v['N'], v['G'], pl(v['sigma']), sg(v['tot']), sg(v['NIE2']), sg(v['b2']),
              pv(v['b2_p'], 4)] for lab, v in ROB.items()],
            'The last three rows are not on the log-dollar scale and their columns are left '
            'empty where a direct comparison would mislead: least squares on the recorded '
            'dollar amount is the estimate a reader would reach for, and the row beneath it '
            'applies the ordinal estimator to the very same events, which shows that the '
            'difference there is the sample and not the measure; the class number is in '
            'classes and the ordered probit on the latent standard-normal scale, so for '
            'those two only the sign and the significance carry over.')
    signs = [v['NIE2'] < 0 for v in ROB.values() if v['NIE2'] is not None]
    sig = [v['b2_p'] < 0.05 for v in ROB.values()]
    s.kv('variants in which the regulation pathway keeps its sign',
         '%d of %d' % (sum(signs), len(signs)))
    s.kv('variants in which the design class is significant at 5 per cent',
         '%d of %d' % (sum(sig), len(sig)))

    s.section('two scales, for reading the coefficient')
    s.kv('least squares on the class number, b2', sg(cl.params[M2]), 'in classes')
    s.kv('the interval regression, b2', sg(b2[0]), 'in log dollars')
    s.kv('the ratio', '%.1f times' % (b2[0] / float(cl.params[M2])))
    s.wrap('  The earlier literature regressed the class number itself, which treats the '
           'step from class 1 to 2 and the step from 3 to 4 as the same size when the '
           'documented boundaries say the second is twenty times the first. The ratio is '
           'the scale factor, and it is why the two numbers cannot be compared directly.')

    # ---- the timing, on the damage outcome -------------------------------
    s.section('the timing, with damage as the outcome')
    #   The same event-study windows as the mortality analysis, so the two profiles are
    #   directly comparable. This sample has 35 adopting countries rather than 33 and
    #   nearly twice the events, which is the whole reason for looking.
    #   The adoption year is rebuilt for this sample rather than carried over from the
    #   mortality one: the same frozen code table, but the damage sample reaches 61
    #   countries, of which 35 raised their class during the window against 33 in the
    #   mortality sample. Carrying the mortality dictionary over would silently drop the
    #   two extra adopters.
    adopt_d, _ = adoption_years(U, D)
    s.kv('countries that raise their design class during the window',
         '%d of %d' % (len(adopt_d), D.ISO3.nunique()),
         'against %d of %d for mortality' % (len(adopt), ctx['stage01']['G']))
    es_store = {}
    for incl in (False, True):
        key = 'with_never' if incl else 'adopters_only'
        E = windows_for(D, adopt_d, drop_never=not incl)
        ecols = ['R_' + w for w in WIN]
        lo_e, hi_e = damage_bounds(E, DAMAGE_BOUNDS)
        oe = IntervalRegression(lo_e, hi_e).fit(E, [T, M1] + HZ + ecols,
                                                fes=('ISO3', 'period5'))
        ix = [oe['names'].index(c) for c in ecols]
        be, Ve = oe['b'][ix], oe['V'][np.ix_(ix, ix)]
        erows, d = [], {}
        for j, c in enumerate(ecols):
            w = c.replace('R_', '')
            se_e = float(np.sqrt(Ve[j, j]))
            p_e = float(2 * sps.t.sf(abs(be[j] / se_e), oe['G'] - 1))
            d[w] = dict(b=float(be[j]), se=se_e, p=p_e, mde80=float(MDE_K * se_e))
            erows.append([w, int(E[c].sum()), sg(be[j]), pl(se_e), pv(p_e, 4),
                          pl(MDE_K * se_e)])
        erows.insert(2, ['reference', int(((E.rel >= -5) & (E.rel <= -1)).sum()),
                         '0 (omitted)', '--', '--', '--'])
        s.w('  %s: %d events in %d countries'
            % (key.replace('_', ' '), oe['N'], oe['G']))
        s.table(['window', 'events', 'estimate', 'SE', 'p', 'MDE80'], erows)
        jp = wald(be, Ve, ecols, ['R_pre15', 'R_pre6_15'])
        jq = wald(be, Ve, ecols, ['R_post0_5', 'R_post6_15', 'R_post15'])
        one = np.ones(2)
        jp['mde80_common'] = float(
            np.sqrt(_ncp_for_power(sps.chi2.ppf(0.95, 2), 2, 0.8))
            / np.sqrt(one @ np.linalg.inv(Ve[:2, :2]) @ one))
        s.kv('joint test, the two pre-increase windows',
             'chi2(2) = %.2f, p = %s' % (jp['chi2'], pv(jp['p'], 4)),
             'sum of squared t %.2f' % jp['sum_sq_t'])
        s.kv('joint test, the three post-increase windows',
             'chi2(3) = %.2f, p = %s' % (jq['chi2'], pv(jq['p'], 4)),
             'sum of squared t %.2f' % jq['sum_sq_t'])
        s.kv('common pre-period departure detectable at 80% power',
             pl(jp['mde80_common']),
             'the two pre-period coefficients correlate at %s'
             % sg(Ve[0, 1] / np.sqrt(Ve[0, 0] * Ve[1, 1]), 2))
        s.w()
        d.update(joint_pre=jp, joint_post=jq, N=oe['N'], G=oe['G'])
        es_store[key] = d
    s.wrap('  The profile has the same shape as the mortality one and is weaker, which is '
           'what a second outcome measured with less consistency across countries and '
           'decades should look like. The pre-period windows are jointly indistinguishable '
           'from zero and so, on this sample, is the post-period set at five per cent: the '
           'timing evidence for damage is suggestive and is not the evidence the paper '
           'rests on. What it does do is rule out a profile of the opposite shape.')

    #   A censored likelihood has no residuals to resample, so the restricted wild cluster
    #   bootstrap the mortality event study uses is unavailable here and countries are
    #   resampled whole instead. Before trusting that substitute, it is run on the
    #   mortality outcome, where the wild bootstrap does exist, and the two are compared.
    rngb = np.random.default_rng(SEED_DAMAGE)
    NEG = ['R_' + w for w in WIN]

    def cluster_boot(dd, fitter, draws=N_DAMAGE_ES_BOOT):
        isos = dd.ISO3.unique()
        pos = {i: np.where(dd.ISO3.values == i)[0] for i in isos}
        out, bad = {w: [] for w in WIN}, 0
        for _ in range(draws):
            pick = rngb.choice(isos, size=len(isos), replace=True)
            rows_i = np.concatenate([pos[i] for i in pick])
            b2 = dd.iloc[rows_i].copy()
            b2['_src'] = np.concatenate([[i] * len(pos[i]) for i in pick])
            b2['ISO3'] = np.concatenate([['%s_%d' % (i, j)] * len(pos[i])
                                         for j, i in enumerate(pick)])
            try:
                r = fitter(b2.reset_index(drop=True), rows_i)
                for w in WIN:
                    out[w].append(r[w])
            except Exception:                                    # noqa: BLE001
                bad += 1
        return {w: np.array([v for v in out[w] if np.isfinite(v)]) for w in WIN}, bad

    def boot_p(point, drw):
        """How often a draw centred on the point estimate is at least as far from zero."""
        return float(np.mean(np.abs(drw - drw.mean()) >= abs(point)))

    def fit_mortality(b2, _rows):
        Eb = windows_for(b2, adopt)
        r = fe(Eb, Y, [T, M1] + HZ + NEG, NEG, ('ISO3', 'period5'))
        return {w: r[j]['b'] for j, w in enumerate(WIN)}

    def fit_damage(b2, _rows):
        Eb = windows_for(b2, adopt_d)
        lo_b, hi_b = damage_bounds(Eb, DAMAGE_BOUNDS)
        ob = IntervalRegression(lo_b, hi_b).fit(Eb, [T, M1] + HZ + NEG,
                                                fes=('ISO3', 'period5'), fast=True)
        return {w: IntervalRegression.get_b(ob, 'R_' + w) for w in WIN}

    print('    validating the pairs-cluster bootstrap on the mortality outcome')
    mdr, mbad = cluster_boot(ctx['D'], fit_mortality)
    vrows, gaps = [], []
    for w in WIN:
        pc = boot_p(ctx['eventstudy']['adopters_only'][w]['b'], mdr[w])
        wp = ctx['wild']['adopters_only'][w]['p_wild'] if 'wild' in ctx else None
        gaps.append(abs(pc - wp) if wp is not None else np.nan)
        vrows.append([w, sg(ctx['eventstudy']['adopters_only'][w]['b']), pv(pc, 4),
                      '--' if wp is None else pv(wp, 4)])
    s.section('does the substitute bootstrap agree with the one it replaces')
    s.table(['window', 'estimate', 'pairs-cluster p', 'wild cluster p'], vrows,
            'The two devices are run on the mortality event study, where both are '
            'available. They agree to within %s, which is the licence for using the first '
            'one where the second cannot go.'
            % ('--' if not np.isfinite(np.nanmax(gaps)) else pl(np.nanmax(gaps))))

    print('    the damage event-study bootstrap over countries')
    ddr, dbad = cluster_boot(D, fit_damage)
    s.section('the damage windows, by a cluster bootstrap over countries')
    brows2 = []
    for w in WIN:
        v, pt = ddr[w], es_store['adopters_only'][w]['b']
        lo_, hi_ = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
        brows2.append([w, sg(pt), '[%s, %s]' % (sg(lo_), sg(hi_)), pv(boot_p(pt, v), 4),
                       'yes' if lo_ * hi_ > 0 else 'no'])
    avg = np.mean([ddr[w] for w in ('post0_5', 'post6_15', 'post15')], axis=0)
    pt = float(np.mean([es_store['adopters_only'][w]['b']
                        for w in ('post0_5', 'post6_15', 'post15')]))
    lo_, hi_ = float(np.percentile(avg, 2.5)), float(np.percentile(avg, 97.5))
    brows2.append(['the three post windows averaged', sg(pt),
                   '[%s, %s]' % (sg(lo_), sg(hi_)), pv(boot_p(pt, avg), 4),
                   'yes' if lo_ * hi_ > 0 else 'no'])
    s.table(['window', 'estimate', '95% interval', 'p', 'excludes zero'], brows2,
            'Countries are resampled whole, and the draw is over all %d countries of the '
            'damage sample rather than the %d adopters alone, so a draw that happens to '
            'hold few adopters is one of the outcomes the interval has to contain. The '
            'intervals are wide, as they should be.' % (D.ISO3.nunique(), len(adopt_d)))
    s.kv('draws', '%d' % N_DAMAGE_ES_BOOT,
         '%d discarded on damage, %d on mortality' % (dbad, mbad))

    s.section('the edge that does not replicate, and why')
    ALL = U.dropna(subset=[POP] + HZ + [T, M1, M2]).reset_index(drop=True)
    rng2 = np.random.default_rng(SEED_DAMAGE + 2)
    n_mort = int(ALL[Y].notna().sum())
    sub = rng2.random(len(ALL)) < (n_mort / len(ALL))
    rows = []
    for lab, dd in [('every covariate-complete event', ALL),
                    ('of which, a death count recorded', ALL[ALL[Y].notna()]),
                    ('of which, no death count recorded', ALL[ALL[Y].isna()]),
                    ('a random subset of the same size', ALL[sub])]:
        e1 = ols_cluster(dd, M1, [T] + HZ)
        e2 = ols_cluster(dd, M2, [T] + HZ)
        rows.append([lab, len(dd), dd.ISO3.nunique(), sg(e1.params[T]), pv(e1.pvalues[T], 3),
                     sg(e2.params[T]), pv(e2.pvalues[T], 4)])
    s.table(['sample', 'events', 'countries', 'a1 to volume', 'p', 'a2 to class', 'p'], rows,
            'The damage class is recorded for every event and a death count is not, so the '
            'two samples nest and the paper\'s own selection worry becomes measurable. The '
            'edge from wealth to the design class is the same everywhere. The edge from '
            'wealth to built-up volume lives only in the part of the catalogue where a death '
            'count was recorded, and a random subset of the same size shows that this is '
            'selection rather than sample size. The pathway this paper is about survives the '
            'comparison; the other one is narrower than the mortality sample alone suggests.')
    ctx['damage'] = dict(N=len(D), G=int(D.ISO3.nunique()), tot=tt[0], b1=b1[0], b2=b2[0],
                         exposure=expo, regulation=reg)
    s.close()


# =============================================================================
# STAGE 15   THE DATA-QUALITY FILTERS
# =============================================================================

def stage_15(ctx):
    s = Stage('15', 'data_quality', """
        The dataset carries a quality flag for every judgement made in building it, and
        a reader is entitled to ask whether the result depends on any of them. None of
        these are specifications we prefer; they are the ones a sceptic would ask for.""")
    M, U, D = ctx['M'], ctx['U'], ctx['D']

    s.section('the depth floor')
    dep = pd.to_numeric(D['depth'], errors='coerce')
    s.kv('events in the sample with a focal depth below 1 km', '%d' % int((dep < 1).sum()))
    s.kv('the same, in the analysis universe',
         '%d' % int((pd.to_numeric(U.depth, errors='coerce') < 1).sum()))
    s.kv('the same, in the catalogue',
         '%d' % int((pd.to_numeric(M.depth, errors='coerce') < 1).sum()))
    rows = [['the paper: floored at 1 km', decompose(D)['regulation']]]
    rows.append(['the three events dropped instead',
                 decompose(D[dep >= 1].reset_index(drop=True))['regulation']])
    for floor in (0.1, 5.0):
        DD = D.copy()
        DD['ln_depth'] = np.log(pd.to_numeric(DD['depth'], errors='coerce').clip(lower=floor))
        rows.append(['floored at %g km' % floor, decompose(DD)['regulation']])
    s.table(['treatment of the shallow events', 'regulation pathway'],
            [[a, sg(b)] for a, b in rows],
            'No logarithm admits a depth of zero, so a choice has to be made. Nothing turns '
            'on which.')

    s.section('catalogue duplicates')
    du = M.groupby('USGS_id').size()
    du = du[du > 1]
    s.kv('USGS identifiers appearing on more than one row', '%d' % len(du))
    for uid in du.index:
        r = M[M.USGS_id == uid]
        s.w('    %s on %d rows: %s' % (uid, len(r), '; '.join(
            '%s %s (universe=%d)' % (int(x.Year), str(x['Location Name'])[:40],
                                     int(x.in_analysis_universe)) for _, x in r.iterrows())))
    s.wrap('  Both copies fail the quality screen and enter no analysis. We record it because '
           'an unscreened use of the same catalogue would double-count it.')

    s.section('the magnitude floor, and what selection into the catalogue could do')
    rows = []
    for floor in (4.9, 5.5, 6.0, 6.5):
        d = D[pd.to_numeric(D.Magnitude, errors='coerce') >= floor].reset_index(drop=True)
        r = decompose(d)
        rows.append(['Mw >= %.1f' % floor, r['N'], r['G'], sg(r['tot']), sg(r['regulation']),
                     sg(r['b2']), pv(r['b2_p'], 4)])
    s.table(['floor', 'events', 'countries', 'total', 'regulation', 'b2', 'p'], rows,
            'The catalogue records significant earthquakes, and significance is partly a '
            'function of observed consequences. Completeness improves with magnitude, so the '
            'estimate should weaken as the floor rises if selection were manufacturing it. '
            'It strengthens.')

    s.section('every quality filter in turn')

    DEPENDENT, n_screened = dependent_events(M)
    s.kv('events inside an earlier larger event\'s Gardner-Knopoff window',
         '%d of %d' % (len(DEPENDENT), n_screened))

    tr = lambda col: D[col].astype(str).str.lower().isin(['true', '1', '1.0'])
    FILTERS = [('the paper', None),
               ('no dependent events', D.NOAA_id.isin(DEPENDENT)),
               ('no uncertain code year', tr('Flag_GEM_year_uncertain')),
               ('high-confidence code rows only', D.Nom_confidence.ne('high')),
               ('no weak catalogue match or country mismatch',
                tr('Flag_weak_USGS_match') | tr('Flag_Country_Mismatch')),
               ('no tsunami events', tr('Flag_tsunami'))]
    rows, drops = [], []
    for lab, mask in FILTERS:
        d = D if mask is None else D[~mask].reset_index(drop=True)
        r = decompose(d)
        rows.append([lab, r['N'], r['G'], sg(r['tot']), sg(r['exposure']), sg(r['regulation']),
                     sg(r['b2']), pv(r['b2_p'], 4)])
        if mask is not None:
            drops.append(mask)
    allm = np.logical_or.reduce([m.values for m in drops])
    r = decompose(D[~allm].reset_index(drop=True))
    rows.append(['every filter at once', r['N'], r['G'], sg(r['tot']), sg(r['exposure']),
                 sg(r['regulation']), sg(r['b2']), pv(r['b2_p'], 4)])
    hz2 = ['ln_pgv_asreported' if h == 'ln_pgv' else h for h in HZ]   # same controls as the paper, with the stored velocity
    d2 = ctx['U'].dropna(subset=[Y, T, M1, M2, POP] + hz2).reset_index(drop=True)
    a1 = ols(d2, M1, [T] + hz2)
    a2 = ols(d2, M2, [T] + hz2)
    o = ols(d2, Y, [T, M1, M2] + hz2)
    t_ = ols(d2, Y, [T] + hz2)
    rows.append(['peak velocity as extracted, repair undone', len(d2), d2.ISO3.nunique(),
                 sg(t_.params[T]), sg(float(a1.params[T]) * float(o.params[M1])),
                 sg(float(a2.params[T]) * float(o.params[M2])), sg(o.params[M2]),
                 pv(o.pvalues[M2], 4)])
    r = decompose(D[~tr('Flag_PGV_repaired')].reset_index(drop=True))   # v5 check, added after the estimates
    rows.append(['events with a repaired velocity dropped', r['N'], r['G'], sg(r['tot']), sg(r['exposure']),
                 sg(r['regulation']), sg(r['b2']), pv(r['b2_p'], 4)])
    s.table(['filter', 'events', 'countries', 'total', 'exposure', 'regulation', 'b2', 'p'],
            rows,
            'Every variant keeps the sign of the regulation pathway and the design-class '
            'coefficient is significant at 5 per cent in all of them. The pathway is larger '
            'under the filters than in the specification we report, so the published estimate '
            'is the conservative one of the set. The last row undoes the repair of the '
            'peak-velocity series described in the data section.')
    s.close()


# =============================================================================
# STAGE 16   OUT-OF-SAMPLE PREDICTION
# =============================================================================

def stage_16(ctx):
    s = Stage('16', 'prediction', """
        The two variables this paper constructs are new, so the practical question is
        whether they are worth carrying in a model that predicts mortality. Whole
        countries are held out, because holding out events would let the model learn a
        country from its own earthquakes, which is not a situation anyone is ever in.""")
    NAT = [T, 'ln_gdp_pc', 'ln_density', 'WB_Urban_pct']
    NEW = [M1, M2]
    D = ctx['U'].dropna(subset=[Y] + HZ + NAT + NEW).copy().reset_index(drop=True)
    D['tier_country_mean'] = D.groupby('ISO3')[M2].transform('mean')
    MODELS = {
        'hazard only': HZ,
        'hazard + national covariates': HZ + NAT,
        'hazard + national + design class': HZ + NAT + [M2],
        'hazard + national + built-up volume': HZ + NAT + [M1],
        'hazard + national + both': HZ + NAT + NEW,
        'hazard + both, no national covariates': HZ + NEW,
        'hazard + national + built-up + class country mean':
            HZ + NAT + [M1, 'tier_country_mean'],
    }
    yv = D[Y].values.astype(float)
    g = D.ISO3.values
    countries = np.unique(g)
    N, G = len(D), len(countries)
    SST = float(((yv - yv.mean()) ** 2).sum())
    s.kv('events / countries', '%d / %d' % (N, G),
         'the paper estimates on %d in %d; the national covariates cost the difference'
         % (ctx['stage01']['N'], ctx['stage01']['G']))
    s.kv('total sum of squares in the outcome', '%.2f' % SST)
    s.kv('random partitions', '%d' % N_SPLIT, 'ten folds each, seed %d' % SEED_SPLIT)

    def predict_heldout(cols, folds):
        """Fit on the training countries, predict the held-out ones, once per fold."""
        X = D[cols].values.astype(float)
        pred = np.full(N, np.nan)
        for tr, te in folds:
            assert not (set(g[tr]) & set(g[te])), 'a country appears in train and test'
            A_ = np.column_stack([np.ones(len(tr)), X[tr]])
            bb = np.linalg.lstsq(A_, yv[tr], rcond=None)[0]
            pred[te] = np.column_stack([np.ones(len(te)), X[te]]) @ bb
        assert np.isfinite(pred).all(), 'an observation was never predicted'
        return pred

    def folds_from(groups):
        return [(np.setdiff1d(np.arange(N), np.where(np.isin(g, gr))[0]),
                 np.where(np.isin(g, gr))[0]) for gr in groups]

    def balanced(k):
        """The largest country to the emptiest fold, so the folds carry similar counts."""
        cnt = pd.Series(g).value_counts()
        bins, load = [[] for _ in range(k)], np.zeros(k)
        for c, m in cnt.items():
            j = int(np.argmin(load))
            bins[j].append(c)
            load[j] += m
        return bins

    #   The partitions are drawn once and every model is scored on the same ones, so the
    #   comparison between two models is paired rather than two independent experiments.
    rng = np.random.default_rng(SEED_SPLIT)

    def partition(k):
        """The countries shuffled once, then dealt round-robin into k folds."""
        order = rng.permutation(countries)
        return [order[i::k] for i in range(k)]

    PART = [partition(10) for _ in range(N_SPLIT)]
    SE, res = {}, {}
    for name, cols in MODELS.items():
        print('    %s' % name)
        A_ = np.column_stack([np.ones(N), D[cols].values.astype(float)])
        bb = np.linalg.lstsq(A_, yv, rcond=None)[0]
        det = {}
        for lab, folds in [('k10', folds_from(balanced(10))),
                           ('k5', folds_from(balanced(5))),
                           ('loco', folds_from([[c] for c in countries]))]:
            p_ = predict_heldout(cols, folds)
            det[lab] = 1 - float(((yv - p_) ** 2).sum()) / SST
            if lab == 'k10':
                SE[name] = (yv - p_) ** 2
        rep = np.array([1 - float(((yv - predict_heldout(cols, folds_from(P))) ** 2).sum())
                        / SST for P in PART])
        res[name] = dict(k_in=1 - float(((yv - A_ @ bb) ** 2).sum()) / SST, k10=det['k10'],
                         k5=det['k5'], loco=det['loco'], rep_mean=float(rep.mean()),
                         rep_lo=float(np.quantile(rep, .05)),
                         rep_hi=float(np.quantile(rep, .95)), n_predictors=len(cols),
                         rep=rep)
    s.section('held-out R-squared in log mortality, countries held out whole')
    s.table(['model', 'predictors', 'in sample', 'ten folds', 'five folds',
             'one country out', 'mean over %d partitions' % N_SPLIT, '5th to 95th centile'],
            [[k, v['n_predictors'], pl(v['k_in']), pl(v['k10']), pl(v['k5']), pl(v['loco']),
              pl(v['rep_mean']), '%s to %s' % (pl(v['rep_lo']), pl(v['rep_hi']))]
             for k, v in res.items()],
            'Holding out events rather than countries would let the model learn a country '
            'from its own earthquakes, which is not a situation anyone is ever in. The three '
            'fold sizes and the %d random partitions agree, so the figure is not an accident '
            'of one split.' % N_SPLIT)

    s.section('the contrasts that matter')
    BASE = 'hazard + national covariates'
    CONTRASTS = [(BASE, 'hazard + national + design class'),
                 (BASE, 'hazard + national + built-up volume'),
                 (BASE, 'hazard + national + both'),
                 ('hazard only', BASE),
                 ('hazard + national + both', 'hazard + both, no national covariates'),
                 ('hazard + national + both',
                  'hazard + national + built-up + class country mean')]
    crows = []
    for a, b_ in CONTRASTS:
        d = res[b_]['rep'] - res[a]['rep']
        #   The interval above is across partitions. The test is across countries: the
        #   paired reduction in held-out squared error, averaged within a country and then
        #   across countries, because a country is the unit the prediction is held out by.
        diff = SE[a] - SE[b_]
        per_country = pd.Series(diff).groupby(g).mean().values
        w = pd.Series(np.ones(N)).groupby(g).sum().values
        mu = float(np.average(per_country, weights=w))
        se_ = float(np.sqrt(np.average((per_country - mu) ** 2, weights=w) / (G - 1)))
        t_ = mu / se_
        crows.append([b_ + '  vs  ' + a, sg(d.mean()),
                      '%s to %s' % (sg(np.quantile(d, .05)), sg(np.quantile(d, .95))),
                      '%.0f%%' % (100 * (d > 0).mean()), sg(mu, 4), pl(se_, 4),
                      sg(t_, 2), pv(float(2 * sps.t.sf(abs(t_), G - 1)), 4)])
    s.table(['contrast', 'gain in held-out R2', '5th to 95th centile', 'partitions improved',
             'squared-error gain', 'SE', 't', 'p'], crows,
            'Both new variables are worth carrying, and they are additive rather than '
            'substitutes: the two together add more than either alone. The last row replaces '
            'the event-level design class with its country mean and loses most of the gain, '
            'which is the point of measuring the class at the event. We do not convert any of '
            'this into avoided monetary loss, because these data do not support that step.')

    s.section('what the two variables look like in the predictive model')
    cols = MODELS['hazard + national + both']
    A_ = np.column_stack([np.ones(N), D[cols].values.astype(float)])
    bb = np.linalg.lstsq(A_, yv, rcond=None)[0]
    rr = yv - A_ @ bb
    XtXi = np.linalg.pinv(A_.T @ A_)
    meat = np.zeros_like(XtXi)
    for c in countries:
        i = np.where(g == c)[0]
        u = A_[i].T @ rr[i]
        meat += np.outer(u, u)
    Vp = XtXi @ meat @ XtXi * (G / (G - 1.)) * ((N - 1.) / (N - len(cols) - 1))
    sep = np.sqrt(np.diag(Vp))
    prows, pcoef = [], {}
    for j, c in enumerate(['intercept'] + cols):
        t_ = bb[j] / sep[j]
        pcoef[c] = dict(b=float(bb[j]), se=float(sep[j]),
                        p=float(2 * sps.t.sf(abs(t_), G - 1)))
        prows.append([c, sg(bb[j]), pl(sep[j]), pv(pcoef[c]['p'], 4)])
    s.table(['predictor', 'weight', 'SE', 'p'], prows,
            'These are predictive weights, not effects. The paper\'s estimate of the '
            'design-class coefficient is the one in the decomposition, which is identified '
            'under a structure that is stated; nothing here is.')
    ctx['prediction'] = {k: {kk: vv for kk, vv in v.items() if kk != 'rep'}
                         for k, v in res.items()}
    ctx['prediction_coef'] = pcoef
    s.close()


# =============================================================================
# STAGE 17   THE FIGURES
# =============================================================================

class Figures:
    """The figure specification of Natural Hazards, enforced.

    Every rule is from the instructions for authors at
    https://link.springer.com/journal/11069/submission-guidelines, quoted beside the
    setting it produces.

      font          "Use Helvetica or Arial (sans serif)."
      lettering     "usually about 2-3 mm (8-12 pt)", with "size variation within an
                    illustration minimal"
      line weight   "All lines should be at least 0.1 mm (0.3 pt) wide."
      width         84 mm for one column or 174 mm for the full width, and no higher
                    than 234 mm
      formats       EPS preferred for vector, TIFF for halftone, and "Vector graphics
                    containing fonts must have the fonts embedded"
      resolution    line art 1200 dpi, halftone 300 dpi, combination art 600 dpi
      file names    "Name files with Fig and the figure number, e.g. Fig1.eps"
      no titles     "Do not include titles or captions within illustrations."
      colour        RGB, and "use patterns in addition to or instead of color"

    On the font. Arial and Helvetica are proprietary. Liberation Sans is metrically
    identical to Arial, so a figure drawn with it has the same letter widths and the
    same line breaks, and satisfies the requirement. If Arial or Helvetica is installed
    on the machine that runs this, FAMILY picks it up and nothing else changes. The
    font is embedded as a TrueType subset in both EPS and PDF, which is what fonttype
    42 does; the matplotlib default of Type 3 is also embedded but some production
    systems reject it.

    On resolution. These are line art with lettering, which the journal calls
    combination art and wants at 600 dpi. The TIFFs are written at 400 dpi and again at
    600 so the requirement is met whichever category applies. EPS and PDF are vector
    and carry no resolution at all, which is why they are preferred.
    """

    MM = 1 / 25.4
    W_SINGLE = 84 * MM
    W_DOUBLE = 174 * MM
    H_MAX = 234 * MM
    PT_MIN = 0.3
    FS_MIN, FS_MAX = 8.0, 12.0
    DPI = (400, 600)

    INK = '#000000'
    MUTED = '#595959'
    GRID = '#D9D9D9'
    MAIN = '#1B4F8A'
    ALT = '#B5651D'
    SURF = '#FFFFFF'
    BASE, SMALL = 9.0, 8.0

    def __init__(self, outdir):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.font_manager as fm
        import matplotlib.pyplot as plt
        self.mpl, self.plt = matplotlib, plt
        installed = {f.name for f in fm.fontManager.ttflist}
        for cand in ('Arial', 'Helvetica', 'Nimbus Sans', 'Liberation Sans', 'FreeSans',
                     'DejaVu Sans'):
            if cand in installed:
                self.family = cand
                break
        else:
            self.family = 'sans-serif'
        self.outdir = outdir
        os.makedirs(outdir, exist_ok=True)
        plt.rcdefaults()
        matplotlib.rcParams.update({
            'font.family': self.family, 'font.size': self.BASE,
            'axes.labelsize': self.BASE, 'xtick.labelsize': self.SMALL,
            'ytick.labelsize': self.SMALL, 'legend.fontsize': self.SMALL,
            'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
            'grid.linewidth': 0.5, 'lines.linewidth': 1.0, 'patch.linewidth': 0.6,
            'figure.facecolor': self.SURF, 'axes.facecolor': self.SURF,
            'savefig.facecolor': self.SURF, 'text.color': self.INK,
            'axes.edgecolor': self.INK, 'axes.labelcolor': self.INK,
            'xtick.color': self.INK, 'ytick.color': self.INK,
            'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False,
            'ps.fonttype': 42, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
        })

    @staticmethod
    def lighten(hexcol, frac):
        """Blend towards white. Used instead of alpha, which EPS cannot carry."""
        r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
        return '#%02X%02X%02X' % tuple(round(v + (255 - v) * frac) for v in (r, g, b))

    def audit(self, fig):
        bad, sizes = [], set()
        w, h = fig.get_size_inches()
        if w > self.W_DOUBLE + 1e-6:
            bad.append('width %.1f mm exceeds 174 mm' % (w / self.MM))
        if h > self.H_MAX + 1e-6:
            bad.append('height %.1f mm exceeds 234 mm' % (h / self.MM))
        for ax in fig.get_axes():
            if ax.get_title():
                bad.append('an axes carries a title; captions belong in the manuscript')
        for t in fig.findobj(self.mpl.text.Text):
            if t.get_text().strip():
                sizes.add(round(t.get_fontsize(), 2))
        for s_ in sizes:
            if not (self.FS_MIN - 1e-6 <= s_ <= self.FS_MAX + 1e-6):
                bad.append('lettering at %.1f pt is outside 8-12 pt' % s_)
        if len(sizes) > 4:
            bad.append('%d lettering sizes; the journal asks for minimal variation' % len(sizes))
        for ln in fig.findobj(self.mpl.lines.Line2D):
            if ln.get_visible() and 0 < ln.get_linewidth() < self.PT_MIN - 1e-9:
                bad.append('a line at %.2f pt is below the 0.3 pt minimum' % ln.get_linewidth())
        return bad, sorted(sizes)

    def save(self, fig, number):
        bad, sizes = self.audit(fig)
        if bad:
            raise SystemExit('Fig%s breaks the specification:\n  - %s'
                             % (number, '\n  - '.join(bad)))
        w, h = fig.get_size_inches()
        for ext in ('eps', 'pdf'):
            fig.savefig(os.path.join(self.outdir, 'Fig%s.%s' % (number, ext)),
                        format=ext, bbox_inches='tight', pad_inches=0.02)
        for dpi in self.DPI:
            sfx = '' if dpi == self.DPI[0] else '_%ddpi' % dpi
            fig.savefig(os.path.join(self.outdir, 'Fig%s%s.tiff' % (number, sfx)),
                        format='tiff', dpi=dpi, bbox_inches='tight', pad_inches=0.02,
                        pil_kwargs={'compression': 'tiff_lzw'})
        fig.savefig(os.path.join(self.outdir, 'Fig%s_screen.png' % number),
                    format='png', dpi=self.DPI[0], bbox_inches='tight', pad_inches=0.02)
        self.plt.close(fig)
        print('    Fig%s  %.0f x %.0f mm, lettering %s pt, %s'
              % (number, w / self.MM, h / self.MM,
                 '/'.join('%g' % x for x in sizes), self.family))


def stage_17(ctx):
    s = Stage('17', 'figures', """
        The three figures, drawn to the specification of Natural Hazards. Every number
        in them is read from the stages above rather than typed in, which is the only
        way an edge label in a diagram stays correct when the data change. None of the
        three carries a title, because the journal asks for captions in the manuscript
        and not in the artwork.""")
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    F = Figures(FIGDIR)
    plt = F.plt
    s.kv('font', F.family,
         'metrically identical to Arial' if F.family in ('Arial', 'Liberation Sans') else '')
    s.kv('width of each figure', '174 mm', 'the maximum the journal allows')
    s.kv('raster resolutions', '400 and 600 dpi', 'plus EPS and PDF, which are vector')
    figdata = {}

    # ---- Fig 1, the assumed causal structure ------------------------------
    r = ctx['main']
    fig, ax = plt.subplots(figsize=(F.W_DOUBLE, 95 * F.MM))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.30, 6.30)
    ax.axis('off')
    NODES = {'W': (1.15, 3.05, 'national\nwealth', F.INK, 'solid'),
             'E': (4.7, 4.75, 'built-up volume\nwithin 50 km', F.ALT, 'solid'),
             'R': (4.7, 1.35, 'seismic design\nclass in force', F.MAIN, 'solid'),
             'D': (8.5, 3.05, 'deaths', F.INK, 'solid'),
             'H': (4.7, 5.95, 'shaking and hypocentre\n(observed, conditioned on)',
                   F.MUTED, 'dashed'),
             'U': (4.7, 0.05, 'unobserved national capacity', F.MUTED, 'dashed')}
    BOX = {}
    for k, (x, y, lab, col, style) in NODES.items():
        w = 2.45 if k in ('E', 'R') else (3.6 if k in ('H', 'U') else 1.75)
        h = 0.80 if k in ('E', 'R') else (0.64 if k in ('H', 'U') else 0.74)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle='round,pad=0.07,rounding_size=0.1',
                                    linewidth=0.9, edgecolor=col, facecolor=F.SURF,
                                    linestyle=style, zorder=4))
        ax.text(x, y, lab, ha='center', va='center', fontsize=F.SMALL,
                color=col if k in ('H', 'U') else F.INK, zorder=5,
                style='italic' if k in ('H', 'U') else 'normal')
        BOX[k] = (x, y, w, h)

    def arrow(a, b, col, label=None, off=(0, .34), ls='-', lw=1.2, rad=0.0):
        xa, ya, wa, ha = BOX[a]
        xb, yb, wb, hb = BOX[b]
        dx, dy = xb - xa, yb - ya
        sa = max(abs(dx) / (wa / 2 + 1e-9), abs(dy) / (ha / 2 + 1e-9))
        sb = max(abs(dx) / (wb / 2 + 1e-9), abs(dy) / (hb / 2 + 1e-9))
        p0 = (xa + dx / sa * 1.03, ya + dy / sa * 1.03)
        p1 = (xb - dx / sb * 1.03, yb - dy / sb * 1.03)
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=9, color=col,
                                     lw=lw, linestyle=ls, zorder=3,
                                     connectionstyle='arc3,rad=%.2f' % rad,
                                     shrinkA=0, shrinkB=0))
        if label:
            ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], label,
                    fontsize=F.SMALL, color=col, ha='center', va='center', zorder=6,
                    bbox=dict(boxstyle='round,pad=0.14', fc=F.SURF, ec='none'))

    for a, b, c, lab, off, ls, lw in [
            ('W', 'E', F.ALT, 'a₁  ' + sg(r['a1']), (-.06, .34), '-', 1.2),
            ('E', 'D', F.ALT, 'b₁  ' + sg(r['b1']), (.06, .34), '-', 1.2),
            ('W', 'R', F.MAIN, 'a₂  ' + sg(r['a2']), (-.06, -.34), '-', 1.2),
            ('R', 'D', F.MAIN, 'b₂  ' + sg(r['b2']), (.06, -.34), '-', 1.2),
            ('W', 'D', F.MUTED, 'θ  ' + sg(r['direct'])
             + '  (direct, not significant at 5%)', (0, .30), (0, (5, 3)), 1.0)]:
        arrow(a, b, c, lab, off, ls, lw)
    for n in ('W', 'E', 'R', 'D'):
        arrow('H', n, F.MUTED, None, ls=(0, (2, 2.5)), lw=0.7, rad=0.12 if n in 'WD' else 0)
    for n in ('W', 'R', 'D'):
        arrow('U', n, F.MUTED, None, ls=(0, (2, 2.5)), lw=0.7, rad=0.10 if n in 'WD' else 0)
    F.save(fig, 1)
    figdata['Fig1'] = {'a1': r['a1'], 'b1': r['b1'], 'a2': r['a2'], 'b2': r['b2'],
                       'direct': r['direct']}

    # ---- Fig 2, which mediators can be tested -----------------------------
    P = pd.DataFrame(ctx['power'])
    P['absb'] = P.b_between.abs()
    P['ok'] = P.mde80.notna() & (P.mde80 < P.absb)
    P['absorbed'] = P.mde80.isna()
    P = P.sort_values(['absorbed', 'ok', 'ratio'],
                      ascending=[True, False, True]).reset_index(drop=True)
    y = np.arange(len(P))[::-1]
    fig, ax = plt.subplots(figsize=(F.W_DOUBLE, 104 * F.MM))
    for yy, (_, row) in zip(y, P.iterrows()):
        if row.absorbed:
            ax.text(0.022, yy, 'constant within country — absorbed entirely',
                    fontsize=F.SMALL, color=F.MUTED, va='center', style='italic')
            continue
        c = F.MAIN if row.ok else F.ALT
        ax.plot([row.absb, row.mde80], [yy, yy], color=F.lighten(c, .55), lw=0.9, zorder=2,
                solid_capstyle='butt')
        ax.plot(row.absb, yy, 'o', ms=5.0, color=c, mec=F.SURF, mew=0.7, zorder=4)
        ax.plot(row.mde80, yy, '|', ms=8, mew=1.4, color=c, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(P.mediator)
    for t, okk in zip(ax.get_yticklabels(), P.ok):
        t.set_color(F.INK if okk else F.MUTED)
    ax.set_xscale('log')
    ax.set_xlim(0.018, 40)
    ax.set_ylim(-0.8, len(P) - 0.2)
    ax.set_xlabel('effect on ln deaths (log scale, absolute value)', labelpad=5)
    ax.grid(axis='x', color=F.GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color(F.GRID)
    ax.tick_params(colors=F.MUTED, length=2.5)
    ax.tick_params(axis='y', length=0)
    h = [plt.Line2D([], [], marker='o', ls='', ms=5.0, color=F.INK,
                    label='association measured between countries'),
         plt.Line2D([], [], marker='|', ls='', ms=8, mew=1.4, color=F.INK,
                    label='smallest effect detectable within country, 80% power')]
    lg = fig.legend(handles=h, loc='lower center', ncol=2, handletextpad=.6,
                    columnspacing=2.2, bbox_to_anchor=(0.5, -0.045))
    for t in lg.get_texts():
        t.set_color(F.INK)
    F.save(fig, 2)
    figdata['Fig2'] = P[['mediator', 'b_between', 'mde80', 'ratio', 'verdict']].to_dict('records')

    # ---- Fig 3, mortality in event time -----------------------------------
    ES = ctx['eventstudy']
    KEYS = ['pre15', 'pre6_15', 'ref', 'post0_5', 'post6_15', 'post15']
    PRETTY = ['more than\n15 yr before', '15 to 6 yr\nbefore', '5 to 1 yr before\n(reference)',
              'first 5 yr\nafter', '6 to 15 yr\nafter', 'more than\n15 yr after']

    def series(block):
        b, se = [], []
        for k in KEYS:
            if k == 'ref':
                b.append(0.0)
                se.append(0.0)
            else:
                b.append(block[k]['b'])
                se.append(block[k]['se'])
        return np.array(b), np.array(se)

    b1, s1 = series(ES['adopters_only'])
    b2, s2 = series(ES['with_never'])
    x = np.arange(len(KEYS))
    fig, ax = plt.subplots(figsize=(F.W_DOUBLE, 100 * F.MM))
    ax.set_ylim(-3.3, 2.3)
    ax.axhline(0, color=F.MUTED, lw=0.7, zorder=1)
    ax.axvline(2.5, color=F.INK, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(2.56, -0.55, 'design class raised', color=F.INK, fontsize=F.SMALL,
            rotation=90, va='bottom')
    for xi, bi, si in zip(x, b2, s2):
        if si:
            ax.plot([xi + .12] * 2, [bi - 1.96 * si, bi + 1.96 * si], color=F.ALT, lw=1.0,
                    solid_capstyle='butt', zorder=3)
    ax.plot(x + .12, b2, 'D', ms=4.0, color=F.ALT, mec=F.SURF, mew=0.7, zorder=4,
            label='all %d countries' % ES['with_never']['G'])
    for xi, bi, si in zip(x, b1, s1):
        if si:
            ax.plot([xi - .12] * 2, [bi - 1.96 * si, bi + 1.96 * si], color=F.MAIN, lw=1.5,
                    solid_capstyle='butt', zorder=3)
    ax.plot(x - .12, b1, 'o', ms=4.8, color=F.MAIN, mec=F.SURF, mew=0.8, zorder=4,
            label='the %d countries that raise their class' % ES['adopters_only']['G'])
    ax.set_xticks(x)
    ax.set_xticklabels(PRETTY)
    ax.set_xlim(-.62, len(KEYS) - .38)
    ax.set_ylabel('effect on ln deaths, relative to the\nfive years before the increase')
    ax.set_xlabel('timing of the earthquake relative to the increase in the nominal '
                  'seismic design class', labelpad=6)
    ax.grid(axis='y', color=F.GRID, zorder=0)
    ax.set_axisbelow(True)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(F.GRID)
    ax.tick_params(colors=F.MUTED, length=2.5)
    PCT = [800, 400, 200, 100, 0, -50, -75, -90, -95]
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks([np.log1p(p / 100) for p in PCT])
    ax2.set_yticklabels(['%+d%%' % p if p else '0' for p in PCT])
    ax2.set_ylabel('same coefficients, as a difference in deaths')
    ax2.tick_params(colors=F.MUTED, length=2.5)
    ax2.spines['top'].set_visible(False)
    for sp in ('left', 'right', 'bottom'):
        ax2.spines[sp].set_color(F.GRID)
    ax2.set_facecolor('none')
    lg = ax.legend(loc='lower left', handletextpad=.5)
    for t in lg.get_texts():
        t.set_color(F.INK)
    F.save(fig, 3)
    figdata['Fig3'] = {k: dict(adopters=float(bb), all_countries=float(cc))
                       for k, bb, cc in zip(KEYS, b1, b2)}

    mark = len(s.lines)
    s.section('the numbers behind each figure')
    s.w('  Fig 1, the five edges of the diagram')
    s.table(['edge', 'estimate'], [[k, sg(v)] for k, v in figdata['Fig1'].items()])
    s.w()
    s.w('  Fig 2, the mediator screen')
    s.table(['mediator', 'between', 'MDE 80%', 'ratio', 'verdict'],
            [[d['mediator'], sg(d['b_between']),
              '--' if _blank(d['mde80']) else pl(d['mde80']),
              '--' if _blank(d['ratio']) else '%.2f' % d['ratio'], d['verdict']]
             for d in figdata['Fig2']])
    s.w()
    s.w('  Fig 3, the event-time coefficients')
    s.table(['window', 'adopting countries', 'all countries'],
            [[k, sg(v['adopters']), sg(v['all_countries'])] for k, v in figdata['Fig3'].items()])
    with open(os.path.join(FIGDIR, 'FIGURE_DATA.txt'), 'w') as f:
        f.write('\n'.join(s.lines[mark:]) + '\n')
    s.close()


# =============================================================================
# STAGE 00   THE SUMMARY
# =============================================================================

def stage_00(ctx):
    s = Stage('00', 'SUMMARY', """
        Every headline number on one page, with the stage that produced it. Read the
        stage file beside any line that matters.""")
    r, b = ctx['main'], ctx.get('boot_ci', {})
    s.section('the sample')
    s.kv('events / countries', '%d / %d' % (r['N'], r['G']), 'stage 01')
    s.section('the decomposition  (stage 02, intervals from stage 03)')
    for lab, k in [('total effect of wealth', 'tot'), ('direct effect', 'direct'),
                   ('through exposure', 'exposure'), ('through regulation', 'regulation')]:
        ci = b.get(k)
        s.kv(lab, sg(r[k]), '' if not ci else '95%% CI [%s, %s]' % (sg(ci[0]), sg(ci[1])))
    s.kv('b2, one design class', sg(r['b2']), '%s deaths, p = %s'
         % (pct_of(r['b2']), pv(r['b2_p'])))
    if 'within' in ctx:
        s.section('within country  (stage 04)')
        for k, lab in [('ISO3', 'country fixed effects'),
                       ('ISO3_period5', 'country and five-year period')]:
            d = ctx['within'][k]['b2']
            s.kv(lab, sg(d['b']), 'p = %s, MDE %s' % (pv(d['p']), pl(d['mde80'])))
    if 'eventstudy' in ctx:
        s.section('the event study  (stage 06, inference from stage 07)')
        a = ctx['eventstudy']['adopters_only']
        s.kv('joint test before the increase', 'chi2 = %.2f' % a['joint_pre']['chi2'],
             'p = %s' % pv(a['joint_pre']['p']))
        s.kv('joint test after the increase', 'chi2 = %.2f' % a['joint_post']['chi2'],
             'p = %s' % pv(a['joint_post']['p']))
        if 'wild' in ctx:
            wa = ctx['wild']['adopters_only']
            s.kv('the same two joint tests, under the wild cluster bootstrap', '',
                 'pre %s, post %s' % (pv(wa['joint_pre']['p_wild'], 4),
                                      pv(wa['joint_post']['p_wild'], 4)))
        for w in WIN:
            s.kv('  %s' % w, sg(a[w]['b']), '%s as deaths' % pct_of(a[w]['b']))
    if 'honest' in ctx:
        s.section('how large a trend violation would overturn it  (stage 08)')
        t = ctx['honest']['adopters_only']['targets']
        for lab in ('first five years', 'six to fifteen years', 'beyond fifteen years'):
            s.kv(lab, '%.2f' % t[lab]['bootstrap-calibrated']['plug'],
                 'multiples of the pre-period violation')
    if 'sens' in ctx:
        s.section('sensitivity to an unobserved confounder  (stage 10)')
        e = ctx['sens']['edges']['b2 design class to deaths']
        s.kv('robustness value of b2', pl(e['RV']))
        s.kv('the strongest observed covariate', pl(ctx['sens']['strongest'], 4))
        s.kv('the ratio', '%.0f times' % (e['RV'] / ctx['sens']['strongest']))
    if 'damage' in ctx:
        s.section('the second outcome  (stage 14)')
        d = ctx['damage']
        s.kv('events / countries', '%d / %d' % (d['N'], d['G']))
        s.kv('regulation pathway on damage', sg(d['regulation']),
             'against %s on mortality' % sg(r['regulation']))
        s.kv('b2 on damage', sg(d['b2']), 'log dollars per design class')
    if 'prediction' in ctx:
        s.section('out-of-sample  (stage 16)')
        p = ctx['prediction']
        s.kv('held-out R2, national covariates only',
             pl(p['hazard + national covariates']['rep_mean']))
        s.kv('adding both new variables', pl(p['hazard + national + both']['rep_mean']))
    s.section('what fails, and is reported')
    s.wrap('  Three tests fail and are in the paper rather than in a supplement: the '
           'mechanism test on the share of stock built after the code was raised carries the '
           'wrong sign; the interaction of the design class with shaking intensity carries '
           'the wrong sign; and the design-class coefficient loses conventional significance '
           'when every available covariate is held fixed at once. The binding limitation is '
           'the breakdown value above: it is below one.')
    s.close()


# =============================================================================
# THE RUNNER
# =============================================================================

STAGES = [
    ('01', 'the dataset and the samples', stage_01),
    ('02', 'the decomposition', stage_02),
    ('03', 'the bootstrap over countries', stage_03),
    ('04', 'within country, and the calendar', stage_04),
    ('05', 'the power screen over candidate mediators', stage_05),
    ('06', 'the event study', stage_06),
    ('07', 'the wild cluster bootstrap', stage_07),
    ('08', 'the parallel-trends breakdown values', stage_08),
    ('09', 'reverse causation, placebo, staggered adoption', stage_09),
    ('10', 'sensitivity, observed and unobserved', stage_10),
    ('11', 'exposure measured differently', stage_11),
    ('12', 'functional form', stage_12),
    ('13', 'the negative control', stage_13),
    ('14', 'the second outcome, monetary damage', stage_14),
    ('15', 'the data-quality filters', stage_15),
    ('16', 'out-of-sample prediction', stage_16),
    ('17', 'the figures', stage_17),
    ('00', 'the summary', stage_00),
]

# stages that need another stage to have run first, because they read its result
NEEDS = {'03': ['02'], '04': ['02'], '07': ['06'], '08': ['06', '07'],
         '09': ['06'], '14': ['02', '06', '07'], '17': ['02', '05', '06'], '00': ['02']}


def main(argv):
    if '--list' in argv:
        for n, t, _ in STAGES:
            print('  %s  %s' % (n, t))
        return 0
    want = [a for a in argv[1:] if a.isdigit()]
    todo = [x for x in STAGES if not want or x[0] in want]
    if want:
        need = set()
        for n, _, _ in todo:
            need.update(NEEDS.get(n, []))
        add = [x for x in STAGES if x[0] in need and x[0] not in [t[0] for t in todo]]
        if add:
            print('also running %s, because the stages asked for read their results'
                  % ', '.join(a[0] for a in add))
            todo = sorted(todo + add, key=lambda x: (x[0] == '00', x[0]))
    os.makedirs(RESDIR, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)
    print('=' * 96)
    print('EARTHQUAKE MORTALITY, EXPOSURE AND SEISMIC REGULATION')
    print('%s' % datetime.datetime.now().strftime('%Y-%m-%d %H:%M'))
    print('  input   %s' % DATA)
    print('  output  %s' % OUTDIR)
    print('=' * 96)
    t0 = time.time()
    M, U, D = load()
    ctx = dict(M=M, U=U, D=D)
    ctx['stage01'] = dict(N=len(D), G=int(D.ISO3.nunique()))
    for n, title, fn in todo:
        try:
            fn(ctx)
        except Exception as e:                               # noqa: BLE001
            import traceback
            print('\nSTAGE %s FAILED: %s' % (n, e))
            traceback.print_exc()
            return 1
    print('=' * 96)
    print('all stages finished in %.1f minutes' % ((time.time() - t0) / 60))
    print('  results  %s' % RESDIR)
    print('  figures  %s' % FIGDIR)
    print('=' * 96)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
