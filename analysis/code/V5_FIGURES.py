"""Figures 2-5 of the v5 manuscript (Fig. 1 is V5_FIG_STUDY_AREA.py). Values as in Table 3 and 05_power_screen."""
import os, re
import numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch
import V5_PIPELINE as V
from V5_STYLE import plt, W2, INK, MUTED, GRID, LIGHT, EXPO, REG, DIRECT, TOTAL, panel, save
E = V.E
OUT = os.path.join(V.OUT, 'figures')
sg = lambda v: ('%+.3f' % v).replace('-', '−')

# (estimate, lo, hi): Table 3, country-bootstrap 95% intervals
DEC = {'Log deaths (682 events, 56 countries)':
       dict(expo=(0.138, 0.073, 0.196), reg=(-0.172, -0.298, -0.064), direct=(-0.458, -0.708, -0.161),
            total=(-0.492, -0.727, -0.260)),
       'Log damage (1,274 events, 61 countries)':
       dict(expo=(0.098, 0.023, 0.168), reg=(-0.216, -0.338, -0.119), direct=(0.065, -0.155, 0.314),
            total=(-0.048, -0.216, 0.155))}


def fig2():
    fig, ax = plt.subplots(figsize=(W2, 2.75))
    ax.set_xlim(0, 10); ax.set_ylim(-0.1, 6.1); ax.axis('off')
    box = dict(T=(1.25, 3.0, 'National income\nper head, T', INK), M1=(5.0, 5.0, 'Built-up volume\nwithin 50 km, M₁', EXPO),
               M2=(5.0, 1.0, 'Design class\nin force, M₂', REG), Y=(8.75, 3.0, 'Losses, Y', INK))
    for x, y, s, c in box.values():
        ax.add_patch(FancyBboxPatch((x - 1.1, y - 0.5), 2.2, 1.0, boxstyle='round,pad=0.02', fc='white', ec=c, lw=1.0))
        ax.text(x, y, s, ha='center', va='center', color=INK)

    def arrow(a, b, lab, col, off=(0, 0)):
        ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='-|>,head_length=0.5,head_width=0.25', lw=1.2,
                                                        color=col, shrinkA=0, shrinkB=0))
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], lab, ha='center', va='center', color=INK,
                bbox=dict(fc='white', ec='none', pad=0.6))
    arrow((2.1, 3.5), (3.9, 4.75), 'a₁  +0.508 / +0.342', EXPO, (-0.75, 0.35))
    arrow((2.1, 2.5), (3.9, 1.25), 'a₂  +0.384 / +0.357', REG, (-0.75, -0.35))
    arrow((6.1, 4.75), (7.9, 3.5), 'b₁  +0.271 / +0.286', EXPO, (0.75, 0.35))
    arrow((6.1, 1.25), (7.9, 2.5), 'b₂  −0.448 / −0.605', REG, (0.75, -0.35))
    arrow((2.35, 3.0), (7.65, 3.0), 'θ  −0.458 / +0.065', DIRECT)
    ax.text(5.0, 5.95, 'Exposure pathway a₁b₁  +0.138 / +0.098', ha='center', va='top', color=INK, fontweight='bold')
    ax.text(5.0, 0.05, 'Regulation pathway a₂b₂  −0.172 / −0.216', ha='center', va='bottom', color=INK,
            fontweight='bold')
    ax.text(0.05, 5.95, 'Values:\nlog deaths / log damage', ha='left', va='top', color=MUTED)
    save(fig, OUT, 'Fig2_structure', 2)


def fig3():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    keys = [('expo', 'Through\nexposure', EXPO), ('reg', 'Through\nregulation', REG), ('direct', 'Direct', DIRECT)]
    for ax, (lab, d), letter in zip(axs, DEC.items(), 'ab'):
        cum, bw = 0.0, 0.56
        for i, (k, name, col) in enumerate(keys):
            e, lo, hi = d[k]
            end = cum + e
            ax.bar(i, end - cum, bottom=cum, width=bw, color=col, edgecolor='white', lw=0.6, zorder=2)
            wl, wh = end - (e - lo), end + (hi - e)
            ax.plot([i, i], [wl, wh], color=INK, lw=0.9, zorder=3)
            ax.plot([i + bw / 2, i + 1 - bw / 2], [end, end], color=MUTED, lw=0.5, ls=(0, (2, 1.5)), zorder=1)
            ax.text(i + 0.07, (wh + 0.025) if e > 0 else (wl - 0.025), sg(e), ha='left',
                    va='bottom' if e > 0 else 'top', color=INK)
            cum = end
        e, lo, hi = d['total']
        ax.bar(3, e, width=bw, color=TOTAL, edgecolor='white', lw=0.6, zorder=2)
        ax.plot([3, 3], [lo, hi], color=INK, lw=0.9, zorder=3)
        ax.text(3.07, (hi + 0.025) if e > 0 else (lo - 0.025) if hi < 0 else (hi + 0.025), sg(e),
                ha='left', va='bottom' if hi >= 0 else 'top', color=INK)
        ax.axhline(0, color=INK, lw=0.6, zorder=1)
        ax.set_xticks(range(4)); ax.set_xticklabels([k[1] for k in keys] + ['Total'])
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.55, 3.75); ax.set_ylim(-0.9, 0.42)
        ax.grid(axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.text(-0.5, 0.40, lab, ha='left', va='top', color=INK)
        panel(ax, letter, x=-0.02 if letter == 'a' else 0.0, y=1.0)
    axs[0].set_ylabel('Log points per log point\nof GDP per head')
    axs[1].tick_params(axis='y', length=0)
    save(fig, OUT, 'Fig3_decomposition', 3)


def fig4():
    txt = open(os.path.join(os.path.dirname(V.OUT), 'out_legacy', 'results', '05_power_screen.txt')).read()
    block = txt.split('13 candidate mediators')[1].split('The last column')[0]
    rows = []
    for ln in block.splitlines():
        m = re.match(r'\s{2}(\S.*?)\s{2,}(\d+)\s+[\d.]+%\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.*)$', ln)
        if m and m.group(7) != '--':
            rows.append((m.group(1)[0].upper() + m.group(1)[1:], float(m.group(7)), m.group(8).strip()))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(W2, 3.3))
    for i, (lab, r, v) in enumerate(rows):
        col = EXPO if lab.startswith('Built-up') else REG if 'design class' in lab.lower() else MUTED
        ok = v == 'powered'
        ax.plot([r], [i], 'o', ms=6, mfc=col if ok else 'white', mec=col, mew=1.0, zorder=3)
        ax.text(r * 1.13, i, '%.2f' % r, va='center', color=INK)
    ax.axvline(1, color=INK, lw=0.7, ls='--')
    ax.set_xscale('log'); ax.set_xlim(0.3, 250)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100]); ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '50', '100'])
    ax.minorticks_off()
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Minimum detectable effect within country ÷ association between countries (log scale)')
    ax.text(0.93, len(rows) - 0.4, '← testable', ha='right', color=INK)
    ax.text(1.08, len(rows) - 0.4, 'cannot be tested →', ha='left', color=INK)
    ax.set_ylim(-0.6, len(rows) + 0.1)
    ax.grid(axis='x', color=GRID, lw=0.5); ax.set_axisbelow(True)
    save(fig, OUT, 'Fig4_power_screen', 4)
    return rows


def fig5():
    M, U, D = E.load()
    S, cols = V.stack(D.reset_index(drop=True), V.increases(pd.read_csv(V.CT)))
    f = V.fe_fit(S, V.Y, [V.T, V.M1] + V.HZ + cols, ('sc', 'sp'))
    mid = {'pre16_20': -18, 'pre6_15': -10.5, 'post0_5': 2.5, 'post6_15': 10.5, 'post16_20': 18}
    pts = sorted([(mid[c[2:]],) + V.coef(f, c)[:2] for c in cols] + [(-3, 0.0, 0.0)])
    fig, ax = plt.subplots(figsize=(W2, 2.9))
    ax.axvspan(-0.5, 20.5, color='#eef3fa', zorder=0, lw=0)
    for x, b, se in pts:
        col = REG if x > 0 else MUTED
        if se > 0:
            ax.plot([x, x], [b - 1.96 * se, b + 1.96 * se], color=col, lw=1.2, zorder=2)
            ax.plot([x], [b], 'o', ms=6, color=col, mec='white', mew=0.8, zorder=3)
        else:
            ax.plot([x], [b], 'D', ms=5, mfc='white', mec=INK, mew=1.0, zorder=3)
    ax.axhline(0, color=INK, lw=0.6); ax.axvline(-0.5, color=INK, lw=0.7, ls='--')
    ax.text(0.2, 1.1, 'after the increase', ha='left', va='top', color=REG)
    ax.text(-1.2, 1.1, 'before', ha='right', va='top', color=MUTED)
    ax.set_xlim(-20.8, 20.8); ax.set_ylim(-2.15, 1.2)
    ax.set_xticks([-18, -10.5, -3, 2.5, 10.5, 18])
    ax.set_xticklabels(['−20 to −16', '−15 to −6', '−5 to −1\n(reference)', '0 to 5', '6 to 15', '16 to 20'])
    ax.set_xlabel('Years relative to an increase in the design class')
    ax.set_ylabel('Log deaths relative to reference')
    ax.grid(axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
    save(fig, OUT, 'Fig5_stacked_event_study', 5)
    return [(c, V.coef(f, c)[:2]) for c in cols]


if __name__ == '__main__':
    fig2(); fig3()
    print(fig4())
    print(fig5())
