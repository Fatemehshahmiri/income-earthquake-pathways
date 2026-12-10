"""Study-area figure: events on a Mollweide map with the design class in force, and the country-year class record."""
import os, sys
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry import LineString, Polygon, box
import V5_PIPELINE as V
E = V.E
from V5_STYLE import plt, W2, INK, MUTED, LIGHT, RAMP, NODATA, OCEAN, EXPO as EVT, panel, save
LAYERS = os.environ.get('EQ_LAYERS', '../maps')
OUT = os.path.join(V.OUT, 'figures')
MOLL = 'ESRI:54009'
HOLLOW = '#5a5955'


def outline(n=721):
    lat = np.linspace(-90, 90, n)
    ring = [(-180, y) for y in lat] + [(180, y) for y in lat[::-1]]
    return gpd.GeoSeries([Polygon(ring)], crs=4326).to_crs(MOLL)


def graticule():
    lines = [LineString([(x, y) for y in np.linspace(-90, 90, 181)]) for x in range(-180, 181, 30)]
    lines += [LineString([(x, y) for x in np.linspace(-180, 180, 361)]) for y in range(-60, 61, 30)]
    return gpd.GeoSeries(lines, crs=4326).to_crs(MOLL)


def class_in(ct, iso, year):
    g = ct[(ct.ISO3 == iso) & (ct.Year_From <= year) & (ct.Year_To >= year)]
    return float(g.GEM_Index.iloc[0]) if len(g) else np.nan


def main():
    M, U, D = E.load()
    ct = pd.read_csv(V.CT)
    U = U.copy()
    U['cls'] = pd.to_numeric(U['Damage_Order'], errors='coerce')
    U['defl'] = E.CPI_BASE / pd.to_numeric(U['CPI_Value'], errors='coerce')
    DD = U.dropna(subset=['cls', 'defl', V.T, V.M1, V.M2, E.POP] + V.HZ)
    mort = set(D.NOAA_id)
    ev = gpd.GeoDataFrame(DD, geometry=gpd.points_from_xy(DD.Longitude, DD.Latitude), crs=4326).to_crs(MOLL)
    ev['mort'] = ev.NOAA_id.isin(mort)

    w = gpd.read_file(os.path.join(LAYERS, 'ne_110m_countries.geojson'))
    w['iso'] = np.where(w.ISO_A3 == '-99', w.ADM0_A3, w.ISO_A3)
    w['iso'] = w['iso'].replace({'KOS': 'XKX'})
    w['cls'] = [class_in(ct, i, 2024) for i in w.iso]
    w = w[w.iso != 'ATA']
    w['geometry'] = w.geometry.intersection(box(-179.999, -89.999, 179.999, 89.999))
    w = w.to_crs(MOLL)
    segs = []
    for geom in gpd.read_file(os.path.join(LAYERS, 'PB2002_boundaries.json')).geometry:
        for line in getattr(geom, 'geoms', [geom]):
            c = list(line.coords)
            run_ = [c[0]]
            for a, b in zip(c[:-1], c[1:]):
                if abs(b[0] - a[0]) > 180:
                    if len(run_) > 1:
                        segs.append(LineString(run_))
                    run_ = [b]
                else:
                    run_.append(b)
            if len(run_) > 1:
                segs.append(LineString(run_))
    plates = gpd.GeoSeries(segs, crs=4326).to_crs(MOLL)

    H = 9.0
    fig = plt.figure(figsize=(W2, H))
    ax = fig.add_axes([0.0, 5.45 / H, 1.0, 3.45 / H])
    outline().plot(ax=ax, color=OCEAN, edgecolor=MUTED, lw=0.5, zorder=0)
    graticule().plot(ax=ax, color='#d9dde2', lw=0.3, zorder=1)
    w[w.cls.isna()].plot(ax=ax, color=NODATA, edgecolor='white', lw=0.3, zorder=2)
    for k in range(4):
        w[w.cls == k + 1].plot(ax=ax, color=RAMP[k], edgecolor='white', lw=0.3, zorder=2)
    plates.plot(ax=ax, color=LIGHT, lw=0.5, zorder=3)
    sz = lambda m: 0.9 * np.exp(0.9 * (m - 4.9))
    oth = ev[~ev.mort]
    ax.scatter(oth.geometry.x, oth.geometry.y, s=sz(oth.Magnitude), facecolor='none', edgecolor=HOLLOW,
               lw=0.4, zorder=4)
    mo = ev[ev.mort]
    ax.scatter(mo.geometry.x, mo.geometry.y, s=sz(mo.Magnitude), facecolor=EVT, edgecolor='white',
               lw=0.3, zorder=5)
    ax.set_axis_off(); ax.set_aspect('equal'); ax.set_xlabel(''); ax.set_ylabel('')
    panel(ax, 'a', x=0.0, y=0.97, ha='left')
    h = [Patch(fc=RAMP[k], label=l) for k, l in enumerate(['1 pre-code', '2 low code', '3 moderate code', '4 high code'])]
    h += [Patch(fc=NODATA, label='not in code table')]
    leg1 = ax.legend(handles=h, title='Design class in force, 2024', loc='upper left', bbox_to_anchor=(0.0, 0.0),
                     frameon=False, handlelength=1.3, handleheight=0.9, labelspacing=0.3)
    leg1._legend_box.align = 'left'
    ax.add_artist(leg1)
    e = [Line2D([], [], ls='', marker='o', ms=5, mfc=EVT, mec='white', mew=0.3,
                label='Mortality sample (%d events, %d countries)' % (len(D), D.ISO3.nunique())),
         Line2D([], [], ls='', marker='o', ms=5, mfc='none', mec=HOLLOW, mew=0.6,
                label='Damage sample only (%d further events)' % (len(DD) - len(D))),
         Line2D([], [], color=LIGHT, lw=0.9, label='Plate boundaries (Bird 2003)')]
    for m_ in (5.0, 6.5, 8.0):
        e.append(Line2D([], [], ls='', marker='o', ms=np.sqrt(sz(m_)), mfc='none', mec=MUTED, mew=0.6,
                        label='Mw %.1f' % m_))
    ax.legend(handles=e, loc='upper right', bbox_to_anchor=(1.0, 0.0), frameon=False, ncol=2,
              columnspacing=1.2, handletextpad=0.4, labelspacing=0.55)

    sample = D.groupby('ISO3').size()
    years = np.arange(1960, 2025)
    rows = []
    for iso in sample.index:
        r = np.array([class_in(ct, iso, y) for y in years])
        first_hi = next((y for y, c in zip(years, r) if c >= 3), 9999)
        rows.append((iso, r, first_hi, sample[iso]))
    rows.sort(key=lambda r: (r[2], -r[3]))
    cmap = ListedColormap(RAMP); cmap.set_bad(NODATA)
    half = (len(rows) + 1) // 2
    for j, part in enumerate((rows[:half], rows[half:])):
        bx = fig.add_axes([0.065 + 0.5 * j, 0.45 / H, 0.42, 3.64 / H])
        mat = np.array([r[1] for r in part])
        bx.imshow(np.ma.masked_invalid(mat), aspect='auto', cmap=cmap,
                  norm=BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], 4),
                  extent=(years[0] - 0.5, years[-1] + 0.5, half - 0.5, -0.5), interpolation='nearest')
        for k, (iso, _, _, _) in enumerate(part):
            yrs = D[D.ISO3 == iso].Year.values
            bx.plot(yrs, np.full(len(yrs), k), ls='', marker='|', ms=6, mew=0.9, color=EVT,
                    path_effects=[pe.withStroke(linewidth=2.0, foreground=INK)])
        bx.set_ylim(half - 0.5, -0.5)
        bx.set_yticks(range(len(part))); bx.set_yticklabels([r[0] for r in part])
        bx.tick_params(axis='y', length=0, pad=2)
        bx.set_xticks(range(1960, 2025, 20)); bx.set_xlim(years[0] - 0.5, years[-1] + 0.5)
        bx.axvline(1979.5, color=INK, lw=0.6, ls='--')
        bx.set_xlabel('Year')
        for s_ in ('top', 'right', 'left'):
            bx.spines[s_].set_visible(False)
        if j == 0:
            panel(bx, 'b', x=-0.1, y=1.01)
            bx.text(1978.8, half - 1, 'catalogue starts', fontsize=8, color=INK, rotation=90, ha='right',
                    va='bottom', bbox=dict(fc='white', ec='none', pad=1))
    save(fig, OUT, 'Fig1_study_area', 1, manual=True)
    print('countries in panel b:', len(rows), '| events plotted:', len(ev), 'mortality', int(ev.mort.sum()))


if __name__ == '__main__':
    main()
