"""Build one analysis-ready file from every source used in this project.

One row per earthquake, keyed on NOAA_id. Everything that was held in a separate file or
constructed in memory is written out, so that a reader needs this file and nothing else.
A companion dictionary records, for every column, where it came from, its unit and its
coverage.
"""
import numpy as np, pandas as pd, os, hashlib, datetime

# Paths are overridable so that a replicator can run the builder into a scratch directory and
# diff the result against the deposited dataset without overwriting it.
AUD = os.environ.get('AUD_DIR', '../03_intermediate_extracts')          # the intermediate extracts
OUT = os.environ.get('OUT_DIR', '../02_final')    # where the dataset is written
REF = os.environ.get('REF_DIR', '../03_intermediate_extracts')    # the frozen seismic code table
BASE_CSV = os.environ.get('BASE_CSV',
                          '../01_initial/HC_SCM_expanded_dataset.csv')
EP = [1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025]
DICT = []


def note(col, group, source, unit, desc):
    DICT.append({'column': col, 'group': group, 'source': source, 'unit': unit,
                 'description': desc})


# ------------------------------------------------------------------ base ----
M = pd.read_csv(BASE_CSV, low_memory=False)
BASE_COLS = list(M.columns)
print('base: %d rows x %d cols' % M.shape)

GRP = {
 'Year Mo Dy Hr Mn Sec Location Name NOAA_id USGS_id': ('event identity', 'NOAA NCEI / USGS ComCat', ''),
 'Latitude Longitude ISO3 Country_Name_ISO Detected_Country Epicentre_ISO3 Epicentre_Adm1_name Epicentre_to_land_km Multi_Country': ('location', 'NOAA NCEI / USGS / GAUL', 'degrees, km'),
 'Magnitude depth MMI(MAX) PGA(MAX) PGV(MAX) PSA 0.3s(MAX) PSA 1.0s(MAX) PSA 3.0s(MAX) NOAA_Mag NOAA_Depth NOAA_MMI Vs30_Epicentre Src_PGA Src_PGV Src_PSA30 ShakeMap_available USGS_match_km USGS_match_s': ('hazard', 'USGS ShakeMap / ComCat / NOAA', 'Mw, km, g, cm/s, MMI, m/s'),
 'Damage ($Mil) Damage_Adjusted_2024 Damage_Order Total_Damage_Mil Total_Damage_Order Deaths Deaths_Total Has_Dollar_Damage': ('loss', 'NOAA NCEI', 'millions USD, counts, ordinal class'),
 'TotalGDP($Mil) GDP_Adjusted_2024 GDPpc_WDI_USD GDPpc_Adjusted_2024 WB_GDPpc_const2015 WB_Population WB_Land_km2 WB_Urban_pct density CPI_Value GDP_source': ('economy', 'World Bank WDI / IMF CPI', 'millions USD, people, per cent, per km2'),
 'WGI_ControlCorruption WGI_RegulatoryQuality WGI_GovEffectiveness VDem_Corruption': ('governance', 'World Bank WGI / V-Dem', 'index'),
 'GEM_Adm1_ID GEM_Adm1_match GEM_Adm1_repl_cost_usd GEM_Adm1_occupants GEM_Adm1_buildings GEM_Adm1_share_bldg_CDM_CDH GEM_Adm1_share_cost_CDM_CDH GEM_Adm1_share_bldg_CDN GEM_Adm1_share_bldg_CDH': ('exposure, GEM admin-1', 'GEM Global Exposure Model', 'USD, people, count, share'),
 'GEM_R50_repl_cost_usd GEM_R50_occupants GEM_R50_n_units GEM_R50_share_bldg_CDM_CDH': ('exposure, GEM 50 km', 'GEM Global Exposure Model', 'USD, people, count, share'),
 'GEM_Nat_repl_cost_usd GEM_Nat_share_bldg_CDM_CDH GEM_Nat_share_cost_CDM_CDH GEM_Nat_share_bldg_CDN GEM_Stock_Modern_Share GEM_Stock_Level': ('exposure, GEM national', 'GEM Global Exposure Model', 'USD, share'),
 'GEM_Class GEM_Index': ('seismic code, GEM taxonomy', 'GEM regulatory taxonomy', 'tier 1-4'),
 'Pop_Exposed_MMI6plus Pop_Exposed_MMI7plus Pop_Exposed_MMI8plus PAGER_available PAGER_alertlevel': ('population exposed', 'USGS PAGER', 'people'),
}
# Assign group labels column by column. Five base columns carry a space in their name
# ("Location Name", the three "PSA x(MAX)" columns and "Damage ($Mil)"), so splitting the key
# string on whitespace never matched them and they fell through to the generic label. They are
# listed explicitly here; their provenance is the same as their neighbours, which the data
# themselves confirm: the PSA columns share the non-null pattern and the Src_PSA30 provenance
# flag of PGA and PGV, and "Damage ($Mil)" is identical to NOAA_damageMillionsDollars on all
# 455 events where both are present.
EXPLICIT = {
 'Location Name': ('event identity', 'NOAA NCEI / USGS ComCat', ''),
 'PSA 0.3s(MAX)': ('hazard', 'USGS ShakeMap / ComCat / NOAA', 'g'),
 'PSA 1.0s(MAX)': ('hazard', 'USGS ShakeMap / ComCat / NOAA', 'g'),
 'PSA 3.0s(MAX)': ('hazard', 'USGS ShakeMap / ComCat / NOAA', 'g'),
 'Damage ($Mil)': ('loss', 'NOAA NCEI', 'millions USD'),
}
ASSIGN = dict(EXPLICIT)
for keys, meta in GRP.items():
    for c in BASE_COLS:
        if c not in ASSIGN and c in keys.split():
            ASSIGN[c] = meta
missed = [c for c in BASE_COLS if c not in ASSIGN
          and not (c.startswith('Flag_') or c.startswith('Sample_')
                   or c in ('In_Original_Dataset', 'N_flags'))]
if missed:
    raise SystemExit('base columns with no source assigned: %s' % missed)
for c in BASE_COLS:
    if c in ASSIGN:
        g, s, u = ASSIGN[c]
    elif c.startswith('Flag_') or c.startswith('Sample_') or c in ('In_Original_Dataset', 'N_flags'):
        g, s, u = 'quality flag / sample membership', 'dataset build pipeline', 'boolean'
    else:
        raise SystemExit('unlabelled base column: %s' % c)
    note(c, g, s, u, 'as supplied in HC_SCM_expanded_dataset.csv')

# ------------------------------------------------------- NOAA casualties ----
CAS = pd.read_csv(os.path.join(AUD, 'NOAA_CAS.csv'))
drop = [c for c in CAS.columns if c.startswith('chk_')] + ['country', 'locationName',
                                                           'eqMagMw', 'eqDepth']
CAS = CAS.drop(columns=[c for c in drop if c in CAS.columns])
CAS = CAS.rename(columns={c: 'NOAA_' + c for c in CAS.columns if c != 'NOAA_id'})
_n = len(M); M = M.merge(CAS, on='NOAA_id', how='left'); assert len(M) == _n, 'NOAA_CAS merge changed the row count'
for c in CAS.columns:
    if c != 'NOAA_id':
        note(c, 'casualties and destruction', 'NOAA NCEI API (re-extracted)',
             'count or ordinal class 1-4',
             'ordinal classes: 1 = 1-50, 2 = 51-100, 3 = 101-1000, 4 = 1001+')

# ------------------------------------------------------------- BQCI ---------
# The source file carries repeated and occasionally conflicting rows for the same
# country-year (1,107 keys, 132 duplicated, 40 of them with more than one distinct
# value), so it is collapsed to the median before merging. Both the year-specific and
# the country-level value are provided; the analyses in the papers use the country
# median, which is what tables.py computes.
B = pd.read_csv(os.path.join(AUD, 'BQCI.csv'))
By = B.groupby(['ISO3', 'Year'], as_index=False)['BQCI_0_15'].median() \
       .rename(columns={'BQCI_0_15': 'BQCI_year'})
Bc = B.groupby('ISO3', as_index=False)['BQCI_0_15'].median() \
       .rename(columns={'BQCI_0_15': 'BQCI_country_median'})
# The country median is taken over every year the Doing Business panel covers, which is why
# the full country-year panel has to be the input here rather than a file restricted to the
# years our events fall in: for nine countries the two medians differ by up to two index
# points. The panel shipped in 02_data/intermediate is the retrieved one, 1,239 rows over
# 1,107 country-year keys, and it reproduces both BQCI columns of the dataset exactly.
n_before = len(M)
M = M.merge(By, on=['ISO3', 'Year'], how='left').merge(Bc, on='ISO3', how='left')
assert len(M) == n_before, 'BQCI merge changed the row count'
note('BQCI_year', 'enforcement', 'World Bank Doing Business (discontinued 2021)',
     'index 0-15', 'Building Quality Control Index for that country and year, median of '
     'any repeated source rows')
note('BQCI_country_median', 'enforcement', 'World Bank Doing Business (discontinued 2021)',
     'index 0-15', 'country-level median across all available years; this is the variable '
     'the published analyses use')

# ------------------------------------------------------------- GHSL discs ---
for k in (25, 50, 100):
    g = pd.read_csv(os.path.join(AUD, 'ghsl_r%d.csv' % k))
    cols = ['built_s_%d' % y for y in EP] + ['built_v_%d' % y for y in EP]
    g = g[['event_id'] + cols].rename(columns={c: 'GHSL%d_%s' % (k, c) for c in cols})
    g = g.rename(columns={'event_id': 'NOAA_id'})
    _n = len(M); M = M.merge(g, on='NOAA_id', how='left'); assert len(M) == _n, 'GHSL merge changed the row count'
    for c in cols:
        note('GHSL%d_%s' % (k, c), 'exposure, GHSL %d km disc' % k,
             'JRC GHS-BUILT-V/S R2023A via Google Earth Engine',
             'm2 (surface) or m3 (volume)',
             'built-up %s within %d km of the epicentre, epoch %s'
             % ('surface' if '_s_' in c else 'volume', k, c.split('_')[-1]))
    # interpolated to the event year
    for kind in ('s', 'v'):
        V = M[['GHSL%d_built_%s_%d' % (k, kind, y) for y in EP]].values.astype(float)
        yr = pd.to_numeric(M['Year'], errors='coerce').values.astype(float)
        nm = 'GHSL%d_%s_at_event_year' % (k, 'surface' if kind == 's' else 'volume')
        M[nm] = [np.interp(y, EP, V[i]) if np.isfinite(y) and np.all(np.isfinite(V[i]))
                 else np.nan for i, y in enumerate(yr)]
        M[nm] = M[nm].where(M[nm] > 0)
        note(nm, 'exposure, GHSL %d km disc' % k, 'derived',
             'm2 or m3', 'linear interpolation of the eleven epochs to the event year; '
                         'zeros set missing because log(0) is undefined')

# ------------------------------------------------- event -> province map ----
E = pd.read_csv(os.path.join(AUD, 'ev2adm.csv'))[['event_id', 'gaul0_name', 'gaul1_code',
                                                  'gaul1_name', 'gem_adm1']]
E = E.rename(columns={'event_id': 'NOAA_id', 'gaul0_name': 'GAUL_country',
                      'gaul1_code': 'GAUL_adm1_code', 'gaul1_name': 'GAUL_adm1_name',
                      'gem_adm1': 'GEM_adm1_id'})
_n = len(M); M = M.merge(E, on='NOAA_id', how='left'); assert len(M) == _n, 'province map merge changed the row count'
for c, dsc in [('GAUL_country', 'country name in the GAUL layer'),
               ('GAUL_adm1_code', 'GAUL admin-1 identifier of the struck province'),
               ('GAUL_adm1_name', 'name of the struck province'),
               ('GEM_adm1_id', 'GEM admin-1 identifier')]:
    note(c, 'province identification', 'FAO GAUL via Google Earth Engine', '', dsc)

# --------------------------------------------------- province-level panel ---
P = pd.concat([pd.read_csv(os.path.join(AUD, 'adm1_p%d.csv' % i)) for i in (1, 2, 3)],
              ignore_index=True).drop_duplicates(subset=['ADM1_CODE'])
pcols = ['built_s_%d' % y for y in EP] + ['built_v_%d' % y for y in EP]
P = P[['ADM1_CODE'] + pcols].rename(columns={c: 'PROV_' + c for c in pcols})
_n = len(M)
M = M.merge(P, left_on='GAUL_adm1_code', right_on='ADM1_CODE', how='left').drop(columns=['ADM1_CODE'])
assert len(M) == _n, 'province panel merge changed the row count'
for c in pcols:
    note('PROV_' + c, 'exposure, province panel',
         'JRC GHS-BUILT-V/S R2023A over GAUL admin-1 polygons',
         'm2 or m3', 'built-up %s of the whole struck province, epoch %s'
         % ('surface' if '_s_' in c else 'volume', c.split('_')[-1]))
for kind in ('s', 'v'):
    V = M[['PROV_built_%s_%d' % (kind, y) for y in EP]].values.astype(float)
    yr = pd.to_numeric(M['Year'], errors='coerce').values.astype(float)
    nm = 'PROV_%s_at_event_year' % ('surface' if kind == 's' else 'volume')
    M[nm] = [np.interp(y, EP, V[i]) if np.isfinite(y) and np.all(np.isfinite(V[i]))
             else np.nan for i, y in enumerate(yr)]
    M[nm] = M[nm].where(M[nm] > 0)
    note(nm, 'exposure, province panel', 'derived', 'm2 or m3',
         'the province series interpolated to the event year')

# ------------------------------------------------------ nominal code table --
T = pd.read_csv(os.path.join(REF, 'GEM_NOMINAL_CODE_TABLE_FINAL.csv'))
by = {k: g for k, g in T.groupby('ISO3')}
rows = []
for iso, yr in zip(M['ISO3'].astype(str), pd.to_numeric(M['Year'], errors='coerce')):
    g = by.get(iso)
    r = {'Nom_tier': np.nan, 'Nom_class': np.nan, 'Nom_source': np.nan,
         'Nom_confidence': np.nan, 'Nom_year_from': np.nan, 'Nom_uncertain': np.nan}
    if g is not None and np.isfinite(yr):
        m = g[(g['Year_From'] <= yr) & (g['Year_To'] >= yr)]
        if len(m):
            x = m.iloc[0]
            r = {'Nom_tier': float(x['GEM_Index']), 'Nom_class': x.get('GEM_Class'),
                 'Nom_source': x.get('Source'), 'Nom_confidence': x.get('Confidence'),
                 'Nom_year_from': x.get('Year_From'),
                 'Nom_uncertain': 1.0 if str(x.get('Uncertain_From')) not in ('nan', '') else 0.0}
    rows.append(r)
M = pd.concat([M, pd.DataFrame(rows, index=M.index)], axis=1)
M['Nom_bin'] = (M['Nom_tier'] >= 3).astype(float).where(M['Nom_tier'].notna())
M['Nom_any'] = (M['Nom_tier'] >= 2).astype(float).where(M['Nom_tier'].notna())
for c, dsc in [('Nom_tier', 'nominal design class in force that year, 1 = pre-code to 4 = high code'),
               ('Nom_class', 'the class label'), ('Nom_source', 'citable source for that row'),
               ('Nom_confidence', 'coder confidence'), ('Nom_year_from', 'first year of the regime'),
               ('Nom_uncertain', '1 if the adoption year is uncertain'),
               ('Nom_bin', '1 if the tier is moderate or high (>= 3)'),
               ('Nom_any', '1 if any seismic code is in force (>= 2)')]:
    note(c, 'seismic regulation, de jure', 'frozen country x year code table '
         '(GEM, Crowley et al. 2021, and primary national sources)', 'tier or indicator', dsc)

# --------------------------------------------------------- PGV repair ------
# ShakeMap writes peak ground velocity twice over, in different units: info.json carries
# it as the natural log of cm/s, grid.xml carries it in cm/s (USGS ShakeMap Manual,
# Worden & Wald 2016, "Output products"). The fetcher calibrates the info route against
# the grid route and exponentiates when the calibration says the values are logs. A
# minority of info.json records already hold linear cm/s, so exponentiating them a second
# time produces a number that is not a velocity: the largest reaches 8.5e47 cm/s.
#
# The repair inverts exactly that second exponentiation, which is a log, and is applied
# only to records above the plausibility threshold. It invents nothing: the recovered
# value is the number ShakeMap published.
#
# Threshold. 300 cm/s is above the largest peak ground velocity in the strong-motion
# record and the separation in this dataset is clean: the largest untouched value is
# 217.8 cm/s and the smallest repaired one 307.4 cm/s, so no record sits near the cut.
#
# Validation. Peak velocity divided by peak acceleration is a property of the ground
# motion, not of the file format, so it must not differ between routes. After the repair
# the median ratio is 68.4 cm/s per g against 65.9 for info records that were never
# touched and 85.3 for grid records; before the repair the affected records are many
# orders of magnitude away from all three.
PGV_PLAUSIBLE_MAX = 300.0
_pgv = pd.to_numeric(M['PGV(MAX)'], errors='coerce')
_bad = _pgv > PGV_PLAUSIBLE_MAX
M['PGV_repaired'] = _pgv.where(~_bad, np.log(_pgv))
M['Flag_PGV_repaired'] = _bad.fillna(False).astype(float)
_nrep = int(M['Flag_PGV_repaired'].sum())
_runiv = int(M.loc[M.get('in_analysis_universe', pd.Series(1, index=M.index)) != 0,
                   'Flag_PGV_repaired'].sum()) if 'in_analysis_universe' in M.columns else None
if not (M['PGV_repaired'].dropna() <= PGV_PLAUSIBLE_MAX).all():
    raise SystemExit('PGV repair left a value above the plausibility threshold')
note('PGV_repaired', 'hazard', 'USGS ShakeMap, with the second exponentiation of the '
     'affected info.json records inverted', 'cm/s',
     'peak ground velocity used in the analysis: equal to PGV(MAX) wherever that value is '
     'a plausible velocity, and ln of it for the %d records above %g cm/s, which recovers '
     'the number ShakeMap published. This is the series ln_pgv is built on.'
     % (_nrep, PGV_PLAUSIBLE_MAX))
note('Flag_PGV_repaired', 'quality flag', 'derived in build_master.py', 'indicator',
     '1 for the %d events whose PGV(MAX) exceeded %g cm/s and was repaired' % (_nrep, PGV_PLAUSIBLE_MAX))


# ------------------------------------------------- derived analysis fields --
def ln(s):
    s = pd.to_numeric(s, errors='coerce')
    return np.log(s.where(s > 0))


D = {
 'ln_damage_2024usd': (ln(M['Damage_Adjusted_2024']), 'outcome', 'ln of CPI-adjusted monetary damage'),
 'ln_deaths': (ln(M['Deaths']), 'outcome', 'ln of recorded deaths'),
 'ln_deaths_total': (ln(M['Deaths_Total']), 'outcome', 'ln of total deaths including secondary causes'),
 'fatal_any': (pd.to_numeric(M['NOAA_deathsAmountOrder'], errors='coerce').notna()
               | (pd.to_numeric(M['Deaths'], errors='coerce') > 0), 'outcome',
               'extensive margin: 1 if any death record exists, blank treated as none'),
 'ln_gdp_total': (ln(M['GDP_Adjusted_2024']), 'treatment', 'ln of CPI-adjusted national GDP'),
 'ln_gdp_pc': (ln(M['GDPpc_Adjusted_2024']), 'treatment', 'ln of CPI-adjusted GDP per capita'),
 'ln_density': (ln(M['density']), 'treatment', 'ln of national population density'),
 'ln_expo_gem_adm1': (ln(M['GEM_Adm1_repl_cost_usd']), 'exposure, analysis',
                      'ln of GEM replacement value of the struck province'),
 'ln_expo_gem_r50': (ln(M['GEM_R50_repl_cost_usd']), 'exposure, analysis',
                     'ln of GEM replacement value within 50 km'),
 'ln_expo_ghsl25': (ln(M['GHSL25_volume_at_event_year']), 'exposure, analysis',
                    'ln of GHSL built volume within 25 km at the event year'),
 'ln_expo_ghsl50': (ln(M['GHSL50_volume_at_event_year']), 'exposure, analysis',
                    'ln of GHSL built volume within 50 km at the event year'),
 'ln_expo_ghsl100': (ln(M['GHSL100_volume_at_event_year']), 'exposure, analysis',
                     'ln of GHSL built volume within 100 km at the event year'),
 'ln_expo_prov': (ln(M['PROV_volume_at_event_year']), 'exposure, analysis',
                  'ln of GHSL built volume of the whole province at the event year'),
 'ln_occupants_adm1': (ln(M['GEM_Adm1_occupants']), 'exposure, analysis', 'ln of province occupants'),
 'ln_occupants_r50': (ln(M['GEM_R50_occupants']), 'exposure, analysis', 'ln of occupants within 50 km'),
 'ln_pop_mmi6': (ln(M['Pop_Exposed_MMI6plus']), 'exposure, analysis', 'ln of population at MMI >= VI'),
 'ln_depth': (np.log(pd.to_numeric(M['depth'], errors='coerce').clip(lower=1)), 'hazard, analysis', 'ln focal depth, depth floored at 1 km before the log'),
 'ln_pga': (ln(M['PGA(MAX)']), 'hazard, analysis', 'ln peak ground acceleration'),
 'ln_pgv': (ln(M['PGV_repaired']), 'hazard, analysis',
            'ln peak ground velocity, on the repaired series described above'),
 'ln_pgv_asreported': (ln(M['PGV(MAX)']), 'hazard, diagnostic',
                       'ln peak ground velocity exactly as reported, retained so that the '
                       'repair can be undone in a robustness check'),
 'ln_psa_03': (ln(M['PSA 0.3s(MAX)']), 'hazard, analysis', 'ln spectral acceleration 0.3 s'),
 'ln_psa_10': (ln(M['PSA 1.0s(MAX)']), 'hazard, analysis', 'ln spectral acceleration 1.0 s'),
 'ln_psa_30': (ln(M['PSA 3.0s(MAX)']), 'hazard, analysis', 'ln spectral acceleration 3.0 s'),
 'ln_vs30': (ln(M['Vs30_Epicentre']), 'hazard, analysis', 'ln Vs30 at the epicentre'),
 'modern_code_share_adm1': (pd.to_numeric(M['GEM_Adm1_share_bldg_CDM_CDH'], errors='coerce'),
                            'regulation, de facto', 'share of the province stock built to moderate or high code'),
 'period_5yr': ((pd.to_numeric(M['Year'], errors='coerce') // 5 * 5), 'design',
                'five-year period used for the period fixed effect'),
}
for k, (v, g, dsc) in D.items():
    M[k] = v.astype(float) if k == 'fatal_any' else v
    note(k, g, 'derived in setup.py / setup2.py', 'ln units or indicator', dsc)

# interval bounds for the ordinal outcomes
BOUNDS = {1: (1, 50), 2: (51, 100), 3: (101, 1000), 4: (1001, np.inf)}
for exact, order, pre, lbl in [('Deaths', 'NOAA_deathsAmountOrder', 'deaths', 'deaths'),
                               ('NOAA_housesDestroyed', 'NOAA_housesDestroyedAmountOrder', 'houses', 'houses destroyed'),
                               ('NOAA_injuries', 'NOAA_injuriesAmountOrder', 'injuries', 'injuries')]:
    lo, hi = [], []
    for e, o in zip(pd.to_numeric(M[exact], errors='coerce'), pd.to_numeric(M[order], errors='coerce')):
        if np.isfinite(e) and e > 0:
            lo.append(np.log(e)); hi.append(np.log(e))
        elif np.isfinite(o) and int(o) in BOUNDS:
            a, b = BOUNDS[int(o)]
            lo.append(np.log(a)); hi.append(np.log(b) if np.isfinite(b) else np.inf)
        else:
            lo.append(np.nan); hi.append(np.nan)
    M[pre + '_lo'], M[pre + '_hi'] = lo, hi
    for sfx, w in (('_lo', 'lower'), ('_hi', 'upper')):
        note(pre + sfx, 'interval-regression bounds', 'derived', 'ln count',
             '%s bound in logs for %s; equal to the point value when exactly reported, '
             'and the class bounds when only an ordinal class exists' % (w, lbl))

M['in_analysis_universe'] = ((pd.to_numeric(M['Magnitude'], errors='coerce') >= 4.9)
                             & ~M['Flag_tsunami_dominated'].astype(str).str.lower()
                             .isin(['true', '1', '1.0', 'yes'])).astype(int)
note('in_analysis_universe', 'design', 'derived', 'indicator',
     '1 for the 1,513 events that pass the two pre-specified filters: Mw >= 4.9 and not '
     'tsunami-dominated. Every result in the papers is estimated on this subset.')

# ------------------------------------------------------------------ write ---
MASTER = os.path.join(OUT, 'EQ_MASTER_DATASET_v1.csv')
M.to_csv(MASTER, index=False)
DD = pd.DataFrame(DICT)
DD = DD[~DD.column.duplicated(keep='first')]
cov = {c: int(M[c].notna().sum()) for c in M.columns}
DD['non_null'] = DD.column.map(cov)
DD['coverage_pct'] = (100 * DD['non_null'] / len(M)).round(1)
DD = DD[['column', 'group', 'source', 'unit', 'non_null', 'coverage_pct', 'description']]
DICT_PATH = os.path.join(OUT, 'EQ_MASTER_DATASET_v1_DICTIONARY.csv')
DD.to_csv(DICT_PATH, index=False)

h = hashlib.sha256(open(MASTER, 'rb').read()).hexdigest()
print('\nEQ_MASTER_DATASET_v1.csv  %d rows x %d columns  (%.1f MB)'
      % (M.shape[0], M.shape[1], os.path.getsize(MASTER) / 1e6))
print('analysis universe (Mw >= 4.9, not tsunami-dominated): %d' % M.in_analysis_universe.sum())
print('dictionary rows: %d   (columns documented: %d of %d)' % (len(DD), len(DD), M.shape[1]))
print('sha256: %s' % h)
print('\ncolumns by group:')
print(DD.groupby('group').size().sort_values(ascending=False).to_string())
