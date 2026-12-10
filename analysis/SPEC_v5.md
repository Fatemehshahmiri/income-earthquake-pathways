# Specification v5 — frozen 2026-11-12, before any v5 estimate was computed

Written after the adversarial audit of v4 and before running the v5 pipeline.
Every choice below is fixed; results are reported whatever they show.

## D1 Treatment
Primary: T = ln GDP per capita (constant 2024 USD), with ln national population as a
control. This is the income measure of the literature engaged (Kahn 2005).
In the data ln_gdp_total = ln_gdp_pc + ln_pop + ln(10^6) (sd of the gap 0.013), so this is
identical to the v4 "per-head footing". Total GDP without population is reported as secondary.

## D2 Covariates and inference
X = Mw, ln depth, ln PGV, ln PSA(3 s), ln population — fixed.
Inference on every edge: standard errors clustered on country (CR1, t with G-1 df).
Pathways: country bootstrap, 2,000 draws, seed 42.

## D3 Confounding of b2 (design class -> deaths)
Pre-specified national-capacity confounders: ln density, urban share, V-Dem political
corruption (full coverage); plus the four WGI measures on the subsample where observed.
Excluded as a descendant of the design class (bad control): ductile/modern stock share.
BQCI reported with and without. Cinelli–Hazlett benchmarks: the capacity covariates, with
the multiple k of the strongest one that would make b2 insignificant and zero.

## D4 Timing: stacked event study with clean controls (Cengiz et al. 2019 design)
- Treatment events: every increase in the frozen code table (GEM_Index above the previous
  row) dated by Year_From, 1965–2019, in a country of the estimation sample.
- Window per increase a: years a-20 .. a+20. Treated country's events are truncated at the
  previous and next increase (no other increase inside its own window).
- Clean controls: sample countries with no increase anywhere in a-20 .. a+20.
- Bins: [-20,-16], [-15,-6], reference [-5,-1], [0,5], [6,15], [16,20].
- Y on bins x treated + T + M1 + X, with stack x country and stack x 5-year-period effects;
  clustered on country; restricted wild cluster bootstrap (Rademacher, 9,999) for the
  joint pre and joint post tests.
- Pre-trend pricing: relative-magnitudes breakdown value (plug-in, held at the estimate),
  and a linear pre-trend extrapolation (slope fitted on pre-period treated events, removed
  from all treated events, model re-estimated).
- Robustness (fixed list): annual-year x stack effects; window ±15; drop countries whose
  tiers are mapped_by_definition; drop medium-confidence increases; drop IDN, CHN, IRN.

## D5 Sample frame
NOAA catalogue retained; its outcome-dependent inclusion rule stated. Added check:
decomposition and b2 on Mw >= 7.5 (inclusion independent of consequences).

## Rebuilt inside the pipeline (no second source of numbers)
Post-code share mechanism test; ShakeMap MMI VI/VII population footprint; sequential
mediator ordering; double machine learning; night-time (local 22:00–06:00) control.
