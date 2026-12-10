v5 analysis package (updated 2026-11-16)

SPEC_v5.md                    the specification, frozen 2026-11-12 before any v5 estimate was run
GEM_NOMINAL_CODE_TABLE_FINAL.csv  the frozen design-class table used in every estimate

Code (all scripts read EQ_DATA; from analysis/code: EQ_DATA=../../data/02_final/EQ_MASTER_DATASET_v1.csv)
code/EARTHQUAKE_ANALYSIS.py, CAUSAL_METHODS.py, ROBUSTNESS_EXTRA.py
                              stages of the earlier version; EARTHQUAKE_ANALYSIS.py has one change: the
                              power screen skips a candidate that is the treatment or a control
code/V5_LEGACY_STAGES.py      sets the v5 treatment (ln GDP per head) and controls (adds ln population);
                              run on its own it keeps HC3 errors and writes out_legacy_hc3_unused/, which nothing cites
code/V5_LEGACY_CLUSTERED.py   runs every earlier-version stage under V5_LEGACY_STAGES, replacing each HC3 fit
                              with errors clustered on country (SPEC D2) and suppressing the earlier version's
                              explanatory prose; writes out_legacy/results/ (numbers only; about 5 min).
                              Stage 14 stops after the damage decomposition, because its event-study part
                              needs the earlier adoption rule; what it completes is 14_second_outcome_partial.txt
code/V5_PIPELINE.py           edges, capacity confounders, Cinelli-Hazlett multiples, stacked event study
                              (wild bootstrap, breakdown values, linear pre-trend, randomisation inference,
                              robustness list), mechanism and specification checks -> out/V5_REPORT.txt (15 min)
code/V5_ALT_CODING.py         coding sensitivity runs -> out/V5_ALT_CODING.txt
code/V5_FINAL_CHECKS.py       country jackknife, within-country edges, stack audit, income nonlinearity
code/V5_REFEREE_CHECKS.py     integrity, flexible hazard controls, period split, total deaths, wild bootstrap
                              for the four edges, double machine learning at five seeds
code/V5_MANUSCRIPT_EXTRAS.py  counts and damage-sample edges quoted in the manuscript
code/V5_HAZARD_ALT.py      PGA, SA(0.3 s) and SA(1.0 s) in place of SA(3.0 s); Mw >= 7.5 pathways -> out/V5_HAZARD_ALT.txt
code/V5_ESM_EXTRAS.py         total-GDP decomposition, PGV-repair plausibility, the 39 protocol rows
code/V5_ERRATA.py             note-only corrections to the code table and dictionary, with a check that no
                              estimation column changes, and the re-coding of three US events -> out/errata/
code/V5_STYLE.py, V5_FIG_STUDY_AREA.py, V5_FIGURES.py
                              Figs. 1-5 (PNG 600 dpi, PDF, EPS) -> out/figures/. Fig. 1 needs Natural Earth
                              1:110m countries and the PB2002 plate boundaries (Bird 2003) in EQ_LAYERS

Outputs
out/V5_*.txt                  one file per script above
out/errata/                   ERRATA.md, corrected code-table notes, corrected dictionary and variables list
out_legacy/results/           earlier-version stages under v5 (see V5_LEGACY_CLUSTERED.py)
out/figures/                  manuscript figures

The supplement (Online Resource 1) names, under each table, the file that holds its numbers.

Note on stage S1 (ROBUSTNESS_EXTRA.py). The recording equation listed national population
twice, once as POP and once inside the hazard controls. With some numerical libraries the
Logit fit then stops on a singular matrix. The duplicated ln_pop is now dropped. A duplicated
column only splits one coefficient in two, so the fitted probabilities, the weights and every
number in S1_selection_on_recording.txt are unchanged.

Note on V5_REFEREE_CHECKS.txt, section E4 (double machine learning). The random-forest and
gradient-boosting estimates depend on the numerical environment. out/V5_REFEREE_CHECKS.txt is
the output on which the paper and the supplement are based. A re-run on another machine
(Python 3.14, numpy 2.5.5, pandas 3.1.2, statsmodels 0.15.0, scikit-learn 1.10.0 and 1.9.1)
reproduced every other line of the file exactly; the E4 estimates differed by at most 0.003
in b2 and 0.001 in p, and no conclusion changes. That output is kept as
out/V5_REFEREE_CHECKS_rerun.txt.

out_legacy/results/12_functional_form.txt was re-run on another machine; its tree-based columns 
differ from Table S7 of the supplement in the third decimal (for example exposure pathway 
+0.114 and +0.111 against +0.115 and +0.110), for the reason given above.
