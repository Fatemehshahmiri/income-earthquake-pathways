Repository: https://github.com/Fatemehshahmiri/income-earthquake-pathways

Replication package for
"Quantity and required quality of the built environment: opposing pathways between
national income and earthquake losses" (submitted to Natural Hazards)

data/        the analysis dataset and how it was built
             02_final/EQ_MASTER_DATASET_v1.csv   1,699 events x 271 variables (also .xlsx),
                                                 with its dictionary
             01_initial/                         the file the build started from
             03_intermediate_extracts/           NOAA casualty fields, GHSL built-up volume at
                                                 25/50/100 km, province matching, BQCI, code table
             code/build_master.py                the build
             README.txt                          what each file holds

analysis/    the specification, the design-class table, the analysis code and every
             results file cited in the paper and its supplement
             SPEC_v5.md                          the specification, frozen before the reported
                                                 version was estimated
             GEM_NOMINAL_CODE_TABLE_FINAL.csv    the design-class table used in every estimate
             code/, out/, out_legacy/results/    scripts and their outputs (see analysis/README.txt)
             out/errata/                         note-only corrections to the code table and the
                                                 data dictionary; these supersede the notes and
                                                 dictionary in data/02_final, and change no value
                                                 used in any estimate

Note on one inherited column. The dataset keeps GEM_Class, a four-tier code variable carried
over unchanged from the file the build started from (data/01_initial). It is NOT the design
class used in the paper (Nom_tier, from GEM_NOMINAL_CODE_TABLE_FINAL.csv), it is read by no
analysis script, and it agrees with Nom_tier on 398 of the 866 records that carry both. It is
kept so that the initial and final files differ only by added columns.

To reproduce:   cd analysis/code
                export EQ_DATA=../../data/02_final/EQ_MASTER_DATASET_v1.csv
                then run the scripts listed in analysis/README.txt.
Python 3.10 or later with numpy, pandas, scipy, statsmodels, scikit-learn and matplotlib
(GeoPandas for Fig. 1, which also needs the Natural Earth 1:110m countries and the
PB2002 plate boundaries in EQ_LAYERS).
