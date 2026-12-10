THE DATASET, FROM THE FILE WE STARTED WITH TO THE FILE THE ANALYSIS READS
Quantity and required quality of the built environment: opposing pathways between
national income and earthquake losses


THE TWO FILES

  01_initial/HC_SCM_expanded_dataset.csv        1,699 rows x 100 columns
      The file this project began from. One row per earthquake, keyed on NOAA_id,
      covering 1980 to 2024. It already carries the event identity, the shaking,
      the loss record, the national economy and governance series, and the GEM
      exposure aggregates. It does NOT carry epicentral built-up volume, the
      dated seismic code table, the re-extracted NOAA casualty fields, or any of
      the analysis-ready transformations.

  02_final/EQ_MASTER_DATASET_v1.csv             1,699 rows x 271 columns
      The file every stage of the analysis reads. Same 1,699 rows, same keys; the
      build adds 171 columns and changes no row. Also supplied as .xlsx for
      reading, and with a machine-readable dictionary that records, for every one
      of the 271 columns, its group, its source, its unit, its coverage and a
      one-line description.

  The two differ only by those 171 added columns. Nothing was dropped, recoded or
  reordered, so a reader can diff them column by column.


WHAT IS IN EACH, BY SOURCE

  The initial file, 100 columns:
      18  hazard .......................... USGS ShakeMap / ComCat / NOAA
      15  quality flags, sample membership . dataset build pipeline
      11  economy ......................... World Bank WDI / IMF CPI
       9  event identity .................. NOAA NCEI / USGS ComCat
       9  location ........................ NOAA NCEI / USGS / GAUL
       9  exposure, GEM admin-1 ........... GEM Global Exposure Model
       8  loss ............................ NOAA NCEI
       6  exposure, GEM national .......... GEM Global Exposure Model
       5  population exposed .............. USGS PAGER
       4  exposure, GEM 50 km ............. GEM Global Exposure Model
       4  governance ...................... World Bank WGI / V-Dem
       2  seismic code, GEM taxonomy ...... GEM regulatory taxonomy

  The 171 columns the build adds:
      66  exposure, GHSL 25 / 50 / 100 km discs  JRC GHS-BUILT-V/S R2023A via
                                                 Google Earth Engine, 11 epochs
                                                 1975-2025, plus 6 derived
      24  exposure, province panel ........ the same GHSL product read over FAO
                                            GAUL admin-1 polygons
      26  casualties and destruction ...... NOAA NCEI API, re-extracted rather
                                            than taken from a derived file
       8  seismic regulation, de jure ..... the frozen country x year code table
                                            (GEM, Crowley et al. 2021, and
                                            primary national sources)
       6  interval-regression bounds ...... derived from NOAA's documented damage
                                            class boundaries, deflated to 2024
       4  province identification ......... FAO GAUL via Google Earth Engine
       2  enforcement ..................... World Bank Doing Business (the Bank
                                            discontinued it in 2021; used only in
                                            the confounder battery and the
                                            mediator screen)
       1  hazard, repaired ................ USGS ShakeMap peak ground velocity,
                                            with the double exponentiation of 64
                                            records inverted
      34  analysis-ready transformations .. derived: the treatment, the outcome,
                                            the two mediators, the four shaking
                                            controls and the design variables, in
                                            the logs and scales the model uses

  VARIABLES_initial.txt, VARIABLES_final.txt and VARIABLES_added_by_the_build.txt
  list every column individually with its unit, its coverage and what it is.


HOW THE SECOND FILE IS MADE FROM THE FIRST

      code/build_master.py

  It reads the initial file plus the extracts in 03_intermediate_extracts and
  writes the final file and its dictionary. Paths are taken from the AUD_DIR,
  OUT_DIR, REF_DIR and BASE_CSV environment variables, so a replicator can build
  into a scratch directory and diff the result against the deposited file without
  overwriting it.

  The extracts are the pieces that had to be fetched or compiled outside the
  builder: the three GHSL discs and the province panel from Google Earth Engine,
  the event-to-province crosswalk from FAO GAUL, the re-extracted NOAA casualty
  fields, the Building Quality Control Index, and the frozen seismic code table.


FROM THE FINAL FILE TO THE SAMPLES THE PAPER REPORTS

      1,699 rows in the file
      1,513 events in 107 countries   in_analysis_universe == 1
        682 events in  56 countries   the mortality sample: every covariate and a
                                      recorded death count
      1,274 events in  61 countries   the damage sample: the same covariates with
                                      the ordinal damage class, which is recorded
                                      for every event

  The mortality sample is nested inside the damage sample, which is why Sect. 8
  can treat damage as a second outcome on a larger and less selected set of
  events rather than as a different study.


THE SOURCES, IN FULL
  NOAA NCEI Global Significant Earthquake Database (doi:10.7289/V5TD9V7K),
  re-extracted from the NCEI API; USGS ANSS ComCat event records with ShakeMap
  and PAGER products; the JRC Global Human Settlement Layer GHS-BUILT-V and
  GHS-BUILT-S R2023A, read through Google Earth Engine; the GEM Global Exposure
  Model and GEM's national seismic regulation documentation; World Bank World
  Development Indicators, Worldwide Governance Indicators and Doing Business; the
  IMF consumer price index; V-Dem; FAO GAUL administrative boundaries; and, for
  the seismic code table, Crowley et al. (2021) together with primary national
  code texts and the IAEE/IISEE World List.

  Two vintage notes. The ShakeMap and ComCat values are a snapshot taken during
  the build; both are revised over time, so the deposited file rather than a
  fresh retrieval is what the results replicate from. Each event carries a flag
  recording which ShakeMap product its ground-motion values came from.
