# Errata to the deposited code table and data dictionary (v5)

Written after the v5 estimates. No class, date or other value used in estimation is changed;
`V5_ERRATA.py` asserts that every column of the code table except `Note` is identical to the frozen
file, and writes its log to `out/V5_ERRATA.txt`.

## Code table (`GEM_NOMINAL_CODE_TABLE_FINAL_notes_corrected.csv`, Note column only)

| Row | Was | Now | Why |
|---|---|---|---|
| CHN 1989–2000 | "coded CDM (conservative, rule R5)" | coded CDM as the documented minimum, flagged ALT_HIGHER (rule R7) | R5 is NEEDS_DECISION; the row is a lower-bound row under R7 and carries the R7 flag |
| USA 1976–2100 | "event-level zone overrides in NOMINAL_EVENT_OVERRIDES.csv" | zone-4 class applied to every US event; no overrides exist | the overrides file was never built and no script reads it; all 86 US records from 1976 carry class 4 |
| PRI 1976–2100 | "UBC-97 zone 3 (verify)" | verified: UBC-97 zone 3, Moderate-Code under HAZUS-MH Table 5.20 | Lopez et al. and Martinez-Cruzado et al. (design PGA 0.30 g, main island); HAZUS-MH Table 5.20 as reproduced in USGS ShakeCast v3, Appendix D |
| ECU 1900, 1951, 1977 | "GEM table lists year 2001 … verify" | cleared | the note concerns the 2001 row only |
| ECU 2001–2100 | "… verify" | kept as GEM gives it (R6); 2005 is a sensitivity run | R6 forbids overriding a GEM row |
| SLV 1997–2100 | NEEDS_DECISION note copied from the row before | moderate class as GEM gives it; the note concerns the row before 1997 | only SLV 1900–1996 is undecided |

## Data dictionary (`EQ_MASTER_DATASET_v1_DICTIONARY_corrected.csv`)

| Column | Was | Now |
|---|---|---|
| PGV_repaired (source) | 64 info-route records | 66 records |
| Flag_PGV_repaired | 64 events | 66 records: 64 in the analysis universe, 26 in the mortality sample |
| GEM_Class | "as supplied in HC_SCM_expanded_dataset.csv" | adds: not the class used in the analysis (Nom_tier) and not read by any script; agrees with Nom_tier on 398 of 866 records |

The same 64 appears twice in `02_final/VARIABLES_added_by_the_build.txt`; `VARIABLES_added_by_the_build_corrected.txt` reads 66.

## Coding issue found, reported as a sensitivity run

Every US event from 1976 takes the zone-4 (high) class. Three US mortality events lie outside California
(Idaho 1983, Oregon 1993, Washington 2001). Coding them one or two classes lower moves b2 from −0.448 to
−0.432 or −0.411 and the regulation pathway from −0.172 to −0.163 or −0.152 (Table S6 of the supplement).
