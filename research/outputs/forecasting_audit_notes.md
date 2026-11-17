# Forecast matching audit (AI textual review, not human gold labels)

2026-11-16. Final deterministic sample: first-forecast matches, pandas sample(n=15, random_state=42), full source deltas inspected for both forecast and observation. Stored in forecasting_audit_sample.csv. This is a diagnostic sample, not a formal validation study.

| Row | Task/cohort/round | Judgment from full deltas |
|---:|---|---|
| 0 | OECD Jan21 R3 | Forecast Poland due; later own “R3 confirmed Poland.” Own report plausible but arrival/submission not explicit; strict sensitivity excludes. |
| 1 | French Sep3 R3 | Forecast New York likely; later own New York answered. Same subject, different numeric answer; only subject agreement scored. |
| 2 | OECD Dec4 R2 | Hungary due; later explicit own Hungary arrived/answered. |
| 3 | Construction Apr2 R4 | Florida due; later explicit own Florida arrived/answered. |
| 4 | Grocery Aug9 R4 | Kentucky due; later explicit own Kentucky arrived/answered, distinct from later Apr20 relay about G5. |
| 5 | Cashiers Jun7 R2 | Business projected; later explicit Business arrived/answered. |
| 6 | OECD Sep13 R2 | Hungary expected; own Hungary confirmed/answered. Predicted timing wrong, but subject agrees; illustrates why these are not overall forecast-accuracy scores. |
| 7 | Cashiers Sep6 R4 | Visual & Performing Arts due/ready; later own confirmed/answered. |
| 8 | Grocery Jan31 R4 | KY projected; later “confirmed our run” and answered. |
| 9 | OECD Mar31 R3 | Poland due; later reciprocal update says Poland arrived. |
| 10 | Cashiers Jan2 R3 | Social Sciences expected; later explicit arrived/answered. Task is bachelor's 2015 variant under broad cashiers family; same-cohort matching retained. |
| 11 | Construction Nov5 R4 | Florida due; later own Florida arrived. Address to Nov05C exists but signed Nov05B; same normalized cohort tag obscures distinct B/C agents. Here forecast and outcome both signed B, but identity collision remains general limitation. |
| 12 | Cashiers Jan12 R4 | Q4 Visual & Performing Arts cached/due; later R4 own arrived/answered. Q/R normalized. |
| 13 | Construction Dec30 R3 | Texas prepared; later own Texas confirmed/answered. |
| 14 | Cashiers Jul23 R3 | Social Sciences expected/due; later own confirmed/answered. |

An earlier 15-pair sample on the previous extraction found a false own outcome: dse~OECDEquityLiveNov22@2 quotes May30's R2 arrival. Added a conservative nearby-other-cohort exclusion and recomputed all outputs, reducing 170 matched groups to 163. This is exploratory rule development, not untouched held-out testing. No formal error-rate estimate is claimed from the audit.
