# Frozen Spark comparison

Seed 907, 60 distinct synthetic fixtures, five measured sweeps. Warm-up excluded.
The counts below refer to repeated cases. Alternate spellings still count as misses.
These are host probes. They cannot establish keyboard quality on new text.

## Commit mismatches

Each cell counts occurrences of the shown output out of five. Zero means that
particular miss was absent. The native suite failures are tracked separately.

| Group | Raw | Expected | Observed | lex | v1-q4_k_m | v1-q8_0 | v2-q4_k_m | v2-q8_0 | v2-f16 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| en | thre | there | the | 5 | 5 | 5 | 5 | 5 | 5 |
| en | clod | cold | clod | 5 | 0 | 0 | 0 | 0 | 0 |
| fr | garee | gare | garée | 5 | 0 | 0 | 0 | 0 | 0 |
| mix | emial | email | e-mail | 5 | 0 | 0 | 5 | 0 | 5 |
| mix | desgin | design | destin | 5 | 0 | 0 | 0 | 0 | 0 |
| mix | marche | marché | marche | 5 | 5 | 5 | 5 | 5 | 5 |
| mix | pausse | pause | passé | 5 | 0 | 0 | 0 | 0 | 0 |
| mix | weekend | weekend | week-end | 5 | 5 | 5 | 5 | 5 | 5 |
| mix | servre | server | serre | 0 | 5 | 0 | 0 | 0 | 0 |
| mix | résmué | résumé | resume | 5 | 5 | 5 | 5 | 5 | 5 |

## V1 Q8 compared with V2 Q8

Committed strings changed on 0/300 calls. Ordered suggestion lists
differed on 158/300 calls, including 40 changes in order alone.

Next-word lists differed on 295/300 calls. Top-three membership for
the expected word changed on the following targets. Counts are out of five.

- V2 gained help (5), matin (5), message (5), thé (5), vacances (5), week (5).
- V2 lost content (5), froid (5), sea (5).
