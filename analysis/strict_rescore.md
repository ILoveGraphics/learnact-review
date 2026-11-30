# Official-parser re-scoring of our outputs

Official code: `analysis/orig_code/HEAD/utils/offline_infer_utils.py` (commit 5ad6c32). `clean_response` extracts the first action matching `CLICK\[\d+,\d+\]|SWIPE\[\w+\]|...`; `parse_action` matches `CLICK\[(\d+),(\d+)\]`. A click written with a space or a decimal matches neither, so `parse_action` returns the raw string as the action type and `is_action_match` returns (False, False): the step counts as wrong in both Full and Type accuracy. Multi-line responses are reduced to their first action by both pipelines, so they are unaffected.

| model | k | steps | unparseable by official code | of which correct under our parser | Type ours → official | Full ours → official |
|---|---|---|---|---|---|---|
| 4B | 0 | 3469 | 918 | 683 | 89.5 → 64.9 | 68.4 → 48.7 |
| 4B | 1 | 3469 | 456 | 354 | 89.2 → 77.1 | 75.0 → 64.8 |
| 4B | 2 | 3469 | 413 | 333 | 89.8 → 78.9 | 76.0 → 66.4 |
| 4B | 3 | 3469 | 370 | 300 | 90.0 → 80.2 | 76.4 → 67.7 |
| 8B | 0 | 3469 | 507 | 410 | 86.3 → 72.3 | 67.6 → 55.8 |
| 8B | 1 | 3469 | 265 | 217 | 91.8 → 84.4 | 80.0 → 73.8 |

Unparseable predictions by first characters: `CLICK` 2898, `TYPE[` 17, `PRESS` 13, `PRESs` 1

## Gain over k=0 (points, 95% episode-bootstrap CI)

| model | k | steps | our parser | official parser |
|---|---|---|---|---|
| 4B | 1 | all | +6.6 [+5.4, +7.8] | +16.1 [+14.6, +17.6] |
| 4B | 1 | launch | +27.4 [+24.7, +30.1] | +32.3 [+29.2, +35.4] |
| 4B | 1 | in-app | +1.2 [-0.0, +2.5] | +11.9 [+10.3, +13.6] |
| 4B | 2 | all | +7.6 [+6.4, +8.7] | +17.6 [+16.2, +19.1] |
| 4B | 2 | launch | +29.8 [+27.2, +32.3] | +33.6 [+30.7, +36.4] |
| 4B | 2 | in-app | +1.8 [+0.6, +3.1] | +13.6 [+12.0, +15.2] |
| 4B | 3 | all | +7.9 [+6.6, +9.2] | +19.0 [+17.4, +20.6] |
| 4B | 3 | launch | +30.2 [+27.7, +32.7] | +37.0 [+33.8, +40.1] |
| 4B | 3 | in-app | +2.2 [+0.8, +3.6] | +14.3 [+12.6, +16.1] |
| 8B | 1 | all | +12.4 [+11.2, +13.7] | +18.0 [+16.4, +19.6] |
| 8B | 1 | launch | +48.4 [+46.5, +50.2] | +65.0 [+62.3, +67.9] |
| 8B | 1 | in-app | +3.2 [+2.0, +4.3] | +5.9 [+4.5, +7.2] |
