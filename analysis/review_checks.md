# Review checks (Qwen3-VL-4B / 8B q8_0, LearnGUI-Offline test split)

## C1. Quadrant gains split into launch and in-app steps

Gain over k=0 in points (95% episode-bootstrap CI); q = queries, n = steps.

| model, k | quadrant | q | all (n) | launch (n) | in-app (n) |
|---|---|---|---|---|---|
| 4B, k=1 | UISH·ActSH | 37 | +7.0 [+4.2, +10.2] (528) | +28.2 [+20.9, +35.4] (103) | +1.9 [-0.9, +5.0] (425) |
| 4B, k=1 | UISH·ActSL | 49 | +4.6 [+2.0, +7.4] (657) | +19.0 [+14.0, +24.2] (153) | +0.2 [-2.5, +3.1] (504) |
| 4B, k=1 | UISL·ActSH | 56 | +6.0 [+4.1, +8.0] (896) | +29.1 [+24.3, +33.8] (148) | +1.5 [-0.7, +3.8] (748) |
| 4B, k=1 | UISL·ActSL | 109 | +7.7 [+5.9, +9.6] (1388) | +30.5 [+26.4, +34.8] (305) | +1.3 [-0.8, +3.3] (1083) |
| 4B, k=3 | UISH·ActSH | 10 | +16.8 [+10.8, +23.2] (101) | +37.9 [+34.5, +42.9] (29) | +8.3 [+2.1, +15.3] (72) |
| 4B, k=3 | UISH·ActSL | 36 | +6.5 [+4.0, +9.2] (386) | +14.3 [+8.6, +20.6] (133) | +2.4 [-1.3, +6.6] (253) |
| 4B, k=3 | UISL·ActSH | 49 | +10.2 [+7.3, +13.3] (778) | +34.9 [+31.1, +38.7] (129) | +5.2 [+1.9, +9.0] (649) |
| 4B, k=3 | UISL·ActSL | 156 | +7.0 [+5.6, +8.6] (2204) | +33.3 [+30.0, +36.4] (418) | +0.8 [-0.7, +2.4] (1786) |
| 8B, k=1 | UISH·ActSH | 37 | +12.7 [+9.3, +16.4] (528) | +47.6 [+41.1, +54.0] (103) | +4.2 [+1.0, +7.5] (425) |
| 8B, k=1 | UISH·ActSL | 49 | +14.0 [+11.4, +17.0] (657) | +49.7 [+46.2, +52.9] (153) | +3.2 [+0.2, +6.1] (504) |
| 8B, k=1 | UISL·ActSH | 56 | +10.0 [+8.2, +12.0] (896) | +44.6 [+41.1, +48.6] (148) | +3.2 [+1.1, +5.3] (748) |
| 8B, k=1 | UISL·ActSL | 109 | +13.0 [+11.1, +15.2] (1388) | +49.8 [+46.9, +52.6] (305) | +2.7 [+0.9, +4.6] (1083) |

- permutation (4B k=3, all steps): UISH·ActSH (10 queries) gain +16.8 vs random query sets mean +8.1; one-sided p = 0.0084
- permutation (4B k=3, all steps): UISL·ActSH (49 queries) gain +10.2 vs random query sets mean +8.0; one-sided p = 0.0495
- permutation (4B k=3, in-app steps): UISH·ActSH (10 queries) gain +8.3 vs random query sets mean +2.3; one-sided p = 0.0599
- permutation (4B k=3, in-app steps): UISL·ActSH (49 queries) gain +5.2 vs random query sets mean +2.2; one-sided p = 0.0223

k=3 UISH·ActSH queries (4B): per-query gain, demo similarity, identical instruction to any of its 3 demos

| query | app | steps | launch gain | in-app gain | avg MiniLM sim | max sim | identical goal | k=1 quadrant |
|---|---|---|---|---|---|---|---|---|
| 22bc16f2 | citymapper | 12 | +50.0 | +0.0 | 0.854 | 0.928 | 0/3 | UISH·ActSH |
| 25b6aed4 | shein | 7 | +33.3 | +25.0 | 0.772 | 0.782 | 0/3 | UISH·ActSH |
| 3abcb5dc | shein | 7 | +33.3 | +25.0 | 0.899 | 0.967 | 0/3 | UISH·ActSH |
| 49353087 | nbc news | 12 | +33.3 | +11.1 | 0.827 | 0.870 | 0/3 | UISH·ActSH |
| 6b56ebad | citymapper | 11 | +50.0 | +11.1 | 0.823 | 0.871 | 0/3 | UISH·ActSH |
| 6e8005f7 | shein | 7 | +33.3 | +0.0 | 0.910 | 0.982 | 0/3 | UISH·ActSH |
| 89d20710 | gmail | 10 | +33.3 | +14.3 | 0.802 | 0.822 | 0/3 | UISH·ActSH |
| ac1afd27 | shein | 8 | +50.0 | +25.0 | 0.905 | 0.982 | 0/3 | UISH·ActSH |
| b8e3d9b7 | microsoft to do | 14 | +33.3 | -9.1 | 0.763 | 0.774 | 0/3 | UISH·ActSL |
| f6f42a95 | nbc news | 13 | +33.3 | +10.0 | 0.845 | 0.882 | 0/3 | UISL·ActSH |

## C2. Launch-removed ablation on one common subset of the 458 pre-icon swipes

Subset: swipes where neither k=0, original 1-shot nor launch-removed predicts PRESS_HOME.

| model | n | k=0 | original | launch removed | share of original gain that needs the launch steps |
|---|---|---|---|---|---|
| 4B (all 458) | 458 | 50.9 | 93.0 | 45.6 | 112% |
| 4B (subset) | 419 | 55.1 | 92.4 | 49.9 | 114% |
  - 4B subset share CI: [103%, 126%]
| 8B (all 458) | 458 | 23.8 | 98.5 | 33.4 | 87% |
| 8B (subset) | 277 | 38.6 | 97.5 | 45.5 | 88% |
  - 8B subset share CI: [83%, 93%]
- 4B: PRESS_HOME predictions on the 458 swipes: k=0 1, original 0, launch removed 39
- 8B: PRESS_HOME predictions on the 458 swipes: k=0 165, original 0, launch removed 124

## C3. Queries whose 1-shot demonstration has the identical instruction

- queries with an identical-instruction 1-shot demo: 2/251 (sim ≥0.95: 15, ≥0.9: 38)
  - youtube music: "Open Youtube Music. Open "Settings". Change the quality of the music video to 360p." (sim 1.000)
  - youtube music: "Open Youtube Music. Open "Settings". Change the quality of the music video to 360p." (sim 1.000)

| model | steps | gain, all queries | gain, identical-instruction queries | gain without them | share of total gain points |
|---|---|---|---|---|---|
| 4B | all | +6.6 [+5.4, +7.8] | +11.1 [+11.1, +11.1] (18 steps) | +6.5 [+5.4, +7.7] | 1% |
| 4B | in-app | +1.2 [-0.0, +2.5] | +20.0 [+20.0, +20.0] (10 steps) | +1.2 [-0.1, +2.5] | 6% |
| 8B | all | +12.4 [+11.2, +13.7] | +33.3 [+33.3, +33.3] (18 steps) | +12.3 [+11.1, +13.5] | 1% |
| 8B | in-app | +3.2 [+2.0, +4.3] | +20.0 [+20.0, +20.0] (10 steps) | +3.1 [+1.9, +4.3] | 2% |

## C4. Outputs that only the relaxed parser accepts

> **Superseded (2026-11-30):** C4 below approximates the official parser with a regex and counts multi-line responses as wrong. The authoritative numbers come from re-scoring with the official code itself: see `strict_rescore.py` / `strict_rescore.md` (8B: k=0 55.8, k=1 73.8, gain +18.0; 4B unchanged).

Strict = the released parser's format: coordinates as integers with no spaces (`CLICK[x,y]`), one action per response. Under the strict parser such outputs would be unparseable and scored wrong. Failed API calls are not recorded in the outputs (the patched script leaves them unrecorded and retries on rerun), so their number cannot be recovered from the results.

| model | k | steps | coordinate with space/decimal | multi-line | of which scored correct | Full (relaxed) | Full (strict) |
|---|---|---|---|---|---|---|---|
| 4B | 0 | 3469 | 905 | 2 | 685 | 68.4 | 48.7 |
| 4B | 1 | 3469 | 450 | 1 | 354 | 75.0 | 64.8 |
| 4B | 2 | 3469 | 410 | 1 | 333 | 76.0 | 66.4 |
| 4B | 3 | 3469 | 366 | 1 | 300 | 76.4 | 67.7 |
| 8B | 0 | 3469 | 504 | 25 | 429 | 67.6 | 55.3 |
| 8B | 1 | 3469 | 263 | 9 | 221 | 80.0 | 73.7 |
- 4B: 1-shot gain relaxed +6.6, strict +16.1
  - launch: malformed k=0 254, k=1 230 (of 709); relaxed 68.1→95.5 (+27.4), strict 32.9→65.2 (+32.3)
  - in-app: malformed k=0 653, k=1 221 (of 2760); relaxed 68.5→69.7 (+1.2), strict 52.8→64.7 (+12.0)
- 8B: 1-shot gain relaxed +12.4, strict +18.4
  - launch: malformed k=0 253, k=1 133 (of 709); relaxed 50.6→99.0 (+48.4), strict 15.5→80.5 (+65.0)
  - in-app: malformed k=0 275, k=1 139 (of 2760); relaxed 72.0→75.1 (+3.2), strict 65.5→71.9 (+6.4)

## C5. Directions of the 458 pre-icon swipes

- ground truth: SWIPE[UP] 252, SWIPE[LEFT] 205, SWIPE[RIGHT] 1
- 4B k=1 accuracy by direction: SWIPE[UP] 99.2 (n=252), SWIPE[LEFT] 85.9 (n=205), SWIPE[RIGHT] 0.0 (n=1)
- 8B k=1 accuracy by direction: SWIPE[UP] 98.8 (n=252), SWIPE[LEFT] 98.5 (n=205), SWIPE[RIGHT] 0.0 (n=1)
