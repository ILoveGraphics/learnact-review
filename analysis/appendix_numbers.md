# Appendix numbers (Qwen3-VL-4B / 8B, q8_0, LearnGUI-Offline test split)

## B1. Overall accuracy (Type / Full; step-avg and app-avg)

| model | k | n | Type step-avg | Full step-avg | Full app-avg |
|---|---|---|---|---|---|
| 4B | 0 | 3469 | 89.5 | 68.4 | 68.8 |
| 4B | 1 | 3469 | 89.2 | 75.0 | 77.3 |
| 4B | 2 | 3469 | 89.8 | 76.0 | 78.2 |
| 4B | 3 | 3469 | 90.0 | 76.4 | 78.2 |
| 8B | 0 | 3469 | 86.3 | 67.6 | 62.4 |
| 8B | 1 | 3469 | 91.8 | 80.0 | 79.2 |

## B2. Per-app Full accuracy

| app | steps | launch steps | 4B k0 | 4B k1 | 4B k2 | 4B k3 | 8B k0 | 8B k1 |
|---|---|---|---|---|---|---|---|---|
| booking | 1397 | 114 | 69.8 | 73.6 | 74.0 | 74.6 | 75.2 | 81.9 |
| gmail | 452 | 141 | 62.6 | 69.2 | 73.9 | 73.9 | 65.0 | 76.3 |
| nbc news | 351 | 81 | 61.5 | 69.8 | 74.6 | 75.5 | 67.8 | 77.5 |
| microsoft to do | 282 | 63 | 87.6 | 91.8 | 89.0 | 89.0 | 73.8 | 89.4 |
| youtube music | 275 | 114 | 70.2 | 77.5 | 76.0 | 77.5 | 61.8 | 82.9 |
| shein | 255 | 66 | 56.5 | 68.2 | 67.1 | 68.2 | 53.7 | 71.8 |
| citymapper | 170 | 43 | 65.3 | 80.6 | 78.8 | 80.0 | 60.6 | 79.4 |
| yelp | 165 | 42 | 62.4 | 73.3 | 77.0 | 75.2 | 46.1 | 69.7 |
| signal | 122 | 45 | 83.6 | 91.8 | 93.4 | 90.2 | 57.4 | 83.6 |

## B3. Launch / in-app split by k (Full %, gain over k=0 with 95% episode-bootstrap CI)

| model | k | launch | launch gain | in-app | in-app gain | share of gain from launch |
|---|---|---|---|---|---|---|
| 4B | 1 | 68.1→95.5 | +27.4 [+24.7, +30.1] | 68.5→69.7 | +1.2 [-0.0, +2.5] | 85% |
| 4B | 2 | 68.1→97.9 | +29.8 [+27.2, +32.3] | 68.5→70.4 | +1.8 [+0.6, +3.1] | 81% |
| 4B | 3 | 68.1→98.3 | +30.2 [+27.7, +32.7] | 68.5→70.7 | +2.2 [+0.8, +3.6] | 78% |
| 8B | 1 | 50.6→99.0 | +48.4 [+46.5, +50.2] | 72.0→75.1 | +3.2 [+2.0, +4.3] | 80% |

## C. Launch steps

- launch steps 709 = 458 pre-icon swipes + 251 icon taps; episodes 251; launch steps per episode median 3, range 1–6
- pre-icon swipe sequences of test queries: SWIPE[LEFT] SWIPE[LEFT] ×72; SWIPE[UP] SWIPE[UP] ×68; SWIPE[LEFT] ×57; SWIPE[UP] SWIPE[UP] SWIPE[UP] ×29; SWIPE[UP] ×21; SWIPE[UP] SWIPE[UP] SWIPE[UP] SWIPE[UP] ×2
- distinct pre-icon sequences per app: booking 1, citymapper 1, gmail 2, microsoft to do 1, nbc news 1, shein 2, signal 1, yelp 1, youtube music 2
- query and its 1-shot demo have identical pre-icon sequences: 238/251

## D. Causal ablation on the pre-icon swipes and icon taps

### pre-icon swipes (n=458)

| condition | 4B Full [CI] | 4B Δ vs k0 [CI] | 8B Full [CI] | 8B Δ vs k0 [CI] |
|---|---|---|---|---|
| 0-shot | 50.9 [46.5, 55.2] | — | 23.8 [20.8, 26.8] | — |
| 1-shot | 93.0 [90.1, 95.5] | +42.1 [+37.7, +46.6] | 98.5 [96.7, 99.8] | +74.7 [+71.5, +78.0] |
| demo launch removed | 45.6 [42.0, 49.1] | -5.2 [-8.9, -1.5] | 33.4 [29.1, 37.8] | +9.6 [+7.2, +12.2] |
| demo up/left swapped | 33.4 [30.6, 36.2] | -17.5 [-21.5, -13.4] | 10.5 [8.0, 13.1] | -13.3 [-16.1, -10.6] |

### icon taps (n=251)

| condition | 4B Full [CI] | 4B Δ vs k0 [CI] | 8B Full [CI] | 8B Δ vs k0 [CI] |
|---|---|---|---|---|
| 0-shot | 99.6 [98.8, 100.0] | — | 99.6 [98.8, 100.0] | — |
| 1-shot | 100.0 [100.0, 100.0] | +0.4 [+0.0, +1.2] | 100.0 [100.0, 100.0] | +0.4 [+0.0, +1.2] |
| demo launch removed | 99.6 [98.8, 100.0] | +0.0 [+0.0, +0.0] | 99.6 [98.8, 100.0] | +0.0 [+0.0, +0.0] |
| demo up/left swapped | 99.6 [98.8, 100.0] | +0.0 [+0.0, +0.0] | 99.6 [98.8, 100.0] | +0.0 [+0.0, +0.0] |

- rule 'copy the demo's pre-icon swipe at the same position': 98.3% of 458
- 4B: copies original demo swipe 94.0% (n=450); with swapped demo copies swapped swipe 49.3% (0-shot coincides 12.2%); PRESS_HOME predictions 0-shot 1, launch-removed 39 (39 at step 1); launch-removed vs 0-shot on the other 419 swipes: 49.9 vs 55.1; share of 1-shot swipe gain removed: 112%
  - ground truth SWIPE[UP] (n=247): k0 64.0, k1 100.0, launch removed 52.2, swapped 32.4
  - ground truth SWIPE[LEFT] (n=203): k0 36.0, k1 86.7, launch removed 37.9, swapped 36.0
- 8B: copies original demo swipe 99.6% (n=450); with swapped demo copies swapped swipe 77.8% (0-shot coincides 2.4%); PRESS_HOME predictions 0-shot 165, launch-removed 124 (124 at step 1); launch-removed vs 0-shot on the other 334 swipes: 45.8 vs 32.0; share of 1-shot swipe gain removed: 87%
  - ground truth SWIPE[UP] (n=247): k0 12.6, k1 99.6, launch removed 17.4, swapped 0.8
  - ground truth SWIPE[LEFT] (n=203): k0 37.4, k1 99.5, launch removed 52.7, swapped 22.2

## E1. Gain by instruction similarity of the 1-shot demo

| bin | queries | 4B all | 4B in-app | 8B all | 8B in-app |
|---|---|---|---|---|---|
| 0.6–0.7 | 37 | +6.8 [+3.7, +10.2] | +0.9 [-2.5, +4.3] | +12.2 [+8.8, +16.0] | +4.0 [+0.5, +7.4] |
| 0.7–0.8 | 95 | +7.3 [+5.7, +9.1] | +1.7 [-0.2, +3.5] | +12.0 [+10.1, +13.9] | +1.5 [-0.3, +3.3] |
| 0.8–0.9 | 81 | +5.6 [+3.9, +7.5] | +0.5 [-1.3, +2.4] | +12.4 [+10.5, +14.5] | +4.5 [+2.6, +6.5] |
| 0.9–1.0 | 38 | +6.7 [+3.1, +10.7] | +2.4 [-1.9, +7.4] | +13.9 [+10.5, +18.0] | +3.3 [-0.4, +6.5] |
- 4B all: episode-level Spearman rho(similarity, gain) = -0.04
- 4B in-app: episode-level Spearman rho(similarity, gain) = -0.03
- 8B all: episode-level Spearman rho(similarity, gain) = 0.10
- 8B in-app: episode-level Spearman rho(similarity, gain) = 0.10

## E2. Quadrants (thresholds UI 0.9447, action 0.9015 from the paper's App. B.3)

- k=1 counts: UISH·ActSH 37, UISH·ActSL 49, UISL·ActSH 56, UISL·ActSL 109
- k=2 counts: UISH·ActSH 15, UISH·ActSL 42, UISL·ActSH 55, UISL·ActSL 139
- k=3 counts: UISH·ActSH 10, UISH·ActSL 36, UISL·ActSH 49, UISL·ActSL 156

| quadrant | 4B k=1 gain | 4B k=3 gain | 8B k=1 gain |
|---|---|---|---|
| UISH·ActSH | +7.0 [+4.2, +10.2] (37) | +16.8 [+10.8, +23.2] (10) | +12.7 [+9.3, +16.4] (37) |
| UISH·ActSL | +4.6 [+2.0, +7.4] (49) | +6.5 [+4.0, +9.2] (36) | +14.0 [+11.4, +17.0] (49) |
| UISL·ActSH | +6.0 [+4.1, +8.0] (56) | +10.2 [+7.3, +13.3] (49) | +10.0 [+8.2, +12.0] (56) |
| UISL·ActSL | +7.7 [+5.9, +9.6] (109) | +7.0 [+5.6, +8.6] (156) | +13.0 [+11.1, +15.2] (109) |

- queries changing quadrant k=1→k=3: 88/251; UISH·ActSH at k=1 still there at k=3: 8/37

## E3. In-app 1-shot gain by ground-truth action type

| action | n | 4B k0→k1 | 8B k0→k1 |
|---|---|---|---|
| CLICK | 1831 | 71.3→73.1 | 73.0→75.9 |
| SWIPE | 409 | 51.3→54.0 | 58.4→71.1 |
| TASK_COMPLETE | 251 | 66.9→64.5 | 80.9→73.7 |
| TYPE | 221 | 84.6→82.8 | 86.9→85.5 |
| PRESS_ENTER | 45 | 46.7→44.4 | 37.8→44.4 |
- 4B: in-app SWIPE[UP] ground truth predicted as SWIPE[DOWN]: k0 80, k1 71 (of 341)
- 8B: in-app SWIPE[UP] ground truth predicted as SWIPE[DOWN]: k0 72, k1 34 (of 341)

## E4. TASK_COMPLETE with an answer (k=1 completions judged correct)

- steps whose ground truth carries an answer: 17
- 4B: accepted 13
  - gt `TASK_COMPLETE[I'm good. Looks nice.]` | pred `TASK_COMPLETE[Looks nice]`
  - gt `TASK_COMPLETE[(212)280-1900]` | pred `TASK_COMPLETE[(212) 280-1900]`
  - gt `TASK_COMPLETE[3.7]` | pred `TASK_COMPLETE[3.7]`
  - gt `TASK_COMPLETE[HK$926.00]` | pred `TASK_COMPLETE[HK$926.00]`
  - gt `TASK_COMPLETE[ (646) 682-7315.]` | pred `TASK_COMPLETE[(646) 682-7315]`
  - gt `TASK_COMPLETE[(929)833-7311]` | pred `TASK_COMPLETE[(929) 833-7311]`
  - gt `TASK_COMPLETE[Open 11:30 AM - 9:00 PM EDT.]` | pred `TASK_COMPLETE[Closed 11:30 AM - 9:00 PM EDT]`
  - gt `TASK_COMPLETE[sweetgreen]` | pred `TASK_COMPLETE[Subway]`
  - gt `TASK_COMPLETE[(718)429-4900]` | pred `TASK_COMPLETE[(718) 429-4900]`
  - gt `TASK_COMPLETE[HK$6155]` | pred `TASK_COMPLETE[HK$6,155.00]`
  - gt `TASK_COMPLETE[Oh you must]` | pred `TASK_COMPLETE[Oh you must]`
  - gt `TASK_COMPLETE[Nice Story pic]` | pred `TASK_COMPLETE[Johnson: "Looks nice"]`
  - gt `TASK_COMPLETE[Our Guarantee:
You can return or exchange items within 1` | pred `TASK_COMPLETE[Return or exchange within 15 days from the delivered dat`
- 8B: accepted 13
  - gt `TASK_COMPLETE[I'm good. Looks nice.]` | pred `TASK_COMPLETE[Looks nice]`
  - gt `TASK_COMPLETE[(212)280-1900]` | pred `TASK_COMPLETE[(212) 280-1900]`
  - gt `TASK_COMPLETE[3.7]` | pred `TASK_COMPLETE[4.2]`
  - gt `TASK_COMPLETE[ (646) 682-7315.]` | pred `TASK_COMPLETE[(646) 682-7315]`
  - gt `TASK_COMPLETE[(929)833-7311]` | pred `TASK_COMPLETE[(929) 833-7311]`
  - gt `TASK_COMPLETE[Open 11:30 AM - 9:00 PM EDT.]` | pred `TASK_COMPLETE[Closed 11:30 AM - 9:00 PM EDT]`
  - gt `TASK_COMPLETE[sweetgreen]` | pred `TASK_COMPLETE[Subway]`
  - gt `TASK_COMPLETE[2549 Broadway, Upper West Side.]` | pred `TASK_COMPLETE[340 ft away]`
  - gt `TASK_COMPLETE[(718)429-4900]` | pred `TASK_COMPLETE[(718) 429-4900]`
  - gt `TASK_COMPLETE[HK$6155]` | pred `TASK_COMPLETE[HK$6155.00]`
  - gt `TASK_COMPLETE[Oh you must]` | pred `TASK_COMPLETE[Oh you must]`
  - gt `TASK_COMPLETE[Nice Story pic]` | pred `TASK_COMPLETE[Johnson: Nice story pic]`
  - gt `TASK_COMPLETE[Our Guarantee:
You can return or exchange items within 1` | pred `TASK_COMPLETE[Return or exchange within 15 days from the delivered dat`
