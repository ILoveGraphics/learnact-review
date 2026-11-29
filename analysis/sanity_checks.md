# Sanity checks (qwen3vl4b-q8)

## 0. Alignment and totals

- k=0: 3469 steps, unmatched vs 0-shot 0, ground-truth mismatches 0, Full app-avg 68.8, step-avg 68.4
- k=1: 3469 steps, unmatched vs 0-shot 0, ground-truth mismatches 0, Full app-avg 77.3, step-avg 75.0
- k=2: 3469 steps, unmatched vs 0-shot 0, ground-truth mismatches 0, Full app-avg 78.2, step-avg 76.0
- k=3: 3469 steps, unmatched vs 0-shot 0, ground-truth mismatches 0, Full app-avg 78.2, step-avg 76.4

## 1-2. Sample size and launch / in-app gain inside each similarity bin

Gain = k-shot minus 0-shot Full accuracy on the same steps; 95% CI is an episode bootstrap.

### k = 1

| bin | queries | steps (launch / in-app) | launch 0→k | launch gain | in-app 0→k | in-app gain [95% CI] |
|---|---|---|---|---|---|---|
| 0.6-0.7 | 37 | 106 / 451 | 65.1→97.2 | +32.1 | 61.9→62.7 | +0.9 [-2.5, +4.3] |
| 0.7-0.8 | 95 | 270 / 1027 | 70.0→98.9 | +28.9 | 72.6→74.3 | +1.7 [-0.3, +3.6] |
| 0.8-0.9 | 81 | 218 / 951 | 64.2→91.7 | +27.5 | 68.3→68.9 | +0.5 [-1.4, +2.5] |
| 0.9-1.0 | 38 | 115 / 331 | 73.9→93.0 | +19.1 | 65.3→67.7 | +2.4 [-1.9, +7.5] |

In-app only, episode-level Spearman rho(similarity, gain) = -0.057 (n = 251).

### k = 2

| bin | queries | steps (launch / in-app) | launch 0→k | launch gain | in-app 0→k | in-app gain [95% CI] |
|---|---|---|---|---|---|---|
| 0.6-0.7 | 56 | 161 / 644 | 65.8→98.1 | +32.3 | 64.8→66.9 | +2.2 [-0.2, +4.5] |
| 0.7-0.8 | 118 | 323 / 1384 | 68.1→98.1 | +30.0 | 71.2→72.3 | +1.1 [-0.6, +2.7] |
| 0.8-0.9 | 60 | 170 / 612 | 67.1→97.6 | +30.6 | 67.3→69.3 | +2.0 [-0.5, +4.8] |
| 0.9-1.0 | 17 | 55 / 120 | 78.2→96.4 | +18.2 | 64.2→72.5 | +8.3 [+0.0, +17.7] |

In-app only, episode-level Spearman rho(similarity, gain) = -0.049 (n = 251).

### k = 3

| bin | queries | steps (launch / in-app) | launch 0→k | launch gain | in-app 0→k | in-app gain [95% CI] |
|---|---|---|---|---|---|---|
| 0.6-0.7 | 73 | 205 / 886 | 65.9→98.5 | +32.7 | 66.0→68.5 | +2.5 [+0.3, +4.5] |
| 0.7-0.8 | 129 | 355 / 1465 | 68.7→98.3 | +29.6 | 71.6→72.1 | +0.5 [-1.2, +2.3] |
| 0.8-0.9 | 44 | 133 / 383 | 70.7→97.7 | +27.1 | 62.7→70.8 | +8.1 [+3.7, +13.6] |
| 0.9-1.0 | 5 | 16 / 26 | 62.5→100.0 | +37.5 | 65.4→69.2 | +3.8 [+0.0, +13.6] |

In-app only, episode-level Spearman rho(similarity, gain) = 0.067 (n = 251).

## 3. Why 0-shot fails launch steps

0-shot accuracy by launch sub-step:

- SWIPE before icon: n=458, 0-shot wrong 225 (49%), 1-shot accuracy 93.0%
- icon CLICK: n=251, 0-shot wrong 1 (0%), 1-shot accuracy 100.0%

Most common 0-shot launch errors (ground truth → prediction):

- 79× [SWIPE before icon] SWIPE[UP] → SWIPE[RIGHT]
- 76× [SWIPE before icon] SWIPE[LEFT] → SWIPE[RIGHT]
- 54× [SWIPE before icon] SWIPE[LEFT] → SWIPE[UP]
- 9× [SWIPE before icon] SWIPE[UP] → SWIPE[DOWN]
- 2× [SWIPE before icon] SWIPE[UP] → CLICK
- 2× [SWIPE before icon] SWIPE[LEFT] → CLICK
- 1× [SWIPE before icon] SWIPE[UP] → PRESS_HOME
- 1× [SWIPE before icon] SWIPE[RIGHT] → SWIPE[LEFT]
- 1× [icon CLICK] SWIPE[UP] → SWIPE[RIGHT]
- 1× [SWIPE before icon] SWIPE[UP] → SWIPE[LEFT]

Launch path of query vs its 1-shot demo (actions before the icon click, as recorded in the dataset):

- identical pre-icon swipe sequence in query and demo: 238/251 (95%)
- most common pre-icon sequences among test queries: SWIPE[LEFT] SWIPE[LEFT] ×72; SWIPE[UP] SWIPE[UP] ×68; SWIPE[LEFT] ×57; SWIPE[UP] SWIPE[UP] SWIPE[UP] ×29; SWIPE[UP] ×21
