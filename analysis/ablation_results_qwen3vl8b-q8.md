# Causal ablation: is the 1-shot gain launch navigation? (qwen3vl8b-q8)

Same steps, same screenshots, same query history; only the demo text differs. Accuracy = Full (type + argument). 95% CIs are episode-level bootstraps; Δ columns are paired differences on identical steps.

## Overview: launch vs in-app (report Table 2 layout)

| steps | n | 0-shot | 1-shot | gain | steps run (0/1-shot) |
|---|---|---|---|---|---|
| Launch | 709 | 50.6 | 99.0 | +48.4 | 709/709 |
| In-app | 2760 | 72.0 | 75.1 | +3.2 | 2760/2760 |
| All | 3469 | 67.6 | 80.0 | +12.4 | 3469/3469 |

Full test set: step-avg 67.6 → 80.0, app-avg 62.4 → 79.2. Launch steps carry 80% of the step-avg gain.
In-app gain +3.2 [+2.0, +4.3].

## pre-icon swipe steps (n = 458)

| condition | steps run | Full % [95% CI] | Δ vs 0-shot [95% CI] |
|---|---|---|---|
| 0-shot | 458/458 | 23.8 [20.8, 26.8] | — |
| 1-shot | 458/458 | 98.5 [96.7, 99.8] | +74.7 [+71.5, +78.0] |
| 1-shot, demo launch removed | 458/458 | 33.4 [29.1, 37.8] | +9.6 [+7.2, +12.2] |
| 1-shot, demo launch flipped | 458/458 | 10.5 [8.0, 13.1] | -13.3 [-16.1, -10.6] |

No-model rule "copy the demo's pre-icon path": 98.3% (n=458; 8 steps where the demo path is shorter count as wrong).

Share of predictions that copy the demo's action at the same position:

- 1-shot, original demo path: 99.6% (n=450)
- 1-shot, flipped demo → copies the flipped path: 77.8% (n=450)
- 0-shot, coincides with the flipped path (chance reference): 2.4% (n=450)

What the wrong predictions are (pre-icon swipe steps):

- 0-shot (349 wrong of 458): PRESS_HOME ×165, SWIPE[DOWN] ×100, SWIPE[RIGHT] ×68, SWIPE[UP] ×10, SWIPE[LEFT] ×2
- 1-shot (7 wrong of 458): CLICK[996,2848] ×2, CLICK[170,1769] ×2, SWIPE[DOWN] ×1, CLICK[1260,310] ×1, CLICK[543,1650] ×1
- 1-shot, demo launch removed (305 wrong of 458): PRESS_HOME ×124, SWIPE[DOWN] ×87, SWIPE[UP] ×26, SWIPE[RIGHT] ×17, CLICK[540,1644] ×10
- 1-shot, demo launch flipped (410 wrong of 458): SWIPE[LEFT] ×195, SWIPE[UP] ×156, SWIPE[RIGHT] ×46, SWIPE[DOWN] ×6, CLICK[996,2848] ×2

Demo launch removed: 124 PRESS_HOME predictions, 124 of them at step 1 (the trimmed demo now opens with an in-app "On Home Screen" click). On the other 334 steps: removed 45.8 vs 0-shot 32.0.

Flip, by ground-truth direction:

| ground truth | steps | 0-shot | 1-shot | flipped demo | copies flipped direction |
|---|---|---|---|---|---|
| SWIPE[UP] | 247 | 12.6 | 99.6 | 0.8 | 78.5% |
| SWIPE[LEFT] | 203 | 37.4 | 99.5 | 22.2 | 76.8% |

Contribution of these 458 steps to whole-test step-avg gain over 0-shot (weight 0.132): 1-shot +9.86 pts, demo launch removed +1.27 pts.

## icon click steps (n = 251)

| condition | steps run | Full % [95% CI] | Δ vs 0-shot [95% CI] |
|---|---|---|---|
| 0-shot | 251/251 | 99.6 [98.8, 100.0] | — |
| 1-shot | 251/251 | 100.0 [100.0, 100.0] | +0.4 [+0.0, +1.2] |
| 1-shot, demo launch removed | 251/251 | 99.6 [98.8, 100.0] | +0.0 [+0.0, +0.0] |
| 1-shot, demo launch flipped | 251/251 | 99.6 [98.8, 100.0] | +0.0 [+0.0, +0.0] |

## in-app steps (n = 2760)

| condition | steps run | Full % [95% CI] | Δ vs 0-shot [95% CI] |
|---|---|---|---|
| 0-shot | 2760/2760 | 72.0 [69.8, 74.1] | — |
| 1-shot | 2760/2760 | 75.1 [73.0, 77.2] | +3.2 [+2.0, +4.3] |
| 1-shot, demo launch removed (in-app run) | 0/2760 | pending | — |

