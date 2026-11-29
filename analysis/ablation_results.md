# Causal ablation: is the 1-shot gain launch navigation? (qwen3vl4b-q8)

Same steps, same screenshots, same query history; only the demo text differs. Accuracy = Full (type + argument). 95% CIs are episode-level bootstraps; Δ columns are paired differences on identical steps.

## Overview: launch vs in-app (report Table 2 layout)

| steps | n | 0-shot | 1-shot | gain | steps run (0/1-shot) |
|---|---|---|---|---|---|
| Launch | 709 | 68.1 | 95.5 | +27.4 | 709/709 |
| In-app | 2760 | 68.5 | 69.7 | +1.2 | 2760/2760 |
| All | 3469 | 68.4 | 75.0 | +6.6 | 3469/3469 |

Full test set: step-avg 68.4 → 75.0, app-avg 68.8 → 77.3. Launch steps carry 85% of the step-avg gain.
In-app gain +1.2 [-0.0, +2.5].

## pre-icon swipe steps (n = 458)

| condition | steps run | Full % [95% CI] | Δ vs 0-shot [95% CI] |
|---|---|---|---|
| 0-shot | 458/458 | 50.9 [46.5, 55.2] | — |
| 1-shot | 458/458 | 93.0 [90.1, 95.5] | +42.1 [+37.7, +46.6] |
| 1-shot, demo launch removed | 458/458 | 45.6 [42.0, 49.1] | -5.2 [-8.9, -1.5] |
| 1-shot, demo launch flipped | 458/458 | 33.4 [30.6, 36.2] | -17.5 [-21.5, -13.4] |

No-model rule "copy the demo's pre-icon path": 98.3% (n=458; 8 steps where the demo path is shorter count as wrong).

Share of predictions that copy the demo's action at the same position:

- 1-shot, original demo path: 94.0% (n=450)
- 1-shot, flipped demo → copies the flipped path: 49.3% (n=450)
- 0-shot, coincides with the flipped path (chance reference): 12.2% (n=450)

What the wrong predictions are (pre-icon swipe steps):

- 0-shot (225 wrong of 458): SWIPE[RIGHT] ×155, SWIPE[UP] ×54, SWIPE[DOWN] ×9, SWIPE[LEFT] ×2, CLICK[168,1818] ×2
- 1-shot (32 wrong of 458): SWIPE[RIGHT] ×15, CLICK[550,1613] ×6, CLICK[552,1613] ×2, CLICK[168,1818] ×2, CLICK[995,2815] ×1
- 1-shot, demo launch removed (249 wrong of 458): SWIPE[RIGHT] ×97, SWIPE[UP] ×66, PRESS_HOME ×39, SWIPE[LEFT] ×14, CLICK[550,1613] ×13
- 1-shot, demo launch flipped (305 wrong of 458): SWIPE[UP] ×119, SWIPE[LEFT] ×105, SWIPE[RIGHT] ×44, SWIPE[DOWN] ×22, CLICK[550,1613] ×8

Demo launch removed: 39 PRESS_HOME predictions, 39 of them at step 1 (the trimmed demo now opens with an in-app "On Home Screen" click). On the other 419 steps: removed 49.9 vs 0-shot 55.1.

Flip, by ground-truth direction:

| ground truth | steps | 0-shot | 1-shot | flipped demo | copies flipped direction |
|---|---|---|---|---|---|
| SWIPE[UP] | 247 | 64.0 | 100.0 | 32.4 | 41.7% |
| SWIPE[LEFT] | 203 | 36.0 | 86.7 | 36.0 | 58.6% |

Contribution of these 458 steps to whole-test step-avg gain over 0-shot (weight 0.132): 1-shot +5.56 pts, demo launch removed -0.69 pts.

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
| 0-shot | 2760/2760 | 68.5 [66.2, 70.7] | — |
| 1-shot | 2760/2760 | 69.7 [67.4, 72.0] | +1.2 [-0.0, +2.5] |
| 1-shot, demo launch removed (in-app run) | 0/2760 | pending | — |

