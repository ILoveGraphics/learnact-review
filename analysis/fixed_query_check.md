# Fixed-query check (Qwen3-VL-4B q8_0)

Queries fixed to their k=3 quadrant; in-app gain over k=0 in points (95% episode-bootstrap CI, 5,000 resamples).

| k=3 quadrant | queries | in-app steps | k=1 | k=2 | k=3 |
|---|---|---|---|---|---|
| UISH·ActSH | 10 | 72 | +2.8 [-3.0, +7.4] | +4.2 [-3.0, +10.6] | +8.3 [+2.1, +15.3] |
| UISL·ActSH | 49 | 649 | +0.9 [-1.8, +3.8] | +2.9 [+0.0, +6.2] | +5.2 [+1.9, +9.0] |
| UISH·ActSL | 36 | 253 | +3.2 [-0.4, +7.2] | +2.0 [-1.7, +6.0] | +2.4 [-1.3, +6.6] |
| UISL·ActSL | 156 | 1786 | +1.0 [-0.5, +2.6] | +1.3 [-0.1, +2.8] | +0.8 [-0.7, +2.4] |
