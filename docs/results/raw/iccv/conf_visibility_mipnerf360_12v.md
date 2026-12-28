# VGGT confidence vs multi-view visibility

| Dataset | Views | Confidence quintile | Soft weight | Mean other views seeing the pixel | Seen by no other view | Scenes |
|---|---|---|---|---|---|---|
| mipnerf360 | 12 | 1 (lowest) | 0 (dropped) | 1.72 | 33% | 7 |
| mipnerf360 | 12 | 2 | ramp 0-0.33 | 2.34 | 24% | 7 |
| mipnerf360 | 12 | 3 | ramp 0.33-0.67 | 2.55 | 26% | 7 |
| mipnerf360 | 12 | 4 | ramp 0.67-1 | 3.54 | 14% | 7 |
| mipnerf360 | 12 | 5 (highest) | 1 | 4.56 | 6% | 7 |
