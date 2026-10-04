#### Quantitative HV Prediction Performance

Checkpoint epoch 65; test Fold 3; all 2,722 patches; central 164 × 164 region.

| Metric | Test result |
|---|---:|
| HV MSE — all pixels | 0.018069 |
| HV MSE — GT nucleus pixels | 0.055920 |
| HV MSGE — GT-present patch mean | 0.222217 |
| H MAE — GT nucleus pixels | 0.157354 |
| V MAE — GT nucleus pixels | 0.157313 |

Lower values indicate better agreement with GT H/V targets. MSE and MAE pool pixel errors across the split.
Foreground is defined by GT NP, not predicted NP. MSE averages both H/V channels; MAE is reported separately.
MSGE uses the official training loss function per patch, averaged over 2,548 patches containing GT foreground.
Its aggregation differs from batch-averaged training loss. Empty-GT patches are excluded from MSGE, but remain in all-pixel MSE.
