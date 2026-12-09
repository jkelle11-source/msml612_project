# Conformal intervals (M9-3)

Studentized, patient-level split conformal around Ext 1+2's posterior at 1 - alpha = 0.90 (PROJECT_PLAN §4.3; `diffusion.conformal`). Each cell is the mean over 1,000 random splits of the 799 scored test patients (400 calibrating), with the 5th-95th percentiles over splits in brackets. **Patient coverage** is the guarantee: the share of test patients with at least 90% of their held-out values inside mu +/- qhat (sigma + eps). **All values** is the same with every value inside, calibrated on its own. **Position coverage** is the share of held-out values inside (secondary). **Width** is the mean full interval width, standardized units, beside 2 x the RMSE of mu, §6's width target, over all test patients and, after the slash, without the test patients whose record holds a known bad value (§3.5's second read; the target's verdict stays on all patients). **Plain width** is the reference: the same patient-level recipe and splits with the plain score |x - mu|, sigma left out, so every value gets the same width 2 qhat; set beside Width, it shows what using the posterior's spread buys (added Dec 8, after a 32-patient preview and before these results).

## d_model 64, random holdout

| Seed | Patient coverage | All values | Position coverage | Width | Plain width | 2 x RMSE, all / without bad values | qhat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 89.9% [86.5%, 93.0%] | 89.8% [86.2%, 93.2%] | 95.6% [95.0%, 96.0%] | 1.364 [1.299, 1.430] | 1.783 [1.723, 1.845] | 0.951 / 0.937 | 2.302 [2.233, 2.356] |
| 43 | 89.9% [86.5%, 93.2%] | 89.8% [86.5%, 93.2%] | 95.6% [95.0%, 96.1%] | 1.365 [1.293, 1.433] | 1.753 [1.687, 1.836] | 1.210 / 0.902 | 2.454 [2.378, 2.527] |
| 44 | 90.0% [86.5%, 93.2%] | 89.9% [86.2%, 93.2%] | 95.6% [94.9%, 96.2%] | 1.372 [1.309, 1.430] | 1.778 [1.713, 1.850] | 0.988 / 0.969 | 2.462 [2.371, 2.529] |
| 45 | 90.0% [86.5%, 93.2%] | 89.8% [86.2%, 93.2%] | 95.6% [94.9%, 96.1%] | 1.401 [1.320, 1.472] | 1.732 [1.672, 1.800] | 1.061 / 0.930 | 2.500 [2.389, 2.576] |
| 46 | 90.0% [86.5%, 93.5%] | 89.9% [86.5%, 93.5%] | 95.5% [94.8%, 96.2%] | 1.398 [1.309, 1.494] | 1.826 [1.725, 1.929] | 1.088 / 0.966 | 2.322 [2.236, 2.448] |
| **Mean ± SE** | 89.9% ± 0.0 | 89.9% ± 0.0 | 95.6% ± 0.0 | 1.380 ± 0.008 | 1.774 ± 0.016 | 1.059 ± 0.045 / 0.941 ± 0.012 | 2.408 ± 0.040 |

Patient coverage by missingness quartile (cuts 78.2%, 80.2%, 82.3%), mean over seeds of each seed's mean over splits:

| Score | Q1 (least missing) | Q2 | Q3 | Q4 (most missing) |
| --- | --- | --- | --- | --- |
| Studentized | 88.7% | 92.1% | 93.6% | 85.4% |
| Plain | 93.8% | 91.1% | 94.0% | 81.1% |

## d_model 64, block holdout

| Seed | Patient coverage | All values | Position coverage | Width | Plain width | 2 x RMSE, all / without bad values | qhat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 90.0% [86.5%, 93.2%] | 90.0% [86.0%, 93.2%] | 96.3% [95.6%, 96.9%] | 2.286 [2.186, 2.391] | 2.599 [2.466, 2.694] | 6.568 / 1.213 | 2.560 [2.462, 2.663] |
| 43 | 90.1% [86.5%, 93.2%] | 89.9% [86.0%, 93.2%] | 96.2% [95.4%, 96.8%] | 2.264 [2.144, 2.377] | 2.578 [2.457, 2.668] | 6.592 / 1.215 | 2.687 [2.561, 2.787] |
| 44 | 90.0% [86.2%, 93.2%] | 89.9% [86.2%, 93.2%] | 96.0% [95.4%, 96.6%] | 2.251 [2.160, 2.353] | 2.562 [2.447, 2.652] | 6.603 / 1.307 | 2.656 [2.572, 2.761] |
| 45 | 90.0% [86.2%, 93.2%] | 90.0% [86.2%, 93.2%] | 96.0% [95.1%, 96.8%] | 2.275 [2.137, 2.424] | 2.579 [2.422, 2.726] | 6.587 / 1.238 | 2.710 [2.554, 2.863] |
| 46 | 90.0% [86.2%, 93.2%] | 90.0% [86.2%, 93.2%] | 96.1% [95.4%, 96.7%] | 2.291 [2.179, 2.403] | 2.600 [2.488, 2.730] | 6.585 / 1.205 | 2.556 [2.462, 2.651] |
| **Mean ± SE** | 90.0% ± 0.0 | 90.0% ± 0.0 | 96.1% ± 0.1 | 2.273 ± 0.007 | 2.584 ± 0.007 | 6.587 ± 0.006 / 1.235 ± 0.019 | 2.634 ± 0.032 |

Patient coverage by missingness quartile (cuts 78.2%, 80.2%, 82.3%), mean over seeds of each seed's mean over splits:

| Score | Q1 (least missing) | Q2 | Q3 | Q4 (most missing) |
| --- | --- | --- | --- | --- |
| Studentized | 88.0% | 91.1% | 90.4% | 90.5% |
| Plain | 94.7% | 89.2% | 90.9% | 85.5% |

## d_model 128, random holdout

| Seed | Patient coverage | All values | Position coverage | Width | Plain width | 2 x RMSE, all / without bad values | qhat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 89.9% [86.7%, 93.2%] | 89.9% [86.2%, 93.2%] | 95.5% [94.8%, 96.1%] | 1.333 [1.247, 1.423] | 1.789 [1.722, 1.832] | 0.972 / 0.912 | 2.364 [2.273, 2.462] |
| 43 | 89.9% [86.0%, 93.2%] | 89.9% [86.5%, 93.2%] | 95.5% [95.0%, 96.0%] | 1.360 [1.297, 1.429] | 1.790 [1.721, 1.859] | 1.457 / 0.924 | 2.384 [2.331, 2.444] |
| 44 | 90.0% [86.5%, 93.2%] | 89.9% [86.2%, 93.2%] | 95.6% [95.1%, 96.1%] | 1.310 [1.251, 1.367] | 1.746 [1.672, 1.835] | 1.208 / 0.905 | 2.390 [2.329, 2.450] |
| **Mean ± SE** | 89.9% ± 0.0 | 89.9% ± 0.0 | 95.5% ± 0.0 | 1.334 ± 0.015 | 1.775 ± 0.014 | 1.212 ± 0.140 / 0.914 ± 0.005 | 2.380 ± 0.008 |

Patient coverage by missingness quartile (cuts 78.2%, 80.2%, 82.3%), mean over seeds of each seed's mean over splits:

| Score | Q1 (least missing) | Q2 | Q3 | Q4 (most missing) |
| --- | --- | --- | --- | --- |
| Studentized | 89.6% | 91.8% | 93.0% | 85.3% |
| Plain | 94.5% | 89.8% | 93.4% | 82.1% |

## d_model 128, block holdout

| Seed | Patient coverage | All values | Position coverage | Width | Plain width | 2 x RMSE, all / without bad values | qhat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 90.0% [86.5%, 93.2%] | 89.9% [86.2%, 93.2%] | 96.1% [95.5%, 96.7%] | 2.269 [2.158, 2.371] | 2.517 [2.395, 2.641] | 6.569 / 1.196 | 2.584 [2.502, 2.664] |
| 43 | 90.0% [86.2%, 93.5%] | 89.9% [86.0%, 93.5%] | 96.0% [95.3%, 96.7%] | 2.275 [2.168, 2.389] | 2.600 [2.482, 2.745] | 6.654 / 1.267 | 2.504 [2.408, 2.604] |
| 44 | 90.1% [86.5%, 93.2%] | 89.9% [86.2%, 93.5%] | 96.2% [95.5%, 96.7%] | 2.223 [2.108, 2.339] | 2.546 [2.458, 2.695] | 6.653 / 1.222 | 2.560 [2.455, 2.655] |
| **Mean ± SE** | 90.0% ± 0.0 | 89.9% ± 0.0 | 96.1% ± 0.0 | 2.256 ± 0.016 | 2.554 ± 0.024 | 6.625 ± 0.028 / 1.228 ± 0.021 | 2.549 ± 0.024 |

Patient coverage by missingness quartile (cuts 78.2%, 80.2%, 82.3%), mean over seeds of each seed's mean over splits:

| Score | Q1 (least missing) | Q2 | Q3 | Q4 (most missing) |
| --- | --- | --- | --- | --- |
| Studentized | 87.4% | 92.2% | 90.8% | 89.6% |
| Plain | 94.3% | 89.5% | 90.7% | 85.8% |

