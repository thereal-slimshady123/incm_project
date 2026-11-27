# C1 results (robust variants only): 10 mice from data/processed/replication/cohort_rt5p0.parquet, RT cutoff 5.0 s (truncation-aware likelihood)

## Which prior do the choices follow? (model-free logistic regression, same parameter count)

Positive dloglik = the ideal-observer (inferred) prior explains the choices better than the true block label.

| subject_id | n_trials | loglik_prior | beta_prior | loglik_prior_inferred | beta_prior_inferred | dloglik_prior_inferred_vs_prior |
|---|---|---|---|---|---|---|
| CSHL_014 | 29396 | -10812.8 | 0.438521 | -10694.1 | 0.650236 | 118.713 |
| CSHL_015 | 30600 | -10834.1 | 0.46826 | -10571.8 | 0.798472 | 262.299 |
| CSH_ZAD_005 | 16111 | -6020.76 | 0.388261 | -5948.64 | 0.605526 | 72.117 |
| NYU-04 | 28074 | -7471.97 | 0.466402 | -7370.6 | 0.713325 | 101.366 |
| NYU-06 | 25706 | -7643.29 | 0.284345 | -7605.19 | 0.42826 | 38.0976 |
| SWC_021 | 23032 | -9427.69 | 0.35466 | -9325.75 | 0.550425 | 101.943 |
| SWC_023 | 26818 | -9810.98 | 0.469154 | -9617.12 | 0.762241 | 193.856 |
| ZM_1745 | 22484 | -6286.08 | 0.337168 | -6235.37 | 0.52587 | 50.7055 |
| ibl_witten_12 | 43695 | -10848.4 | 0.527456 | -10592.9 | 0.871522 | 255.536 |
| ibl_witten_14 | 31903 | -9329 | 0.598699 | -9014.58 | 1.01855 | 314.418 |

## Robust C1 (robust): wide bounds + lapse/contaminant mixture + inferred (ideal-observer) prior

30 (mouse, model) fits x up to 3 seeds; BIC re-scored on a common seed (CRN across models). Pooled run-to-run SD 112.2; decisive if > 314.1. BIC is comparable across models WITHIN this section only.

| subject_id | bic_M1 | bic_M2 | bic_M3 | dbic_M1_vs_M2 | dbic_M3_vs_M2 | winner | margin | evidence |
|---|---|---|---|---|---|---|---|---|
| CSHL_014 | 127981 | 127783 | 127851 | 198.049 | 68.1589 | M2 | 68.1589 | inconclusive |
| CSHL_015 | 136808 | 136112 | 136292 | 695.491 | 179.724 | M2 | 179.724 | inconclusive |
| CSH_ZAD_005 | 75555.5 | 75327.4 | 75395.1 | 228.077 | 67.7408 | M2 | 67.7408 | inconclusive |
| NYU-04 | 120093 | 119880 | 120022 | 213.957 | 142.799 | M2 | 142.799 | inconclusive |
| NYU-06 | 108889 | 108719 | 108758 | 169.728 | 38.8069 | M2 | 38.8069 | inconclusive |
| SWC_021 | 103908 | 103631 | 103731 | 276.914 | 100.54 | M2 | 100.54 | inconclusive |
| SWC_023 | 121481 | 120754 | 120504 | 727.115 | -250.615 | M3 | 250.615 | inconclusive |
| ZM_1745 | 94869.6 | 94753.5 | 94811.1 | 116.164 | 57.5988 | M2 | 57.5988 | inconclusive |
| ibl_witten_12 | 182281 | 181298 | 181418 | 983.124 | 119.741 | M2 | 119.741 | inconclusive |
| ibl_witten_14 | 135775 | 135030 | 135529 | 745.358 | 499.359 | M2 | 499.359 | decisive |

| model | n_best | n_decisive |
|---|---|---|
| M1 | 0 | 0 |
| M2 | 9 | 1 |
| M3 | 1 | 0 |
| none (inconclusive) | nan | 9 |

| pair | n_mice | mean_delta | median_delta | ci_lo | ci_hi | n_first_better | n_second_better | sign_p | wilcoxon_p | ttest_p | dz | sign_p_holm | wilcoxon_p_holm | ttest_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 vs M2 | 10 | 435 | 252 | 254 | 626 | 0 | 10 | 0.00195 | 0.00195 | 0.00181 | 1.38 | 0.00586 | 0.00586 | 0.00542 |
| M3 vs M2 | 10 | 102 | 84.3 | -1.14 | 215 | 1 | 9 | 0.0215 | 0.0645 | 0.109 | 0.562 | 0.0215 | 0.0645 | 0.109 |
| M1 vs M3 | 10 | 333 | 168 | 152 | 542 | 0 | 10 | 0.00195 | 0.00195 | 0.0121 | 0.99 | 0.00586 | 0.00586 | 0.0242 |

| subset | pair | n_in_subset | mean_delta | ci_lo | ci_hi | wilcoxon_p | wilcoxon_p_holm |
|---|---|---|---|---|---|---|---|
| all mice | M1 vs M2 | 10 | 435 | 254 | 626 | 0.00195 | 0.00586 |
| all mice | M3 vs M2 | 10 | 102 | -1.14 | 215 | 0.0645 | 0.0645 |
| all mice | M1 vs M3 | 10 | 333 | 152 | 542 | 0.00195 | 0.00586 |

CBF agreement (RMSE):

| subject_id | M1 | M2 | M3 |
|---|---|---|---|
| CSHL_014 | 0.131 | 0.097 | 0.118 |
| CSHL_015 | 0.138 | 0.056 | 0.139 |
| CSH_ZAD_005 | 0.086 | 0.084 | 0.136 |
| NYU-04 | 0.076 | 0.076 | 0.096 |
| NYU-06 | 0.075 | 0.026 | 0.067 |
| SWC_021 | 0.110 | 0.071 | 0.093 |
| SWC_023 | 0.130 | 0.062 | 0.067 |
| ZM_1745 | 0.089 | 0.061 | 0.074 |
| ibl_witten_12 | 0.153 | 0.097 | 0.114 |
| ibl_witten_14 | 0.147 | 0.109 | 0.182 |

| pair | metric | mean_delta | n_first_closer | n_mice | wilcoxon_p | ttest_p | wilcoxon_p_holm |
|---|---|---|---|---|---|---|---|
| M1 vs M2 | rmse | 0.0399 | 0 | 10 | 0.00195 | 0.000927 | 0.00586 |
| M3 vs M2 | rmse | 0.0349 | 0 | 10 | 0.00195 | 0.00242 | 0.00586 |
| M1 vs M3 | rmse | 0.00498 | 4 | 10 | 0.695 | 0.647 | 0.695 |

Calibrated CBF-slope test (parametric bootstrap; loglr > 0 favours M2; fitted parameters treated as known):

| subject_id | model | slope_obs | slope_null_mean | slope_null_sd | p_two_sided | z |
|---|---|---|---|---|---|---|
| CSHL_014 | M2 | -0.0489 | -0.0136 | 0.0056 | 0.005 | -6.3 |
| CSHL_014 | M3 | -0.0489 | 0.0217 | 0.00617 | 0.005 | -11.4 |
| CSHL_015 | M2 | -0.0566 | -0.0269 | 0.00522 | 0.005 | -5.71 |
| CSHL_015 | M3 | -0.0566 | 0.0288 | 0.00537 | 0.005 | -15.9 |
| CSH_ZAD_005 | M2 | -0.0732 | -0.0284 | 0.00744 | 0.005 | -6.03 |
| CSH_ZAD_005 | M3 | -0.0732 | 0.00176 | 0.00719 | 0.005 | -10.4 |
| NYU-04 | M2 | -0.0136 | 0.0339 | 0.00579 | 0.005 | -8.21 |
| NYU-04 | M3 | -0.0136 | 0.0499 | 0.00557 | 0.005 | -11.4 |
| NYU-06 | M2 | 0.00742 | 0.0182 | 0.00604 | 0.06 | -1.78 |
| NYU-06 | M3 | 0.00742 | 0.0523 | 0.00627 | 0.005 | -7.16 |
| SWC_021 | M2 | -0.0278 | 0.00771 | 0.00611 | 0.005 | -5.82 |
| SWC_021 | M3 | -0.0278 | 0.0308 | 0.00653 | 0.005 | -8.99 |
| SWC_023 | M2 | 0.00564 | -0.0182 | 0.00615 | 0.005 | 3.87 |
| SWC_023 | M3 | 0.00564 | 0.0378 | 0.00607 | 0.005 | -5.31 |
| ZM_1745 | M2 | -0.00827 | 0.0148 | 0.00599 | 0.005 | -3.85 |
| ZM_1745 | M3 | -0.00827 | 0.0368 | 0.00618 | 0.005 | -7.29 |
| ibl_witten_12 | M2 | -0.0106 | 0.00982 | 0.00439 | 0.005 | -4.65 |
| ibl_witten_12 | M3 | -0.0106 | 0.0441 | 0.00409 | 0.005 | -13.4 |
| ibl_witten_14 | M2 | -0.0768 | -0.0153 | 0.00558 | 0.005 | -11 |
| ibl_witten_14 | M3 | -0.0768 | 0.0358 | 0.00517 | 0.005 | -21.8 |

| subject_id | loglr |
|---|---|
| CSHL_014 | 45.6 |
| CSHL_015 | 110 |
| CSH_ZAD_005 | 36.2 |
| NYU-04 | 31.2 |
| NYU-06 | 24.1 |
| SWC_021 | 23.6 |
| SWC_023 | 6.57 |
| ZM_1745 | 19.2 |
| ibl_witten_12 | 78.3 |
| ibl_witten_14 | 176 |

| pair | n_mice | sum_loglr | mean_loglr | n_favour_M2 | n_favour_M3 | wilcoxon_p |
|---|---|---|---|---|---|---|
| M2 vs M3 | 10 | 551 | 55.1 | 10 | 0 | 0.00195 |

Mixture (lapse / fast-guess) parameters:

| subject_id | model | p_lapse | p_lapse_side | p_lapse_prior |
|---|---|---|---|---|
| CSHL_014 | M1 | 0.059 | -0.349 | 1.38 |
| CSHL_014 | M2 | 0.0512 | -0.434 | 1.63 |
| CSHL_014 | M3 | 0.0481 | -0.29 | 1.12 |
| CSHL_015 | M1 | 0.0511 | 0.188 | 0.914 |
| CSHL_015 | M2 | 0.044 | 0.142 | 0.626 |
| CSHL_015 | M3 | 0.0502 | 0.164 | 0.699 |
| CSH_ZAD_005 | M1 | 0.205 | -1.94 | 1.15 |
| CSH_ZAD_005 | M2 | 0.211 | -1.89 | 0.996 |
| CSH_ZAD_005 | M3 | 0.211 | -1.83 | 0.986 |
| NYU-04 | M1 | 0.133 | -0.871 | 1.56 |
| NYU-04 | M2 | 0.13 | -0.917 | 1.91 |
| NYU-04 | M3 | 0.121 | -1.02 | 1.56 |
| NYU-06 | M1 | 0.126 | -0.744 | 1.39 |
| NYU-06 | M2 | 0.132 | -0.68 | 1.28 |
| NYU-06 | M3 | 0.138 | -0.733 | 1.24 |
| SWC_021 | M1 | 0.121 | 1.02 | 1.36 |
| SWC_021 | M2 | 0.125 | 0.935 | 1.34 |
| SWC_021 | M3 | 0.126 | 0.945 | 1.37 |
| SWC_023 | M1 | 0.0436 | -1.85 | 1.51 |
| SWC_023 | M2 | 0.0407 | -1.53 | 1.82 |
| SWC_023 | M3 | 0.0478 | -3.02 | 3.32 |
| ZM_1745 | M1 | 0.105 | -1.41 | 1.32 |
| ZM_1745 | M2 | 0.114 | -1.14 | 1.13 |
| ZM_1745 | M3 | 0.11 | -1.32 | 1.26 |
| ibl_witten_12 | M1 | 0.0589 | 1.35 | 2.26 |
| ibl_witten_12 | M2 | 0.056 | 1.01 | 1.57 |
| ibl_witten_12 | M3 | 0.0604 | 0.941 | 1.58 |
| ibl_witten_14 | M1 | 0.0611 | -0.639 | 1.29 |
| ibl_witten_14 | M2 | 0.0693 | -0.629 | 1.42 |
| ibl_witten_14 | M3 | 0.0656 | -0.595 | 1.33 |
