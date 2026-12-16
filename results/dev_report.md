# Stage 1 Dev Report (provisional, recalibrated)

This report is generated from dev + dev_confound only. Test and unrelated splits were not loaded.

- prompts.json SHA-256: `ae2c9277d4304f12680322cbed1274ab4805ef96be1d04731c9334d47e31e543`
- Python: `3.13.14`
- torch: `2.15.0+cpu` | transformer_lens: `4.5.0` | sae_lens: `6.57.1`

## past_vs_present

### Baseline (dev pairs)

- Pairs: 10
- Positive logit_diff > 0: 10/10
- Negative logit_diff < 0: 10/10
- Mean gap (pos - neg): 7.3733
- Mean residual stream L2 norm (blocks.8.hook_resid_pre, pos -1): 117.5031

#### Per-pair baseline

| Pair | Target/Contrast | Pos LD | Neg LD | Gap |
|---|---|---:|---:|---:|
| pv_dev_p01 | went/goes | 4.3095 | -4.2978 | 8.6073 |
| pv_dev_p02 | took/takes | 4.7330 | -1.5748 | 6.3078 |
| pv_dev_p03 | made/makes | 4.3645 | -2.7300 | 7.0945 |
| pv_dev_p04 | left/leaves | 3.4679 | -2.9799 | 6.4479 |
| pv_dev_p05 | ran/runs | 5.1916 | -4.2362 | 9.4278 |
| pv_dev_p06 | gave/gives | 5.8016 | -3.2231 | 9.0247 |
| pv_dev_p07 | came/comes | 3.6243 | -3.8974 | 7.5216 |
| pv_dev_p08 | saw/sees | 4.5202 | -2.0439 | 6.5641 |
| pv_dev_p09 | had/has | 1.8995 | -3.1125 | 5.0120 |
| pv_dev_p10 | did/does | 4.0492 | -3.6765 | 7.7257 |

### Candidate screening

- Eligible candidates (active on >=7/10 positive dev prompts AND mean_pos >= 1.5): 13
- Ranking: filtered eligible candidates by mean_diff (pos-neg), then filled to 15 by mean_diff if needed.

### Top 15 candidate table

| latent_id | pct_pos_active | mean_pos | mean_neg | cohens_d | mean_dla | confound_same | confound_similar | dev_steer_shift_at_alpha10 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20311 | 90.0% | 4.701901 | 1.406754 | 1.982812 | 0.079279 | 1.968397 | 0.241894 | 0.253817 |
| 17119 | 80.0% | 1.945792 | 0.073730 | 1.619927 | 0.134435 | 0.000000 | 0.000000 | 0.194788 |
| 1786 | 100.0% | 4.816554 | 3.074315 | 1.479834 | 0.328324 | 6.599134 | 1.415980 | 0.370970 |
| 19093 | 80.0% | 6.562410 | 5.000440 | 0.364658 | 0.048902 | 7.056548 | 0.000000 | 0.127116 |
| 19016 | 80.0% | 1.604590 | 1.245525 | 0.301024 | 0.052691 | 0.678037 | 0.000000 | -0.001962 |
| 11898 | 90.0% | 1.636820 | 1.383121 | 0.221492 | -0.024122 | 0.189286 | 1.420615 | -0.041637 |
| 11744 | 100.0% | 1.997601 | 2.131879 | -0.102624 | -0.020190 | 0.905027 | 1.438573 | 0.034701 |
| 7698 | 100.0% | 4.882123 | 5.139169 | -0.257856 | -0.120119 | 4.287077 | 4.220182 | -0.028892 |
| 23743 | 100.0% | 2.644150 | 2.998768 | -0.495807 | -0.043751 | 2.368457 | 3.997231 | 0.040742 |
| 6863 | 100.0% | 3.673568 | 4.407442 | -1.070107 | -0.026575 | 3.427986 | 5.958945 | -0.018224 |
| 22763 | 80.0% | 1.963604 | 3.215287 | -0.671979 | -0.141845 | 0.406965 | 4.201224 | -0.014635 |
| 7198 | 100.0% | 4.884549 | 6.440621 | -1.450254 | -0.046641 | 5.639428 | 2.790680 | 0.063936 |
| 24418 | 90.0% | 1.560735 | 3.340680 | -1.636656 | 0.027138 | 2.904161 | 1.940562 | 0.064102 |
| 23245 | 50.0% | 2.443657 | 0.792375 | 0.585481 | 0.259548 | 0.000000 | 0.000000 | 0.350790 |
| 14260 | 30.0% | 1.125301 | 0.081712 | 0.772905 | 0.057078 | 1.560697 | 0.000000 | 0.176949 |

### Provisional selected latent

- latent_id: **20311**
- pct_pos_active: 90.0% (9/10)
- mean_pos: 4.701901
- mean_neg: 1.406754
- cohens_d: 1.982812
- mean_dla (per-prompt, own target/contrast): 0.079279
- DLA same-sign fraction: 0.8
- confound_same: 1.968397
- confound_similar: 0.241894
- dev_steer_shift_at_alpha10: 0.253817

#### Per-verb DLA consistency (selected latent)

| Token pair | Mean DLA |
|---|---:|
|  went vs  goes | 0.052397 |
|  took vs  takes | 0.201752 |
|  made vs  makes | 0.014626 |
|  left vs  leaves | -0.042027 |
|  ran vs  runs | 0.089145 |
|  gave vs  gives | 0.094646 |
|  came vs  comes | 0.108916 |
|  saw vs  sees | -0.036536 |
|  had vs  has | 0.182705 |
|  did vs  does | 0.127164 |

### Strength sweep (selected latent)

| Alpha | Mean logit-diff shift | Mean KL(baseline||steered) | n prompts |
|---:|---:|---:|---:|
| 5.0 | 0.132023 | 0.004811 | 20 |
| 10.0 | 0.253817 | 0.018430 | 20 |
| 15.0 | 0.368462 | 0.039789 | 20 |
| 20.0 | 0.478351 | 0.068178 | 20 |
| 30.0 | 0.690590 | 0.144356 | 20 |
| 40.0 | 0.896260 | 0.241944 | 20 |
| 50.0 | 1.087600 | 0.351322 | 20 |

### Side-by-side comparison (requested latents)

| latent_id | pct_pos_active | mean_pos | mean_neg | cohens_d | mean_dla | confound_same | confound_similar | steer@10 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20311 | 90.0% | 4.701901 | 1.406754 | 1.982812 | 0.079279 | 1.968397 | 0.241894 | 0.253817 |
| 1786 | 100.0% | 4.816554 | 3.074315 | 1.479834 | 0.328324 | 6.599134 | 1.415980 | 0.370970 |

#### Latent 20311 active / weak-zero dev examples

| Type | Prompt ID | Label | Activation | Text |
|---|---|---:|---:|---|
| active | pv_dev_p02_pos | positive | 7.045208 | Yesterday morning, the student |
| active | pv_dev_p10_pos | positive | 6.750392 | Yesterday afternoon, the worker |
| active | pv_dev_p05_pos | positive | 5.678734 | Yesterday afternoon, the athlete |
| weak/zero | pv_dev_p04_neg | negative | 0.000000 | Every morning, the train |
| weak/zero | pv_dev_p07_pos | positive | 0.000000 | Yesterday evening, the guest |
| weak/zero | pv_dev_p07_neg | negative | 0.000000 | Every evening, the guest |

#### Latent 20311 strength sweep

| Alpha | Mean logit-diff shift | Mean KL(baseline||steered) | n prompts |
|---:|---:|---:|---:|
| 5.0 | 0.132023 | 0.004811 | 20 |
| 10.0 | 0.253817 | 0.018430 | 20 |
| 15.0 | 0.368462 | 0.039789 | 20 |
| 20.0 | 0.478351 | 0.068178 | 20 |
| 30.0 | 0.690590 | 0.144356 | 20 |
| 40.0 | 0.896260 | 0.241944 | 20 |
| 50.0 | 1.087600 | 0.351322 | 20 |

#### Latent 1786 active / weak-zero dev examples

| Type | Prompt ID | Label | Activation | Text |
|---|---|---:|---:|---|
| active | pv_dev_p05_pos | positive | 7.493877 | Yesterday afternoon, the athlete |
| active | pv_dev_p03_pos | positive | 5.570312 | Yesterday evening, the chef |
| active | pv_dev_p09_pos | positive | 5.410404 | Yesterday morning, the child |
| weak/zero | pv_dev_p07_neg | negative | 0.978197 | Every evening, the guest |
| weak/zero | pv_dev_p06_neg | negative | 2.337866 | Every day, the teacher |
| weak/zero | pv_dev_p01_neg | negative | 2.454027 | Every day, the courier |

#### Latent 1786 strength sweep

| Alpha | Mean logit-diff shift | Mean KL(baseline||steered) | n prompts |
|---:|---:|---:|---:|
| 5.0 | 0.181704 | 0.006133 | 20 |
| 10.0 | 0.370970 | 0.022823 | 20 |
| 15.0 | 0.567942 | 0.048012 | 20 |
| 20.0 | 0.773728 | 0.080298 | 20 |
| 30.0 | 1.216723 | 0.163540 | 20 |
| 40.0 | 1.692848 | 0.272035 | 20 |
| 50.0 | 2.167041 | 0.412175 | 20 |

## obligation_vs_permission

### Baseline (dev pairs)

- Pairs: 10
- Positive logit_diff > 0: 10/10
- Negative logit_diff < 0: 8/10
- Mean gap (pos - neg): 3.3373
- Mean residual stream L2 norm (blocks.8.hook_resid_pre, pos -1): 98.8215

#### Per-pair baseline

| Pair | Target/Contrast | Pos LD | Neg LD | Gap |
|---|---|---:|---:|---:|
| op_dev_p01 | required/optional | 3.7330 | -0.4671 | 4.2000 |
| op_dev_p02 | required/optional | 3.6297 | -0.8809 | 4.5106 |
| op_dev_p03 | required/optional | 2.8215 | 0.1334 | 2.6882 |
| op_dev_p04 | required/optional | 3.6975 | -1.4021 | 5.0996 |
| op_dev_p05 | required/optional | 0.4478 | -1.6224 | 2.0701 |
| op_dev_p06 | required/optional | 1.5506 | -1.4938 | 3.0444 |
| op_dev_p07 | required/optional | 2.6078 | -0.4361 | 3.0439 |
| op_dev_p08 | required/optional | 1.7444 | -1.1962 | 2.9406 |
| op_dev_p09 | required/optional | 2.0422 | 0.0307 | 2.0115 |
| op_dev_p10 | required/optional | 1.9785 | -1.7857 | 3.7642 |

### Candidate screening

- Eligible candidates (active on >=7/10 positive dev prompts AND mean_pos >= 1.5): 13
- Ranking: filtered eligible candidates by mean_diff (pos-neg), then filled to 15 by mean_diff if needed.

### Top 15 candidate table

| latent_id | pct_pos_active | mean_pos | mean_neg | cohens_d | mean_dla | confound_same | confound_similar | dev_steer_shift_at_alpha10 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16557 | 90.0% | 3.482929 | 0.312480 | 1.748524 | 0.225510 | 1.877708 | 0.000000 | 0.152725 |
| 20191 | 70.0% | 2.591522 | 0.192035 | 1.042894 | -0.214409 | 1.175609 | 0.000000 | -0.148815 |
| 18987 | 80.0% | 2.371727 | 0.000000 | 1.305010 | 0.100065 | 0.580930 | 2.671579 | 0.286746 |
| 23402 | 70.0% | 2.362127 | 0.000000 | 1.109104 | 0.276058 | 1.132826 | 0.000000 | 0.428060 |
| 21496 | 100.0% | 3.025109 | 0.854595 | 1.630747 | 0.189791 | 1.791559 | 0.000000 | 0.617188 |
| 14412 | 70.0% | 2.667926 | 1.093092 | 0.750739 | -0.096149 | 1.282321 | 0.000000 | -0.025824 |
| 17764 | 100.0% | 2.799066 | 1.273206 | 1.538306 | 0.149776 | 1.228292 | 2.687873 | 0.609279 |
| 4175 | 80.0% | 2.233320 | 1.003103 | 0.902536 | -0.226219 | 1.388026 | 0.000000 | -0.101940 |
| 10852 | 70.0% | 1.574303 | 0.485225 | 0.852643 | 0.346022 | 0.670478 | 2.489976 | 0.362648 |
| 20304 | 90.0% | 2.188468 | 1.235138 | 0.585668 | 0.022531 | 2.316725 | 0.747959 | 0.046841 |
| 20411 | 100.0% | 15.309575 | 15.466591 | -0.059744 | 0.104943 | 12.599788 | 0.000000 | 0.052026 |
| 16145 | 100.0% | 12.835309 | 14.503229 | -0.701338 | -0.061989 | 13.951961 | 0.000000 | -0.260641 |
| 22153 | 100.0% | 3.223285 | 7.101274 | -1.277186 | -0.181026 | 3.939788 | 0.000000 | -0.139593 |
| 8545 | 50.0% | 1.354604 | 0.000000 | 0.886884 | 0.091115 | 0.000000 | 0.000000 | 0.525240 |
| 10262 | 50.0% | 1.364266 | 0.028425 | 1.095143 | 0.136027 | 0.350969 | 0.000000 | -0.278897 |

### Provisional selected latent

- latent_id: **16557**
- pct_pos_active: 90.0% (9/10)
- mean_pos: 3.482929
- mean_neg: 0.312480
- cohens_d: 1.748524
- mean_dla (per-prompt, own target/contrast): 0.225510
- DLA same-sign fraction: 1.0
- confound_same: 1.877708
- confound_similar: 0.000000
- dev_steer_shift_at_alpha10: 0.152725

#### Per-verb DLA consistency (selected latent)

| Token pair | Mean DLA |
|---|---:|
|  required vs  optional | 0.225510 |

### Strength sweep (selected latent)

| Alpha | Mean logit-diff shift | Mean KL(baseline||steered) | n prompts |
|---:|---:|---:|---:|
| 5.0 | 0.057021 | 0.011099 | 20 |
| 10.0 | 0.152725 | 0.044344 | 20 |
| 15.0 | 0.295854 | 0.098689 | 20 |
| 20.0 | 0.492692 | 0.172284 | 20 |
| 30.0 | 1.051645 | 0.368234 | 20 |
| 40.0 | 1.792288 | 0.611908 | 20 |
| 50.0 | 2.629401 | 0.879931 | 20 |

### Top candidate(s) sweep detail

#### Latent 16557

| Alpha | Mean logit-diff shift | Mean KL(baseline||steered) | n prompts |
|---:|---:|---:|---:|
| 5.0 | 0.057021 | 0.011099 | 20 |
| 10.0 | 0.152725 | 0.044344 | 20 |
| 15.0 | 0.295854 | 0.098689 | 20 |
| 20.0 | 0.492692 | 0.172284 | 20 |
| 30.0 | 1.051645 | 0.368234 | 20 |
| 40.0 | 1.792288 | 0.611908 | 20 |
| 50.0 | 2.629401 | 0.879931 | 20 |

#### Latent 20191

| Alpha | Mean logit-diff shift | Mean KL(baseline||steered) | n prompts |
|---:|---:|---:|---:|
| 5.0 | -0.088509 | 0.003863 | 20 |
| 10.0 | -0.148815 | 0.014735 | 20 |
| 15.0 | -0.186256 | 0.031630 | 20 |
| 20.0 | -0.205598 | 0.053672 | 20 |
| 30.0 | -0.206015 | 0.110168 | 20 |
| 40.0 | -0.176501 | 0.178775 | 20 |
| 50.0 | -0.135662 | 0.254949 | 20 |

#### Latent 18987

| Alpha | Mean logit-diff shift | Mean KL(baseline||steered) | n prompts |
|---:|---:|---:|---:|
| 5.0 | 0.136692 | 0.003998 | 20 |
| 10.0 | 0.286746 | 0.015258 | 20 |
| 15.0 | 0.444734 | 0.032830 | 20 |
| 20.0 | 0.606185 | 0.055909 | 20 |
| 30.0 | 0.925173 | 0.115805 | 20 |
| 40.0 | 1.220670 | 0.189828 | 20 |
| 50.0 | 1.478351 | 0.273268 | 20 |

## Freeze decision (provisional)

A provisional `data/frozen_config.json` was written for review. Do not run Stage 2 until this config is approved.
