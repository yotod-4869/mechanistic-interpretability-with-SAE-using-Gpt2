# Stage 3 Summary

Generated from `results/combined_results.csv`.

## Pair-gap effects (test, control-adjusted, 95% bootstrap CI)

| Feature | Family | Condition | Gap delta | Control-adjusted gap delta | n pairs |
|---|---|---|---:|---:|---:|
| obligation_vs_permission | in_dist_debiased | ablation | -0.0214 [-0.0593, 0.0124] | 0.0315 [-0.0191, 0.1075] | 5 |
| obligation_vs_permission | in_dist_debiased | steer_1s | 0.1379 [-0.2486, 0.5224] | 0.0650 [-0.2789, 0.4342] | 5 |
| obligation_vs_permission | in_dist_debiased | steer_2s | -0.0865 [-0.7181, 0.5872] | -0.1413 [-0.7573, 0.4735] | 5 |
| obligation_vs_permission | ood_consequence_discretion | ablation | -0.0013 [-0.0039, 0.0000] | 0.0001 [0.0000, 0.0003] | 5 |
| obligation_vs_permission | ood_consequence_discretion | steer_1s | 0.6735 [0.4533, 0.8936] | 0.5215 [0.2532, 0.7904] | 5 |
| obligation_vs_permission | ood_consequence_discretion | steer_2s | 1.1976 [0.8399, 1.5566] | 0.9728 [0.5091, 1.4592] | 5 |
| past_vs_present | in_dist_adverbial | ablation | -0.0959 [-0.1574, -0.0311] | -0.0844 [-0.1447, -0.0239] | 5 |
| past_vs_present | in_dist_adverbial | steer_1s | 0.0947 [-0.0062, 0.2256] | 0.2963 [0.0437, 0.6073] | 5 |
| past_vs_present | in_dist_adverbial | steer_2s | -0.2954 [-0.4818, -0.0780] | 0.5255 [0.0330, 1.1693] | 5 |
| past_vs_present | ood_historical_habitual | ablation | -0.0028 [-0.0208, 0.0121] | -0.0129 [-0.0265, 0.0006] | 5 |
| past_vs_present | ood_historical_habitual | steer_1s | 0.1445 [-0.0469, 0.4681] | 0.1774 [0.0155, 0.4189] | 5 |
| past_vs_present | ood_historical_habitual | steer_2s | -0.1192 [-0.4493, 0.3905] | 0.3121 [0.0709, 0.6154] | 5 |

## Unrelated KL (mean)

| Feature | Condition | Mean KL | Argmax changed rate |
|---|---|---:|---:|
| obligation_vs_permission | ablation | -0.000000 | 0.000 |
| obligation_vs_permission | baseline | 0.000000 | 0.000 |
| obligation_vs_permission | no_change | -0.000000 | 0.000 |
| obligation_vs_permission | random_control_ablation | -0.000000 | 0.000 |
| obligation_vs_permission | random_control_steer_1s | 0.024648 | 0.100 |
| obligation_vs_permission | random_control_steer_2s | 0.103322 | 0.233 |
| obligation_vs_permission | steer_1s | 0.041866 | 0.200 |
| obligation_vs_permission | steer_2s | 0.257000 | 0.400 |
| past_vs_present | ablation | -0.000000 | 0.000 |
| past_vs_present | baseline | 0.000000 | 0.000 |
| past_vs_present | no_change | -0.000000 | 0.000 |
| past_vs_present | random_control_ablation | -0.000000 | 0.000 |
| past_vs_present | random_control_steer_1s | 0.038766 | 0.167 |
| past_vs_present | random_control_steer_2s | 0.168619 | 0.300 |
| past_vs_present | steer_1s | 0.061600 | 0.200 |
| past_vs_present | steer_2s | 0.293847 | 0.300 |
