# Mechanistic Investigation of Sparse Autoencoder Features in GPT-2 Small: Temporal Tense and Deontic Modality

**Model:** `gpt2-small` (GPT-2 Small) | **SAE:** `gpt2-small-res-jb` / `blocks.8.hook_resid_pre` (sae_lens / SAELens pretrained SAE)  
**Environment:** Python 3.13.14, PyTorch 2.15.0+cpu, TransformerLens 4.5.0, SAELens 6.57.1  
**Compute:** CPU-only (4 threads), Peak RSS 1907.52 MB, Stage 2 runtime 192.68 s (840 evaluation rows)  
**Frozen dataset SHA-256:** `ae2c9277d4304f12680322cbed1274ab4805ef96be1d04731c9334d47e31e543`  
**Config:** `data/frozen_config.json` (`approved:true`, locked before Stage 2; no test retuning)

---

## 1. Hypotheses and Experimental Protocol

This project investigates whether two SAE latents at `blocks.8.hook_resid_pre` in GPT-2 Small encode general linguistic distinctions and causally influence next-token predictions, or whether they mainly track surface lexical cues. The investigation follows a strict two-stage workflow: **Stage 1 (discovery + freeze, dev/dev_confound only)**, then a one-shot **Stage 2 (held-out test/unrelated evaluation)** and **Stage 3 (summaries/plots)** after the config was frozen.

### Features and hypotheses

* **Feature 1 — Past vs. Present (`past_vs_present`, latent `20311`, steer `s=25.0`, `2s=50.0`)**
  * *Hypothesis A (General temporal representation):* the latent encodes past-vs-present event framing across diverse verbs and temporal constructions.
  * *Hypothesis B (Surface cue detector):* the latent mainly detects explicit past markers (e.g., “yesterday”, “was”, `-ed` cues) and does not generalize.
  * *Distinguishing prediction:* under H_A, the latent should show causal steering effects on out-of-distribution (OOD) historical/habitual contrasts (Family B) with diverse irregular verbs, not only in-distribution adverbial contrasts (Family A).

* **Feature 2 — Obligation vs. Permission (`obligation_vs_permission`, latent `16557`, steer `s=20.0`, `2s=40.0`)**
  * *Hypothesis A (Deontic modality):* the latent encodes required/obligatory vs optional/permitted meaning regardless of exact surface wording.
  * *Hypothesis B (Modal/lexeme cue detector):* the latent tracks specific lexical cues (“must”, “policy”, etc.) or prompt priors, including non-deontic contexts.
  * *Distinguishing prediction:* under H_A, the latent should steer toward the obligation token on de-biased obligation prompts and generalize to OOD consequence-vs-discretion prompts (Family B), while dev confounds (same meaning / epistemic similar wording) remain controlled.

### Dataset and split design

All prompts are stored in `data/prompts.json` (106 total) and are <= 64 GPT-2 tokens. Programmatic checks (`pytest tests/test_integrity.py`, 8/8 passed) enforce: required fields/splits/labels, no cross-split duplicate prompt texts, valid single-token targets/contrasts, <=64 token length, and no Stage 2 before freeze.

| Feature | Dev pairs (pos/neg) | Dev confounds | Test Family A (in-dist) | Test Family B (OOD) | Test unrelated |
|---|---:|---:|---:|---:|---:|
| `past_vs_present` | 10 (20 prompts) | 8 (4 same-meaning, 4 similar-wording) | 5 pairs (10) | 5 pairs (10) | 10 (shared) |
| `obligation_vs_permission` | 10 (20 prompts) | 8 (4 same-meaning, 4 similar-wording) | 5 pairs (10) | 5 pairs (10) | 10 (shared) |

**Past-vs-present prompt design (per-prompt verb pairs).** Each matched pair uses the same sentence frame with only the temporal cue changed (e.g., “Yesterday...” vs “Every day...”) and scores a pair-specific single-token target/contrast verb. Examples:
- Dev: `Yesterday morning, the student` -> ` went` vs ` goes`; `Every morning, the student` -> same token pair.
- Test A (in-dist adverbial): `Last week, the windows` / `This week, the windows` (`were`/`are`).
- Test B (OOD historical/habitual): `In 1994, the novelist` / `In her routine, the novelist` (`wrote`/`writes`), `During the 1990 summit, the ambassador` / `During weekly briefings, the ambassador` (`spoke`/`speaks`).

**Obligation-vs-permission redesign (de-biased).** Initial obligation framings showed a 0/10 negative baseline / weak separation due GPT-2 prior and shared wording. A dev-only 3-way comparison (10 de-biased pairs) selected the token framing `required` vs `optional` (Option A): pos>0 10/10 (mean 2.43), neg<0 8/10 (mean -0.91), gap 3.34. Rejected options: `mandatory` vs `optional` (gap 2.23, below threshold) and de-biased `must` vs `can` (5/10 pos>0, gap 1.84). Final prompts use explicit obligation/law/contract cues for positives and explicit discretion/choice/voluntary phrasing for negatives (no policy/regulation/rule in dev negatives; OOD avoids mandatory/optional/required/policy/rule cues). Examples:
- Dev positive: `Under the building safety code, wearing a hard hat is` (`required`/`optional`).
- Dev negative: `Visitors can decide for themselves; bringing a camera is`.
- Test B OOD: `Missing the deadline triggers an automatic fine, so paying on time is` (positive) vs `There is no penalty either way, so paying early is` (negative).

### Intervention protocol and metrics

All interventions are applied at the last token position (`pos = -1`) on `blocks.8.hook_resid_pre`, preserving SAE reconstruction error:

- **No-change hook:** returns original residual `x_p` unchanged (max |delta logits| < 1e-5 sanity check).
- **Ablation:** `x'_p = x_p - a_i * W_dec[i]`.
- **Steering:** `x'_p = x_p + alpha * W_dec[i]`, `alpha in {s, 2s}`.
- **Norm-matched random control:** for every nonzero intervention and seeds `{0,1,2}`, add a random Gaussian vector scaled to exact `||delta x_p||_2` at the same layer/position.

Primary metrics (per prompt): logit difference `LD = logit(target) - logit(contrast)`, `delta_LD` vs baseline, KL(`baseline || intervened`) over full vocab, argmax changed. Pair-level effect is `delta_LD_pos - delta_LD_neg` (intact pair). Uncertainty is reported as 95% intact-pair cluster bootstrap CIs (`B=10000`, seed 42, resampling pair IDs with all conditions together). Stage 2 also reports control-adjusted pair-gap deltas (intervention minus norm-matched random control).

---

## 2. Stage 1 Dev Calibration and Feature Selection

Stage 1 loaded only `dev` + `dev_confound` rows and wrote `results/dev_report.md`, `results/candidate_log.json`, and a provisional/final `data/frozen_config.json`.

### 2.1 Past vs. Present

**Dev baseline (10 pairs, 10 distinct verb pairs):** 10/10 positive LD>0, 10/10 negative LD<0, mean gap **7.3733**; mean residual L2 norm **117.5031**.

| Pair | Target/Contrast | Pos LD | Neg LD | Gap |
|---|---|---:|---:|---:|
| pv_dev_p01 | went/goes | 4.310 | -4.298 | 8.607 |
| pv_dev_p02 | took/takes | 4.733 | -1.575 | 6.308 |
| pv_dev_p03 | made/makes | 4.365 | -2.730 | 7.095 |
| pv_dev_p04 | left/leaves | 3.468 | -2.980 | 6.448 |
| pv_dev_p05 | ran/runs | 5.192 | -4.236 | 9.428 |
| pv_dev_p06 | gave/gives | 5.802 | -3.223 | 9.025 |
| pv_dev_p07 | came/comes | 3.624 | -3.897 | 7.522 |
| pv_dev_p08 | saw/sees | 4.520 | -2.044 | 6.564 |
| pv_dev_p09 | had/has | 1.900 | -3.113 | 5.012 |
| pv_dev_p10 | did/does | 4.049 | -3.676 | 7.726 |

**Candidate screening:** 13 eligible latents (active on >=7/10 positive dev prompts and mean_pos >= 1.5). Selection rule (fixed in prompt3): require `cohens_d >= 1.0` and positive `dev_steer_shift_at_alpha10` (with fallback), score = `0.55*cohens_d + 0.25*diff + 0.10*max(steer@10,0) + 0.10*min(confound_same-similar,diff)` so confound cannot dominate.

**Side-by-side comparison (requested): latent 20311 vs 1786**

| latent | pct_pos_active | mean_pos | mean_neg | Cohen's d | mean DLA | confound_same | confound_similar | steer@10 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **20311 (selected)** | 90% | 4.702 | 1.407 | **1.983** | 0.079 | 1.968 | **0.242** | 0.254 |
| 1786 | 100% | 4.817 | 3.074 | 1.480 | 0.328 | 6.599 | 1.416 | 0.371 |

Latent 20311 was selected because it passes the strict separation rule and has much lower confound-similar activation; 1786 has larger DLA/steer but weaker separation (d<1.5) and high overlap/confound activation.

**20311 active / weak-zero dev examples (evidence):**

| Type | Prompt ID | Label | Activation | Text |
|---|---|---:|---:|---|
| active | pv_dev_p02_pos | positive | 7.045 | Yesterday morning, the student |
| active | pv_dev_p10_pos | positive | 6.750 | Yesterday afternoon, the worker |
| active | pv_dev_p05_pos | positive | 5.679 | Yesterday afternoon, the athlete |
| weak/zero | pv_dev_p04_neg | negative | 0.000 | Every morning, the train |
| weak/zero | pv_dev_p07_pos | positive | 0.000 | Yesterday evening, the guest |
| weak/zero | pv_dev_p07_neg | negative | 0.000 | Every evening, the guest |

Counterexample: `pv_dev_p07_pos` contains “Yesterday evening” but latent 20311 is inactive (0.0), indicating it is not a simple “yesterday” token detector.

**Per-verb DLA consistency (20311, per-prompt own token pair):** positive in 8/10 verb pairs, negative in 2/10 (`left/leaves` -0.042, `saw/sees` -0.037), mean DLA 0.079. This supports an indirect/partly distributed effect rather than a pure direct-unembedding shortcut.

**Strength sweep (20311, dev):** alpha 5/10/15/20/30/40/50 -> mean shift 0.132 / 0.254 / 0.368 / 0.478 / 0.691 / 0.896 / 1.088; KL 0.005 / 0.018 / 0.040 / 0.068 / 0.144 / 0.242 / 0.351.

### 2.2 Obligation vs. Permission

**Dev baseline (10 pairs, de-biased required/optional):** 10/10 positive LD>0, **8/10 negative LD<0**, mean gap **3.3373**; mean residual L2 norm **98.8215**.

| Pair | Target/Contrast | Pos LD | Neg LD | Gap |
|---|---|---:|---:|---:|
| op_dev_p01 | required/optional | 3.733 | -0.467 | 4.200 |
| op_dev_p02 | required/optional | 3.630 | -0.881 | 4.511 |
| op_dev_p03 | required/optional | 2.822 | 0.133 | 2.688 |
| op_dev_p04 | required/optional | 3.697 | -1.402 | 5.100 |
| op_dev_p05 | required/optional | 0.448 | -1.622 | 2.070 |
| op_dev_p06 | required/optional | 1.551 | -1.494 | 3.044 |
| op_dev_p07 | required/optional | 2.608 | -0.436 | 3.044 |
| op_dev_p08 | required/optional | 1.744 | -1.196 | 2.941 |
| op_dev_p09 | required/optional | 2.042 | 0.031 | 2.011 |
| op_dev_p10 | required/optional | 1.979 | -1.786 | 3.764 |

**Candidate screening:** 13 eligible latents. Top strict candidate was **16557** (d=1.749, mean_dla=0.226, steer@10=+0.153, confound_similar=0.0). It was preferred over nearby candidates with negative DLA/steer (20191) or high confound-similar activation (18987, confound_similar=2.672).

**16557 active / weak-zero dev examples (evidence):**

| Type | Prompt ID | Label | Activation | Text |
|---|---|---:|---:|---|
| active | op_dev_p01_pos | positive | 7.790 | Under the building safety code, wearing a hard hat is |
| active | op_dev_p02_pos | positive | 6.432 | By law, showing a photo ID at the entrance is |
| active | op_dev_p07_pos | positive | 5.098 | Under the airline's safety directive, fastening seat belts is |
| weak/zero | op_dev_p01_neg | negative | 0.000 | Visitors can decide for themselves; bringing a camera is |
| weak/zero | op_dev_p03_neg | negative | 0.000 | Guests may choose freely; leaving a tip is |
| weak/zero | op_dev_p04_neg | negative | 0.000 | Each attendee can decide on their own; bringing a laptop is |

**Strength sweep (16557, dev):** alpha 5/10/15/20/30/40/50 -> mean shift 0.057 / 0.153 / 0.296 / 0.493 / 1.052 / 1.792 / 2.629; KL 0.011 / 0.044 / 0.099 / 0.172 / 0.368 / 0.612 / 0.880. This shows a strong nonlinear steerability curve, motivating a moderate frozen `s=20`.

**Frozen config (locked before Stage 2):** `approved=true`; `past_vs_present` latent 20311 (`s=25`, `2s=50`); `obligation_vs_permission` latent 16557 (`s=20`, `2s=40`); hook `blocks.8.hook_resid_pre`, position `-1`; prompts SHA-256 verified.

---

## 3. Stage 2 Results (Held-Out Test, One-Shot; No Retuning)

Stage 2 was run once after freeze: `python src/02_evaluate_and_analyze.py` on held-out `test` + `unrelated` splits only (840 rows total). Stage 3 (`python src/03_plot_and_summarize.py`) produced summary CSVs and figures.

### 3.1 Feature 1 — Past vs. Present (latent 20311)

**Test per-label effects (mean delta logit-diff vs baseline; 95% bootstrap CI; KL and argmax over n prompts):**

| Family | Label | Condition | Δ logit-diff [95% CI] | Random control [95% CI] | Mean KL | Argmax flip | n |
|---|---|---|---:|---:|---:|---:|---:|
| A in-dist | pos | ablation | -0.130 [-0.222, -0.038] | -0.022 [-0.038, -0.006] | 0.0017 | 0.00 | 5 |
| A in-dist | pos | steer 1s | +0.699 [+0.470, +0.996] | -0.270 [-0.377, -0.157] | 0.082 | 0.20 | 5 |
| A in-dist | pos | steer 2s | +0.936 [+0.485, +1.410] | -0.791 [-1.029, -0.546] | 0.386 | 0.40 | 5 |
| A in-dist | neg | ablation | -0.035 [-0.065, -0.004] | -0.010 [-0.035, +0.009] | 0.0005 | 0.00 | 5 |
| A in-dist | neg | steer 1s | +0.604 [+0.279, +0.953] | -0.068 [-0.274, +0.132] | 0.068 | 0.00 | 5 |
| A in-dist | neg | steer 2s | +1.230 [+0.685, +1.775] | +0.031 [-0.403, +0.455] | 0.315 | 0.20 | 5 |
| B OOD | pos | ablation | -0.033 [-0.059, -0.007] | -0.008 [-0.017, -0.001] | 0.0006 | 0.00 | 5 |
| B OOD | pos | steer 1s | +0.619 [+0.133, +1.024] | -0.266 [-0.417, -0.102] | 0.147 | 0.40 | 5 |
| B OOD | pos | steer 2s | +0.838 [-0.096, +1.588] | -0.714 [-0.997, -0.414] | 0.551 | 0.40 | 5 |
| B OOD | neg | ablation | -0.030 [-0.057, -0.004] | -0.018 [-0.045, +0.004] | 0.0014 | 0.00 | 5 |
| B OOD | neg | steer 1s | +0.475 [+0.095, +0.805] | -0.232 [-0.495, +0.018] | 0.127 | 0.20 | 5 |
| B OOD | neg | steer 2s | +0.958 [+0.224, +1.540] | -0.281 [-0.752, +0.179] | 0.374 | 0.40 | 5 |

**Intact-pair gap effects (pos-neg delta; control-adjusted = intervention minus norm-matched random control):**

| Family | Condition | Gap delta [95% CI] | Control-adjusted gap delta [95% CI] | n pairs |
|---|---|---:|---:|---:|
| A in-dist | ablation | -0.096 [-0.157, -0.031] | **-0.084 [-0.145, -0.024]** | 5 |
| A in-dist | steer 1s | +0.095 [-0.006, +0.226] | **+0.296 [+0.044, +0.607]** | 5 |
| A in-dist | steer 2s | -0.295 [-0.482, -0.078] | **+0.526 [+0.033, +1.169]** | 5 |
| B OOD | ablation | -0.003 [-0.021, +0.012] | -0.013 [-0.027, +0.001] | 5 |
| B OOD | steer 1s | +0.145 [-0.047, +0.468] | **+0.177 [+0.015, +0.419]** | 5 |
| B OOD | steer 2s | -0.119 [-0.449, +0.390] | **+0.312 [+0.071, +0.615]** | 5 |

**Plots (Stage 3):**

![Past vs Present - test label deltas](results/figures/past_vs_present_test_label_deltas.png)

![Past vs Present - pair gap effects](results/figures/past_vs_present_pair_gap_effects.png)

![Past vs Present - unrelated KL](results/figures/past_vs_present_unrelated_kl.png)

**Interpretation (evidence-based):**
- **Steerability generalizes (supports H_A).** Steering 20311 increases target-vs-contrast logit difference for past-tense targets in both in-distribution and OOD families; control-adjusted pair-gap deltas are positive in all four steer cells.
- **Random controls matter.** Raw norm-matched random controls often push the logit difference negative (especially on positives), so raw gap deltas can look negative at 2s while control-adjusted gaps remain positive. This is why control-adjusted reporting is necessary.
- **Ablation is modest/partial.** Ablation shows a small but CI-bounded negative effect in Family A (control-adjusted -0.084) and is near-null in OOD Family B (-0.013, CI crosses 0). This indicates 20311 is not the sole carrier of the behavior (redundancy/distributed representation).
- **Indirect mechanism.** Dev mean DLA (0.079) is much smaller than the observed steer shift, consistent with an effect mediated through downstream layers rather than only direct unembedding.

### 3.2 Feature 2 — Obligation vs. Permission (latent 16557)

**Test per-label effects:**

| Family | Label | Condition | Δ logit-diff [95% CI] | Random control [95% CI] | Mean KL | Argmax flip | n |
|---|---|---|---:|---:|---:|---:|---:|
| A in-dist | pos | ablation | -0.022 [-0.062, +0.012] | -0.058 [-0.091, -0.029] | 0.0050 | 0.00 | 5 |
| A in-dist | pos | steer 1s | +0.373 [+0.087, +0.656] | -0.225 [-0.337, -0.108] | 0.152 | 0.60 | 5 |
| A in-dist | pos | steer 2s | +1.490 [+0.933, +1.952] | -0.353 [-0.584, -0.115] | 0.501 | 0.60 | 5 |
| A in-dist | neg | ablation | -0.001 [-0.003, 0.000] | -0.005 [-0.011, 0.000] | 0.0002 | 0.00 | 5 |
| A in-dist | neg | steer 1s | +0.236 [-0.079, +0.552] | -0.298 [-0.399, -0.206] | 0.180 | 0.20 | 5 |
| A in-dist | neg | steer 2s | +1.578 [+1.012, +2.154] | -0.408 [-0.582, -0.247] | 0.684 | 1.00 | 5 |
| B OOD | pos | ablation | -0.001 [-0.004, 0.000] | -0.001 [-0.003, 0.000] | 0.0000 | 0.00 | 5 |
| B OOD | pos | steer 1s | +0.661 [+0.410, +0.872] | -0.246 [-0.341, -0.149] | 0.146 | 0.20 | 5 |
| B OOD | pos | steer 2s | +2.122 [+1.768, +2.452] | -0.350 [-0.531, -0.165] | 0.581 | 0.60 | 5 |
| B OOD | neg | ablation | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.0000 | 0.00 | 5 |
| B OOD | neg | steer 1s | -0.013 [-0.157, +0.131] | -0.398 [-0.496, -0.300] | 0.147 | 0.40 | 5 |
| B OOD | neg | steer 2s | +0.924 [+0.603, +1.184] | -0.574 [-0.754, -0.389] | 0.613 | 0.80 | 5 |

**Intact-pair gap effects:**

| Family | Condition | Gap delta [95% CI] | Control-adjusted gap delta [95% CI] | n pairs |
|---|---|---:|---:|---:|
| A in-dist | ablation | -0.021 [-0.059, +0.012] | +0.032 [-0.019, +0.108] | 5 |
| A in-dist | steer 1s | +0.138 [-0.249, +0.522] | +0.065 [-0.279, +0.434] | 5 |
| A in-dist | steer 2s | -0.087 [-0.718, +0.587] | -0.141 [-0.757, +0.474] | 5 |
| B OOD | ablation | -0.001 [-0.004, 0.000] | +0.0001 [0.0000, 0.0003] | 5 |
| B OOD | steer 1s | +0.673 [+0.453, +0.894] | **+0.521 [+0.253, +0.790]** | 5 |
| B OOD | steer 2s | +1.198 [+0.840, +1.557] | **+0.973 [+0.509, +1.459]** | 5 |

**Plots (Stage 3):**

![Obligation vs Permission - test label deltas](results/figures/obligation_vs_permission_test_label_deltas.png)

![Obligation vs Permission - pair gap effects](results/figures/obligation_vs_permission_pair_gap_effects.png)

![Obligation vs Permission - unrelated KL](results/figures/obligation_vs_permission_unrelated_kl.png)

**Interpretation (evidence-based):**
- **Strong sufficiency / steerability.** 16557 steering strongly increases `required` vs `optional` logit difference, especially at 2s, in both families. OOD Family B shows clear control-adjusted pair-gap increases (+0.522 / +0.973).
- **Family A pair-gap is ambiguous despite large per-label shifts.** At 2s in Family A, both pos and neg shift strongly in the same direction (+1.49 and +1.58), so the pair gap does not improve (control-adjusted -0.141, CI crosses 0). This is a main-effect/offset issue, not absence of causal effect.
- **Ablation is null/near-null.** Ablation deltas are ~0 across families (and 0.000 in OOD neg), indicating the latent is not necessary for normal model behavior on these prompts under natural activations.
- **Verdict:** steerable deontic direction with limited normal-use necessity; evidence is stronger for causal controllability than for “the model uses this latent as its main obligation circuit”.

---

## 4. Specificity / Unrelated Controls

Held-out unrelated prompts (n=10) were factual controls (no tense/obligation target manipulation). 

| Feature | Condition | Mean KL(baseline||cond) | Argmax changed rate | n |
|---|---|---:|---:|---:|
| past_vs_present | baseline / no_change / ablation | 0.000000 | 0.000 | 10 |
| past_vs_present | random_control_ablation | 0.000000 | 0.000 | 30 |
| past_vs_present | steer_1s | 0.061600 | 0.200 | 10 |
| past_vs_present | random_control_steer_1s | 0.038766 | 0.167 | 30 |
| past_vs_present | steer_2s | 0.293847 | 0.300 | 10 |
| past_vs_present | random_control_steer_2s | 0.168619 | 0.300 | 30 |
| obligation_vs_permission | baseline / no_change / ablation | 0.000000 | 0.000 | 10 |
| obligation_vs_permission | random_control_ablation | 0.000000 | 0.000 | 30 |
| obligation_vs_permission | steer_1s | 0.041866 | 0.200 | 10 |
| obligation_vs_permission | random_control_steer_1s | 0.024648 | 0.100 | 30 |
| obligation_vs_permission | steer_2s | 0.257000 | 0.400 | 10 |
| obligation_vs_permission | random_control_steer_2s | 0.103322 | 0.233 | 30 |

Ablation is perfectly specific on unrelated prompts (KL 0, no argmax flips). Steering introduces nonzero off-target distribution shift; at 1s this is modest and close to norm-matched random controls, while at 2s it is larger (roughly ~1.7x-2.5x random-control KL), so high-strength steering is not fully specific.

---

## 5. Synthesis, Limitations, and Reproducibility

### Synthesis (association vs. steerability vs. normal use)

| Feature (latent) | Association (dev/confounds) | Steerability (sufficiency) | Ablation necessity (normal use) | Overall |
|---|---|---|---|---|
| Past vs Present (20311) | Strong (d=1.98, 10/10 & 10/10 baseline, low confound_similar) | Strong, generalizes to OOD Family B (positive control-adjusted pair gaps) | Modest in Family A, near-null in OOD Family B | Steerable temporal feature; partially redundant/distributed |
| Obligation vs Permission (16557) | Good after de-biasing (d=1.75, 10/10 & 8/10 baseline, confound_similar 0) | Strong at 2s (large per-label and OOD pair-gap gains) | Null/near-null in both families | Steerable deontic direction; not necessary in normal forward pass |

### Limitations

1. **Small test sample (n=5 pairs per family):** bootstrap CIs are wide; subtle ablation effects are underpowered.
2. **Single-layer, single-latent scope:** only `blocks.8.hook_resid_pre` latent was intervened; null ablation does not rule out distributed or backup representations (hydra effect) elsewhere.
3. **Model priors / prompt sensitivity:** GPT-2 Small has strong priors (e.g., `required` over `optional`, past-tense narrative bias), which required careful de-biasing and limits claim strength.
4. **Steering side effects at high alpha:** 2s steering changes unrelated outputs (KL/argmax flips above random controls), so causal steerability is not equivalent to clean/specific editing.
5. **No generation-quality/human evaluation:** evaluation is logit/argmax/KL-based on controlled prompts, not long-form behavioral evaluation.

### Reproducibility

Commands (CPU-only):
```bash
pip install -r requirements.txt
python -m pytest tests/test_integrity.py -v
python src/01_discover_and_freeze.py   # dev + dev_confound only
python src/02_evaluate_and_analyze.py  # one-shot held-out test + unrelated
python src/03_plot_and_summarize.py     # summaries + figures
```

Evidence artifacts produced:
- `results/dev_report.md` (dev baselines, candidate tables, 20311 vs 1786 comparison, sweeps)
- `data/frozen_config.json` (locked config; approved true)
- `results/combined_results.csv` / `results/combined_results.json` (840 rows)
- `results/summary_by_feature_split_family_label.csv`, `results/summary_pair_effects.csv`, `results/summary.md`
- `results/hardware_runtime.json` (CPU runtime/RSS)
- `results/figures/*.png` (6 plots)

All results reported above are taken directly from these artifacts.
