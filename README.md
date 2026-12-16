# SAE Feature Investigation (GPT-2 Small)

Clean, reproducible research repo for an SAE feature investigation on:
- Model: `gpt2-small` (HookedTransformer / TransformerLens)
- SAE: `gpt2-small-res-jb`, `blocks.8.hook_resid_pre` (SAE Lens)
- Device: CPU-only

## Research integrity (two-stage workflow)
This repo is intentionally split into two stages:
- **Stage 1 (discovery, dev-only):** loads only `dev` + `dev_confound` splits, ranks candidate SAE latents, runs a small dev-only steering sweep, and writes a provisional `data/frozen_config.json`.
- **Stage 2 (evaluation, frozen):** loads `data/frozen_config.json` and evaluates only `test` + `unrelated` splits. **Do not run Stage 2 until the frozen config is reviewed/approved.**
- **Stage 3 (summaries/plots):** reads `results/combined_results.csv` and writes summary tables/figures.

The held-out `test` and `unrelated` splits must remain untouched until Stage 1 results are reviewed.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# CPU torch (adjust index URL for your platform if needed)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## One-command reproduction (Stage 1 only)
```bash
./.venv/bin/python -m pytest tests/test_integrity.py -q && ./.venv/bin/python src/01_discover_and_freeze.py
```

## Stage 2 (only after approval)
1. Review `results/dev_report.md` and `data/frozen_config.json`.
2. Set `"approved": true` in `data/frozen_config.json` (after review).
3. Run:
```bash
./.venv/bin/python src/02_evaluate_and_analyze.py
```

## Stage 3 (after Stage 2)
```bash
./.venv/bin/python src/03_plot_and_summarize.py
```

## Outputs
- `results/environment.json` - exact Python/library versions and platform info
- `results/candidate_log.json` - full Stage 1 candidate table
- `results/dev_report.md` - human-readable Stage 1 report
- `data/frozen_config.json` - provisional/frozen feature config (includes SHA-256 of prompts.json)
- `results/combined_results.csv` / `results/combined_results.json` - Stage 2 per-prompt results (one combined export)
- `results/hardware_runtime.json` - Stage 2 runtime/device/memory info
- `results/summary_by_feature_split_family_label.csv` - Stage 3 grouped summary
- `results/summary_pair_effects.csv` - intact-pair bootstrap effects
- `results/figures/` - plots

## Notes
- CPU-only by design (`torch.set_num_threads(4)`, small evaluation footprint).
- Interventions preserve SAE reconstruction error at `blocks.8.hook_resid_pre`, position `-1`.
- Random controls are norm-matched to the exact feature perturbation norm (3 seeds).

## Acknowledgements
- TransformerLens / SAE Lens maintainers and open-source contributors.
- (Add course/staff/dataset acknowledgements here.)
