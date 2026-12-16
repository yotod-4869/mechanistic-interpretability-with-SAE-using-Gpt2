"""Stage 2: evaluate frozen feature on test + unrelated splits.

Runs only after frozen_config.json is reviewed/approved.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (              
    HOOK_NAME,
    bootstrap_intact_pairs,
    feature_decoder_norm,
    filter_prompts,
    get_single_token_id,
    group_by_pair,
    kl_baseline_intervened,
    load_model_and_sae,
    load_prompts,
    mean,
    run_baseline,
    run_with_intervention,
    save_json,
    set_determinism,
    sha256_file,
    random_control_for_intervention,
)

NONZERO_INTERVENTIONS = ["ablation", "steer_1s", "steer_2s"]
RANDOM_SEEDS = [0, 1, 2]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-unapproved", action="store_true", help="Allow running even if frozen_config.approved is false (for debugging only).")
    ap.add_argument("--batch-size", type=int, default=4, help="Informational; evaluation runs per-prompt for hook simplicity.")
    return ap.parse_args()


def ensure_approved(cfg: Dict[str, Any], allow_unapproved: bool) -> None:
    if cfg.get("approved") is True:
        return
    if allow_unapproved:
        print("WARNING: running with unapproved frozen_config.json because --allow-unapproved was set.")
        return
    raise SystemExit(
        "frozen_config.json is not approved. Review results/dev_report.md, set approved=true, then rerun. "
        "Use --allow-unapproved only for local debugging."
    )


def condition_specs(s_base: float) -> List[Dict[str, Any]]:
    return [
        {"condition": "baseline", "mode": "baseline", "alpha": 0.0},
        {"condition": "no_change", "mode": "no_change", "alpha": 0.0},
        {"condition": "ablation", "mode": "ablation", "alpha": 0.0},
        {"condition": "steer_1s", "mode": "steer", "alpha": 1.0 * s_base},
        {"condition": "steer_2s", "mode": "steer", "alpha": 2.0 * s_base},
    ]


def eval_prompt(model, sae, prompt: Dict[str, Any], feature_cfg: Dict[str, Any], s_base: float) -> List[Dict[str, Any]]:
    text = prompt["text"]
                                                                                                   
    target_token = prompt.get("target_token") or feature_cfg["target_token"]
    contrast_token = prompt.get("contrast_token") or feature_cfg["contrast_token"]
    target_id = get_single_token_id(model, target_token)
    contrast_id = get_single_token_id(model, contrast_token)
    feature_id = int(feature_cfg["feature_id"])

    base_logits = run_baseline(model, text)
    base_ld = float((base_logits[0, -1, target_id] - base_logits[0, -1, contrast_id]).item())
    base_prob_target = float(torch.softmax(base_logits[0, -1, :].float(), dim=-1)[target_id].item())
    base_prob_contrast = float(torch.softmax(base_logits[0, -1, :].float(), dim=-1)[contrast_id].item())

    rows: List[Dict[str, Any]] = []
                            
    rows.append({
        "condition": "baseline",
        "is_random_control": False,
        "random_seed": None,
        "control_for": None,
        "alpha": 0.0,
        "logit_diff": base_ld,
        "delta_logit_diff_vs_baseline": 0.0,
        "target_logprob": float(torch.log_softmax(base_logits[0, -1, :].float(), dim=-1)[target_id].item()),
        "contrast_logprob": float(torch.log_softmax(base_logits[0, -1, :].float(), dim=-1)[contrast_id].item()),
        "target_prob": base_prob_target,
        "contrast_prob": base_prob_contrast,
        "kl_baseline_to_condition": 0.0,
        "argmax_changed": False,
        "perturbation_norm": 0.0,
    })

                   
    norm_by_condition: Dict[str, float] = {}
    for spec in condition_specs(s_base):
        cond = spec["condition"]
        if cond == "baseline":
            continue
        logits, meta = run_with_intervention(
            model=model, sae=sae, text=text, feature_id=feature_id,
            mode=spec["mode"], alpha=spec["alpha"], pos=-1,
        )
        ld = float((logits[0, -1, target_id] - logits[0, -1, contrast_id]).item())
        kl = kl_baseline_intervened(base_logits, logits)
        probs = torch.softmax(logits[0, -1, :].float(), dim=-1)
        logprobs = torch.log_softmax(logits[0, -1, :].float(), dim=-1)
        row = {
            "condition": cond,
            "is_random_control": False,
            "random_seed": None,
            "control_for": None,
            "alpha": float(spec["alpha"]),
            "logit_diff": ld,
            "delta_logit_diff_vs_baseline": ld - base_ld,
            "target_logprob": float(logprobs[target_id].item()),
            "contrast_logprob": float(logprobs[contrast_id].item()),
            "target_prob": float(probs[target_id].item()),
            "contrast_prob": float(probs[contrast_id].item()),
            "kl_baseline_to_condition": kl["kl_baseline_to_intervened"],
            "argmax_changed": kl["argmax_changed"],
            "perturbation_norm": float(meta["perturbation_norm"]),
        }
        rows.append(row)
        if cond in NONZERO_INTERVENTIONS:
            norm_by_condition[cond] = float(meta["perturbation_norm"])

                                                        
    for cond in NONZERO_INTERVENTIONS:
        norm = norm_by_condition.get(cond, 0.0)
        for seed in RANDOM_SEEDS:
            logits, meta = random_control_for_intervention(model=model, text=text, norm=norm, seed=seed, pos=-1)
            ld = float((logits[0, -1, target_id] - logits[0, -1, contrast_id]).item())
            kl = kl_baseline_intervened(base_logits, logits)
            probs = torch.softmax(logits[0, -1, :].float(), dim=-1)
            logprobs = torch.log_softmax(logits[0, -1, :].float(), dim=-1)
            rows.append({
                "condition": f"random_control_{cond}",
                "is_random_control": True,
                "random_seed": seed,
                "control_for": cond,
                "alpha": 0.0,
                "logit_diff": ld,
                "delta_logit_diff_vs_baseline": ld - base_ld,
                "target_logprob": float(logprobs[target_id].item()),
                "contrast_logprob": float(logprobs[contrast_id].item()),
                "target_prob": float(probs[target_id].item()),
                "contrast_prob": float(probs[contrast_id].item()),
                "kl_baseline_to_condition": kl["kl_baseline_to_intervened"],
                "argmax_changed": kl["argmax_changed"],
                "perturbation_norm": float(meta["perturbation_norm"]),
            })

                            
    for r in rows:
        r.update({
            "feature": feature_cfg["name"],
            "feature_id": feature_id,
            "prompt_id": prompt["prompt_id"],
            "pair_id": prompt.get("pair_id"),
            "split": prompt["split"],
            "family": prompt.get("family"),
            "label": prompt["label"],
            "text": prompt["text"],
            "target_token": target_token,
            "contrast_token": contrast_token,
            "s_base": s_base,
        })
    return rows


def main() -> None:
    args = parse_args()
    set_determinism(seed=42, num_threads=4)
    data_dir = ROOT / "data"
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((data_dir / "frozen_config.json").read_text(encoding="utf-8"))
    ensure_approved(cfg, args.allow_unapproved)

    prompts_path = data_dir / "prompts.json"
    prompts_sha = sha256_file(prompts_path)
    if cfg.get("prompts_sha256") != prompts_sha:
        raise SystemExit(
            f"prompts.json SHA-256 mismatch. frozen_config={cfg.get('prompts_sha256')} current={prompts_sha}. "
            "Refreeze or restore prompts.json."
        )

    all_prompts = load_prompts(prompts_path)
                                        
    eval_prompts = [p for p in all_prompts if p["split"] in {"test", "unrelated"}]

    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss / (1024 * 1024)
    t0 = time.perf_counter()

    model, sae_bundle = load_model_and_sae(
        model_name=cfg.get("model_name", "gpt2-small"),
        release=cfg.get("release", "gpt2-small-res-jb"),
        sae_id=cfg.get("sae_id", HOOK_NAME),
        device="cpu",
    )
    sae = sae_bundle.sae

    all_rows: List[Dict[str, Any]] = []
    peak_rss = rss_before

    for feature_name, feature_cfg in cfg["features"].items():
        fc = dict(feature_cfg)
        fc["name"] = feature_name
                                                                                                    
        s_base = float(fc.get("s_base_mean_positive_dev_activation", 10.0))
                              
        test_rows = [p for p in eval_prompts if p["split"] == "test" and p["feature"] == feature_name]
        unrelated_rows = [p for p in eval_prompts if p["split"] == "unrelated"]
        if len(test_rows) != 20:
            raise AssertionError(f"Expected 20 test prompts for {feature_name}, got {len(test_rows)}")
        if len(unrelated_rows) != 10:
            raise AssertionError(f"Expected 10 unrelated prompts, got {len(unrelated_rows)}")

        print(f"Evaluating feature={feature_name} feature_id={fc['feature_id']} on test+unrelated...")
        for prompt in test_rows + unrelated_rows:
            rows = eval_prompt(model, sae, prompt, fc, s_base)
            all_rows.extend(rows)
            rss = process.memory_info().rss / (1024 * 1024)
            if rss > peak_rss:
                peak_rss = rss

    elapsed = time.perf_counter() - t0
    rss_after = process.memory_info().rss / (1024 * 1024)

    df = pd.DataFrame(all_rows)
    csv_path = results_dir / "combined_results.csv"
    json_path = results_dir / "combined_results.json"
    df.to_csv(csv_path, index=False)
    save_json(json_path, {
        "meta": {
            "stage": 2,
            "frozen_config": cfg,
            "prompts_sha256": prompts_sha,
            "n_rows": len(all_rows),
        },
        "rows": all_rows,
    })

    hardware = {
        "device": "cpu",
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads() if hasattr(torch, "get_num_interop_threads") else None,
        "batch_size": args.batch_size,
        "peak_rss_mb": peak_rss,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "wall_clock_seconds": elapsed,
        "n_rows": len(all_rows),
        "n_features": len(cfg["features"]),
    }
    save_json(results_dir / "hardware_runtime.json", hardware)

    print("=== Stage 2 complete ===")
    print(f"Rows: {len(all_rows)}")
    print(f"Wrote: {csv_path}")
    print(f"Wrote: {json_path}")
    print(f"Wrote: {results_dir / 'hardware_runtime.json'}")
    print(json.dumps(hardware, indent=2))


if __name__ == "__main__":
    main()
