"""Stage 3: summarize and plot Stage 2 results.

Reads results/combined_results.csv and writes summary tables + figures.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import bootstrap_intact_pairs, save_json              

NONZERO = ["ablation", "steer_1s", "steer_2s"]
RANDOM_FOR = {
    "ablation": "random_control_ablation",
    "steer_1s": "random_control_steer_1s",
    "steer_2s": "random_control_steer_2s",
}


def mean_ci(series: pd.Series, n_boot: int = 10000, seed: int = 42) -> Dict[str, float]:
    arr = series.dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    boots = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[boots].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "n": int(arr.size),
    }


def summarize_groups(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["feature", "split", "family", "label", "condition", "is_random_control", "control_for"]
    for keys, g in df.groupby(group_cols, dropna=False):
        rec = {c: v for c, v in zip(group_cols, keys)}
        for metric in ["logit_diff", "delta_logit_diff_vs_baseline", "kl_baseline_to_condition", "perturbation_norm"]:
            s = mean_ci(g[metric])
            rec[f"{metric}_mean"] = s["mean"]
            rec[f"{metric}_ci_low"] = s["ci_low"]
            rec[f"{metric}_ci_high"] = s["ci_high"]
        rec["argmax_changed_rate"] = float(g["argmax_changed"].astype(float).mean()) if len(g) else np.nan
        rec["n"] = int(len(g))
        rows.append(rec)
    return pd.DataFrame(rows)


def pair_effect_table(df: pd.DataFrame) -> pd.DataFrame:
                                                                                                                            
    rows = []
    test_df = df[(df["split"] == "test") & (df["label"].isin(["positive", "negative"]))].copy()
    for (feature, family), gf in test_df.groupby(["feature", "family"]):
                            
        pair_ids = sorted(gf["pair_id"].dropna().unique().tolist())
                                               
        pair_records = []
        for pid in pair_ids:
            gp = gf[gf["pair_id"] == pid]
            pos = gp[gp["label"] == "positive"]
            neg = gp[gp["label"] == "negative"]
            if pos.empty or neg.empty:
                continue
            rec = {"pair_id": pid}
                                                                                                                
            for cond in ["baseline", "no_change", "ablation", "steer_1s", "steer_2s",
                         "random_control_ablation", "random_control_steer_1s", "random_control_steer_2s"]:
                ps = pos[pos["condition"] == cond]
                ns = neg[neg["condition"] == cond]
                if ps.empty or ns.empty:
                    continue
                                                                                                      
                                                
                pos_gap_base = float(pos[pos["condition"] == "baseline"]["logit_diff"].mean())
                neg_gap_base = float(neg[neg["condition"] == "baseline"]["logit_diff"].mean())
                base_gap = pos_gap_base - neg_gap_base
                pos_v = float(ps["logit_diff"].mean())
                neg_v = float(ns["logit_diff"].mean())
                gap = pos_v - neg_v
                rec[f"{cond}_gap"] = gap
                rec[f"{cond}_gap_delta"] = gap - base_gap
                rec[f"{cond}_pos_delta"] = float(ps["delta_logit_diff_vs_baseline"].mean())
                rec[f"{cond}_neg_delta"] = float(ns["delta_logit_diff_vs_baseline"].mean())
            pair_records.append(rec)

        if not pair_records:
            continue

        def boot_gap_delta(cond_name: str):
            def stat(sample):
                vals = [r.get(f"{cond_name}_gap_delta") for r in sample]
                vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
                return float(np.mean(vals)) if vals else float("nan")
            return bootstrap_intact_pairs(pair_records, stat, n_boot=10000, seed=42)

        for cond in NONZERO:
            est = boot_gap_delta(cond)
            ctrl_cond = RANDOM_FOR[cond]
            ctrl_est = boot_gap_delta(ctrl_cond)
                                                                                                                            
            def adjusted_stat(sample):
                vals = []
                for r in sample:
                    a = r.get(f"{cond}_gap_delta")
                    b = r.get(f"{ctrl_cond}_gap_delta")
                    if a is None or b is None:
                        continue
                    if isinstance(a, float) and math.isnan(a):
                        continue
                    if isinstance(b, float) and math.isnan(b):
                        continue
                    vals.append(float(a) - float(b))
                return float(np.mean(vals)) if vals else float("nan")

            adj = bootstrap_intact_pairs(pair_records, adjusted_stat, n_boot=10000, seed=42)
            rows.append({
                "feature": feature,
                "split": "test",
                "family": family,
                "condition": cond,
                "control_condition": ctrl_cond,
                "n_pairs": len(pair_records),
                "gap_delta_mean": est["mean"],
                "gap_delta_ci_low": est["ci_low"],
                "gap_delta_ci_high": est["ci_high"],
                "control_gap_delta_mean": ctrl_est["mean"],
                "control_gap_delta_ci_low": ctrl_est["ci_low"],
                "control_gap_delta_ci_high": ctrl_est["ci_high"],
                "control_adjusted_gap_delta_mean": adj["mean"],
                "control_adjusted_gap_delta_ci_low": adj["ci_low"],
                "control_adjusted_gap_delta_ci_high": adj["ci_high"],
            })
    return pd.DataFrame(rows)


def plot_pair_effects(pair_df: pd.DataFrame, out_dir: Path) -> None:
    if pair_df.empty:
        return
    for feature, g in pair_df.groupby("feature"):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        families = list(g["family"].unique())
        conds = NONZERO
        x = np.arange(len(families))
        width = 0.22
        for i, cond in enumerate(conds):
            sub = g[g["condition"] == cond].set_index("family").reindex(families)
            means = sub["control_adjusted_gap_delta_mean"].to_numpy(dtype=float)
            lows = means - sub["control_adjusted_gap_delta_ci_low"].to_numpy(dtype=float)
            highs = sub["control_adjusted_gap_delta_ci_high"].to_numpy(dtype=float) - means
            ax.bar(x + i * width, means, width=width, label=cond)
            ax.errorbar(x + i * width, means, yerr=[lows, highs], fmt='none', ecolor='black', capsize=3, linewidth=1)
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_xticks(x + width)
        ax.set_xticklabels(families, rotation=15, ha='right')
        ax.set_ylabel("Control-adjusted gap delta (pos-neg logit diff)")
        ax.set_title(f"{feature}: control-adjusted pair gap effects (95% bootstrap CI)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{feature}_pair_gap_effects.png", dpi=200)
        plt.close(fig)


def plot_unrelated_kl(df: pd.DataFrame, out_dir: Path) -> None:
    unr = df[(df["split"] == "unrelated") & (df["label"] == "unrelated")].copy()
    if unr.empty:
        return
    for feature, g in unr.groupby("feature"):
                                                  
        conds = ["no_change", "ablation", "steer_1s", "steer_2s",
                 "random_control_ablation", "random_control_steer_1s", "random_control_steer_2s"]
        gg = g[g["condition"].isin(conds)]
        stats = gg.groupby("condition")["kl_baseline_to_condition"].agg(['mean', 'std', 'count']).reindex(conds)
        means = stats['mean'].fillna(0).to_numpy(dtype=float)
        errs = (stats['std'].fillna(0) / np.sqrt(stats['count'].clip(lower=1))).to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.bar(np.arange(len(conds)), means, yerr=errs, capsize=3)
        ax.set_xticks(np.arange(len(conds)))
        ax.set_xticklabels(conds, rotation=25, ha='right')
        ax.set_ylabel("KL(baseline || condition)")
        ax.set_title(f"{feature}: unrelated-split side effects (mean ± SEM)")
        fig.tight_layout()
        fig.savefig(out_dir / f"{feature}_unrelated_kl.png", dpi=200)
        plt.close(fig)


def plot_dev_style_effects(df: pd.DataFrame, out_dir: Path) -> None:
                                                                
    test_df = df[(df["split"] == "test") & (df["label"].isin(["positive", "negative"]))]
    if test_df.empty:
        return
    for feature, gf in test_df.groupby("feature"):
        conds = ["ablation", "steer_1s", "steer_2s"]
        labels = ["positive", "negative"]
        families = sorted(gf["family"].unique())
        fig, axes = plt.subplots(1, len(families), figsize=(5 * len(families), 4.5), sharey=True)
        if len(families) == 1:
            axes = [axes]
        for ax, family in zip(axes, families):
            sub = gf[gf["family"] == family]
            x = np.arange(len(conds))
            width = 0.35
            for i, label in enumerate(labels):
                means = []
                errs = []
                for cond in conds:
                    vals = sub[(sub["label"] == label) & (sub["condition"] == cond)]["delta_logit_diff_vs_baseline"]
                    means.append(float(vals.mean()) if len(vals) else 0.0)
                    errs.append(float(vals.std() / max(1, math.sqrt(len(vals)))) if len(vals) else 0.0)
                ax.bar(x + i * width, means, width=width, yerr=errs, capsize=3, label=label)
            ax.axhline(0, color='black', linewidth=0.8)
            ax.set_xticks(x + width / 2)
            ax.set_xticklabels(conds)
            ax.set_title(family)
            ax.set_xlabel("Condition")
        axes[0].set_ylabel("Delta logit diff vs baseline")
        axes[-1].legend()
        fig.suptitle(f"{feature}: test-split delta logit diff by label")
        fig.tight_layout()
        fig.savefig(out_dir / f"{feature}_test_label_deltas.png", dpi=200)
        plt.close(fig)


def main() -> None:
    results_dir = ROOT / "results"
    csv_path = results_dir / "combined_results.csv"
    if not csv_path.exists():
        raise SystemExit(f"Missing {csv_path}. Run Stage 2 first.")

    df = pd.read_csv(csv_path)
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize_groups(df)
    summary_path = results_dir / "summary_by_feature_split_family_label.csv"
    summary.to_csv(summary_path, index=False)

    pair_df = pair_effect_table(df)
    pair_path = results_dir / "summary_pair_effects.csv"
    pair_df.to_csv(pair_path, index=False)

    plot_pair_effects(pair_df, out_dir)
    plot_unrelated_kl(df, out_dir)
    plot_dev_style_effects(df, out_dir)

                                
    lines = ["# Stage 3 Summary", ""]
    lines.append("Generated from `results/combined_results.csv`.")
    lines.append("")
    if not pair_df.empty:
        lines.append("## Pair-gap effects (test, control-adjusted, 95% bootstrap CI)")
        lines.append("")
        lines.append("| Feature | Family | Condition | Gap delta | Control-adjusted gap delta | n pairs |")
        lines.append("|---|---|---|---:|---:|---:|")
        for _, r in pair_df.iterrows():
            lines.append(
                f"| {r['feature']} | {r['family']} | {r['condition']} | "
                f"{r['gap_delta_mean']:.4f} [{r['gap_delta_ci_low']:.4f}, {r['gap_delta_ci_high']:.4f}] | "
                f"{r['control_adjusted_gap_delta_mean']:.4f} [{r['control_adjusted_gap_delta_ci_low']:.4f}, {r['control_adjusted_gap_delta_ci_high']:.4f}] | {int(r['n_pairs'])} |"
            )
        lines.append("")
                           
    unr = df[(df['split'] == 'unrelated') & (df['label'] == 'unrelated')]
    if not unr.empty:
        lines.append("## Unrelated KL (mean)")
        lines.append("")
        lines.append("| Feature | Condition | Mean KL | Argmax changed rate |")
        lines.append("|---|---|---:|---:|")
        for (feature, condition), g in unr.groupby(['feature', 'condition']):
            lines.append(f"| {feature} | {condition} | {g['kl_baseline_to_condition'].mean():.6f} | {g['argmax_changed'].astype(float).mean():.3f} |")
        lines.append("")

    (results_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    save_json(results_dir / "summary_meta.json", {
        "summary_csv": str(summary_path),
        "pair_effects_csv": str(pair_path),
        "figures_dir": str(out_dir),
        "n_rows_input": int(len(df)),
    })

    print("=== Stage 3 complete ===")
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {pair_path}")
    print(f"Wrote: {results_dir / 'summary.md'}")
    print(f"Wrote figures to: {out_dir}")


if __name__ == "__main__":
    main()
