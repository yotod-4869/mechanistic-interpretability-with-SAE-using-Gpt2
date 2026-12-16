"""Stage 1: discovery and freeze (dev + dev_confound only)."""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (              
    HOOK_NAME,
    cohens_d,
    direct_logit_attribution,
    feature_decoder_norm,
    filter_prompts,
    get_all_sae_acts_at_pos,
    get_environment_info,
    get_single_token_id,
    group_by_pair,
    kl_baseline_intervened,
    load_model_and_sae,
    load_prompts,
    mean,
    per_prompt_dla,
    run_baseline,
    run_with_intervention,
    save_json,
    score_prompt_logit_diff,
    set_determinism,
    sha256_file,
    get_resid_pre_at_pos,
)

FEATURES = ["past_vs_present", "obligation_vs_permission"]
ALPHAS = [5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0]


def assert_dev_only(prompts: List[Dict[str, Any]]) -> None:
    bad = [p["prompt_id"] for p in prompts if p["split"] not in {"dev", "dev_confound"}]
    if bad:
        raise AssertionError(f"Stage 1 loaded non-dev prompts: {bad[:5]}")
    splits = sorted({p["split"] for p in prompts})
    if "test" in splits or "unrelated" in splits:
        raise AssertionError(f"Forbidden splits present: {splits}")


def baseline_pair_report(model, dev_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pairs = group_by_pair([p for p in dev_rows if p["label"] in {"positive", "negative"}])
    details = []
    pos_ok = 0
    neg_ok = 0
    gaps = []
    for pair_id, recs in sorted(pairs.items()):
        pos = recs["positive"]
        neg = recs["negative"]
        pos_score = score_prompt_logit_diff(model, pos["text"], pos["target_token"], pos["contrast_token"])
        neg_score = score_prompt_logit_diff(model, neg["text"], neg["target_token"], neg["contrast_token"])
        pos_ld = pos_score["logit_diff"]
        neg_ld = neg_score["logit_diff"]
        gap = pos_ld - neg_ld
        gaps.append(gap)
        if pos_ld > 0:
            pos_ok += 1
        if neg_ld < 0:
            neg_ok += 1
        details.append({
            "pair_id": pair_id,
            "pos_prompt_id": pos["prompt_id"],
            "neg_prompt_id": neg["prompt_id"],
            "pos_target": pos["target_token"],
            "pos_contrast": pos["contrast_token"],
            "neg_target": neg["target_token"],
            "neg_contrast": neg["contrast_token"],
            "pos_logit_diff": pos_ld,
            "neg_logit_diff": neg_ld,
            "gap_pos_minus_neg": gap,
        })
    n = len(pairs)
    return {
        "n_pairs": n,
        "positive_logit_diff_gt_0": pos_ok,
        "negative_logit_diff_lt_0": neg_ok,
        "positive_accuracy": pos_ok / n if n else None,
        "negative_accuracy": neg_ok / n if n else None,
        "mean_gap_pos_minus_neg": mean(gaps),
        "pairs": details,
    }


def mean_resid_l2(model, prompts: List[Dict[str, Any]], pos: int = -1) -> float:
    vals = []
    for p in prompts:
        resid = get_resid_pre_at_pos(model, p["text"], pos=pos, hook_name=HOOK_NAME)
        vals.append(float(torch.linalg.vector_norm(resid.float()).item()))
    return mean(vals)


def rank_candidates(model, sae, dev_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pos_rows = [p for p in dev_rows if p["label"] == "positive"]
    neg_rows = [p for p in dev_rows if p["label"] == "negative"]
    pos_acts = torch.stack([get_all_sae_acts_at_pos(model, sae, p["text"]) for p in pos_rows])
    neg_acts = torch.stack([get_all_sae_acts_at_pos(model, sae, p["text"]) for p in neg_rows])

    mean_pos = pos_acts.mean(dim=0)
    mean_neg = neg_acts.mean(dim=0)
    diff = mean_pos - mean_neg

    pos_np = pos_acts.numpy()
    neg_np = neg_acts.numpy()
    pos_var = pos_np.var(axis=0, ddof=1)
    neg_var = neg_np.var(axis=0, ddof=1)
    pooled = np.sqrt(((pos_np.shape[0] - 1) * pos_var + (neg_np.shape[0] - 1) * neg_var) / (pos_np.shape[0] + neg_np.shape[0] - 2))
    pooled = np.where(pooled == 0, np.nan, pooled)
    d = (pos_np.mean(axis=0) - neg_np.mean(axis=0)) / pooled
    d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)

    pct_pos_active = (pos_np > 0.0).mean(axis=0)            
    eligible = np.where((pct_pos_active >= 0.7) & (pos_np.mean(axis=0) >= 1.5))[0]
                                
    eligible_sorted = eligible[np.argsort(-diff.numpy()[eligible])]
    top_ids = eligible_sorted[:15].tolist()

                                                                  
    if len(top_ids) < 15:
        extra = torch.topk(diff, k=min(50, diff.numel())).indices.tolist()
        for fid in extra:
            if fid not in top_ids:
                top_ids.append(fid)
            if len(top_ids) >= 15:
                break

    candidates = []
    for fid in top_ids:
        candidates.append({
            "latent_id": int(fid),
            "feature_id": int(fid),
            "pct_pos_active": float(pct_pos_active[fid]),
            "n_pos_active": int((pos_np[:, fid] > 0.0).sum()),
            "n_pos": int(pos_np.shape[0]),
            "mean_pos": float(mean_pos[fid].item()),
            "mean_neg": float(mean_neg[fid].item()),
            "mean_diff_pos_minus_neg": float(diff[fid].item()),
            "cohens_d": float(d[fid]),
            "eligible_pre_rank": bool((pct_pos_active[fid] >= 0.7) and (float(mean_pos[fid].item()) >= 1.5)),
        })
    return {
        "n_pos": len(pos_rows),
        "n_neg": len(neg_rows),
        "candidates": candidates,
        "eligible_count": int(len(eligible)),
        "pos_acts": pos_acts,
        "neg_acts": neg_acts,
    }


def score_confounds(model, sae, conf_rows: List[Dict[str, Any]], feature_id: int) -> Dict[str, Any]:
    same = [p for p in conf_rows if p["label"] == "confound_same_meaning"]
    sim = [p for p in conf_rows if p["label"] == "confound_similar_wording"]
    same_acts = [float(get_all_sae_acts_at_pos(model, sae, p["text"])[feature_id].item()) for p in same]
    sim_acts = [float(get_all_sae_acts_at_pos(model, sae, p["text"])[feature_id].item()) for p in sim]
    return {
        "confound_same": mean(same_acts),
        "confound_similar": mean(sim_acts),
        "same_meaning_mean_activation": mean(same_acts),
        "similar_wording_mean_activation": mean(sim_acts),
        "same_meaning_minus_similar_wording": (mean(same_acts) - mean(sim_acts)) if same_acts and sim_acts else None,
        "same_meaning_acts": same_acts,
        "similar_wording_acts": sim_acts,
    }


def per_prompt_dla_for_feature(model, sae, feature_id: int, dev_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
                                                                              
    eval_rows = [p for p in dev_rows if p["label"] in {"positive", "negative"}]
    res = per_prompt_dla(sae, model, feature_id, eval_rows)
                                                                     
    vals = [x["dla"] for x in res["items"]]
    mean_dla = res["mean_dla"]
    sign = 0.0 if mean_dla == 0 else (1.0 if mean_dla > 0 else -1.0)
    same_sign = sum(1 for v in vals if (v == 0 and sign == 0) or (v > 0 and sign > 0) or (v < 0 and sign < 0))
    by_token_pair = {}
    for item in res["items"]:
        key = f"{item['target_token']} vs {item['contrast_token']}"
        by_token_pair.setdefault(key, []).append(item["dla"])
    by_token_pair_mean = {k: mean(v) for k, v in by_token_pair.items()}
    return {
        "mean_dla": mean_dla,
        "same_sign_fraction": (same_sign / len(vals)) if vals else None,
        "per_prompt": res["items"],
        "per_token_pair_mean": by_token_pair_mean,
    }


def steer_shift_at_alpha(model, sae, dev_rows: List[Dict[str, Any]], feature_id: int, alpha: float) -> float:
    eval_rows = [p for p in dev_rows if p["label"] in {"positive", "negative"}]
    shifts = []
    for p in eval_rows:
        base = run_baseline(model, p["text"])
        tid = get_single_token_id(model, p["target_token"])
        cid = get_single_token_id(model, p["contrast_token"])
        base_ld = float((base[0, -1, tid] - base[0, -1, cid]).item())
        steered, _ = run_with_intervention(model=model, sae=sae, text=p["text"], feature_id=feature_id, mode="steer", alpha=alpha, pos=-1)
        steered_ld = float((steered[0, -1, tid] - steered[0, -1, cid]).item())
        shifts.append(steered_ld - base_ld)
    return mean(shifts)


def strength_sweep(model, sae, dev_rows: List[Dict[str, Any]], feature_id: int, alphas: List[float]) -> List[Dict[str, Any]]:
    eval_rows = [p for p in dev_rows if p["label"] in {"positive", "negative"}]
    out = []
    for alpha in alphas:
        shifts = []
        kls = []
        for p in eval_rows:
            base_logits = run_baseline(model, p["text"])
            tid = get_single_token_id(model, p["target_token"])
            cid = get_single_token_id(model, p["contrast_token"])
            base_ld = float((base_logits[0, -1, tid] - base_logits[0, -1, cid]).item())
            steered_logits, _ = run_with_intervention(model=model, sae=sae, text=p["text"], feature_id=feature_id, mode="steer", alpha=alpha, pos=-1)
            steered_ld = float((steered_logits[0, -1, tid] - steered_logits[0, -1, cid]).item())
            shifts.append(steered_ld - base_ld)
            kls.append(kl_baseline_intervened(base_logits, steered_logits)["kl_baseline_to_intervened"])
        out.append({
            "alpha": alpha,
            "mean_logit_diff_shift": mean(shifts),
            "mean_kl_baseline_to_intervened": mean(kls),
            "n_prompts": len(eval_rows),
        })
    return out


def build_report(feature_reports: List[Dict[str, Any]], env: Dict[str, Any], prompts_sha: str) -> str:
    lines = []
    lines.append("# Stage 1 Dev Report (provisional, recalibrated)")
    lines.append("")
    lines.append("This report is generated from dev + dev_confound only. Test and unrelated splits were not loaded.")
    lines.append("")
    lines.append(f"- prompts.json SHA-256: `{prompts_sha}`")
    lines.append(f"- Python: `{env.get('python_version','').split()[0]}`")
    lines.append(f"- torch: `{env.get('torch_version')}` | transformer_lens: `{env.get('transformer_lens_version')}` | sae_lens: `{env.get('sae_lens_version')}`")
    lines.append("")
    for fr in feature_reports:
        lines.append(f"## {fr['feature']}")
        lines.append("")
        b = fr["baseline"]
        lines.append("### Baseline (dev pairs)")
        lines.append("")
        lines.append(f"- Pairs: {b['n_pairs']}")
        lines.append(f"- Positive logit_diff > 0: {b['positive_logit_diff_gt_0']}/{b['n_pairs']}")
        lines.append(f"- Negative logit_diff < 0: {b['negative_logit_diff_lt_0']}/{b['n_pairs']}")
        lines.append(f"- Mean gap (pos - neg): {b['mean_gap_pos_minus_neg']:.4f}")
        lines.append(f"- Mean residual stream L2 norm (blocks.8.hook_resid_pre, pos -1): {fr['mean_resid_l2_norm']:.4f}")
        lines.append("")
        lines.append("#### Per-pair baseline")
        lines.append("")
        lines.append("| Pair | Target/Contrast | Pos LD | Neg LD | Gap |")
        lines.append("|---|---|---:|---:|---:|")
        for p in b["pairs"]:
            lines.append(f"| {p['pair_id']} | {p['pos_target'].strip()}/{p['pos_contrast'].strip()} | {p['pos_logit_diff']:.4f} | {p['neg_logit_diff']:.4f} | {p['gap_pos_minus_neg']:.4f} |")
        lines.append("")
        lines.append("### Candidate screening")
        lines.append("")
        lines.append(f"- Eligible candidates (active on >=7/10 positive dev prompts AND mean_pos >= 1.5): {fr['eligible_count']}")
        lines.append("- Ranking: filtered eligible candidates by mean_diff (pos-neg), then filled to 15 by mean_diff if needed.")
        lines.append("")
        lines.append("### Top 15 candidate table")
        lines.append("")
        lines.append("| latent_id | pct_pos_active | mean_pos | mean_neg | cohens_d | mean_dla | confound_same | confound_similar | dev_steer_shift_at_alpha10 |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c in fr["candidates"][:15]:
            lines.append(
                f"| {c['latent_id']} | {c['pct_pos_active']*100:.1f}% | {c['mean_pos']:.6f} | {c['mean_neg']:.6f} | {c['cohens_d']:.6f} | {c['mean_dla']:.6f} | {c['confound_same']:.6f} | {c['confound_similar']:.6f} | {c['dev_steer_shift_at_alpha10']:.6f} |"
            )
        lines.append("")
        lines.append("### Provisional selected latent")
        lines.append("")
        c = fr["selected_candidate"]
        lines.append(f"- latent_id: **{c['latent_id']}**")
        lines.append(f"- pct_pos_active: {c['pct_pos_active']*100:.1f}% ({c['n_pos_active']}/{c['n_pos']})")
        lines.append(f"- mean_pos: {c['mean_pos']:.6f}")
        lines.append(f"- mean_neg: {c['mean_neg']:.6f}")
        lines.append(f"- cohens_d: {c['cohens_d']:.6f}")
        lines.append(f"- mean_dla (per-prompt, own target/contrast): {c['mean_dla']:.6f}")
        lines.append(f"- DLA same-sign fraction: {c['dla_same_sign_fraction']}")
        lines.append(f"- confound_same: {c['confound_same']:.6f}")
        lines.append(f"- confound_similar: {c['confound_similar']:.6f}")
        lines.append(f"- dev_steer_shift_at_alpha10: {c['dev_steer_shift_at_alpha10']:.6f}")
        lines.append("")
        lines.append("#### Per-verb DLA consistency (selected latent)")
        lines.append("")
        lines.append("| Token pair | Mean DLA |")
        lines.append("|---|---:|")
        for k,v in c["per_token_pair_mean_dla"].items():
            lines.append(f"| {k} | {v:.6f} |")
        lines.append("")
        lines.append("### Strength sweep (selected latent)")
        lines.append("")
        lines.append("| Alpha | Mean logit-diff shift | Mean KL(baseline||steered) | n prompts |")
        lines.append("|---:|---:|---:|---:|")
        for row in fr["strength_sweep"]:
            lines.append(f"| {row['alpha']:.1f} | {row['mean_logit_diff_shift']:.6f} | {row['mean_kl_baseline_to_intervened']:.6f} | {row['n_prompts']} |")
        lines.append("")

        if fr.get("compare_latents"):
            lines.append("### Side-by-side comparison (requested latents)")
            lines.append("")
            lines.append("| latent_id | pct_pos_active | mean_pos | mean_neg | cohens_d | mean_dla | confound_same | confound_similar | steer@10 |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for c in fr["compare_latents"]:
                lines.append(f"| {c['latent_id']} | {c['pct_pos_active']*100:.1f}% | {c['mean_pos']:.6f} | {c['mean_neg']:.6f} | {c['cohens_d']:.6f} | {c['mean_dla']:.6f} | {c['confound_same']:.6f} | {c['confound_similar']:.6f} | {c['dev_steer_shift_at_alpha10']:.6f} |")
            lines.append("")
            for c in fr["compare_latents"]:
                lines.append(f"#### Latent {c['latent_id']} active / weak-zero dev examples")
                lines.append("")
                lines.append("| Type | Prompt ID | Label | Activation | Text |")
                lines.append("|---|---|---:|---:|---|")
                for ex in c.get("active_examples", []):
                    lines.append(f"| active | {ex['prompt_id']} | {ex['label']} | {ex['activation']:.6f} | {ex['text'].replace('|','/')} |")
                for ex in c.get("weak_or_zero_examples", []):
                    lines.append(f"| weak/zero | {ex['prompt_id']} | {ex['label']} | {ex['activation']:.6f} | {ex['text'].replace('|','/')} |")
                lines.append("")
                lines.append(f"#### Latent {c['latent_id']} strength sweep")
                lines.append("")
                lines.append("| Alpha | Mean logit-diff shift | Mean KL(baseline||steered) | n prompts |")
                lines.append("|---:|---:|---:|---:|")
                for row in c.get("sweep", []):
                    lines.append(f"| {row['alpha']:.1f} | {row['mean_logit_diff_shift']:.6f} | {row['mean_kl_baseline_to_intervened']:.6f} | {row['n_prompts']} |")
                lines.append("")

        if fr["feature"] == "obligation_vs_permission" and fr.get("top_candidates_detail"):
            lines.append("### Top candidate(s) sweep detail")
            lines.append("")
            for c in fr["top_candidates_detail"]:
                lines.append(f"#### Latent {c['latent_id']}")
                lines.append("")
                lines.append("| Alpha | Mean logit-diff shift | Mean KL(baseline||steered) | n prompts |")
                lines.append("|---:|---:|---:|---:|")
                for row in c.get("sweep", []):
                    lines.append(f"| {row['alpha']:.1f} | {row['mean_logit_diff_shift']:.6f} | {row['mean_kl_baseline_to_intervened']:.6f} | {row['n_prompts']} |")
                lines.append("")
    lines.append("## Freeze decision (provisional)")
    lines.append("")
    lines.append("A provisional `data/frozen_config.json` was written for review. Do not run Stage 2 until this config is approved.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    set_determinism(seed=42, num_threads=4)
    data_dir = ROOT / "data"
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    prompts_path = data_dir / "prompts.json"
    all_prompts = load_prompts(prompts_path)

    stage1_prompts = [p for p in all_prompts if p["split"] in {"dev", "dev_confound"}]
    assert_dev_only(stage1_prompts)
    assert not any(p["split"] in {"test", "unrelated"} for p in stage1_prompts)

    env = get_environment_info()
    save_json(results_dir / "environment.json", env)

    model, sae_bundle = load_model_and_sae(
        model_name="gpt2-small",
        release="gpt2-small-res-jb",
        sae_id=HOOK_NAME,
        device="cpu",
    )
    sae = sae_bundle.sae

    prompts_sha = sha256_file(prompts_path)
    candidate_log: Dict[str, Any] = {
        "meta": {
            "stage": 1,
            "recalibrated": True,
            "model_name": "gpt2-small",
            "release": "gpt2-small-res-jb",
            "sae_id": HOOK_NAME,
            "hook_name": HOOK_NAME,
            "position_rule": "last_token (index -1)",
            "prompts_sha256": prompts_sha,
            "splits_loaded": sorted({p["split"] for p in stage1_prompts}),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "alphas": ALPHAS,
            "candidate_filter": "active_on_>=7/10_positive_dev_prompts AND mean_pos>=1.5",
        },
        "features": {},
    }

    feature_reports = []
    frozen_features = {}

    for name in FEATURES:
        dev_rows = filter_prompts(stage1_prompts, feature=name, split="dev")
        conf_rows = filter_prompts(stage1_prompts, feature=name, split="dev_confound")
        if len(dev_rows) != 20:
            raise AssertionError(f"Expected 20 dev rows for {name}, got {len(dev_rows)}")
        if len(conf_rows) != 8:
            raise AssertionError(f"Expected 8 dev_confound rows for {name}, got {len(conf_rows)}")

        baseline = baseline_pair_report(model, dev_rows)
        resid_l2 = mean_resid_l2(model, dev_rows, pos=-1)
        ranking = rank_candidates(model, sae, dev_rows)
        candidates = ranking["candidates"]

        for c in candidates:
            fid = c["feature_id"]
            conf = score_confounds(model, sae, conf_rows, fid)
            c.update(conf)
            dla_info = per_prompt_dla_for_feature(model, sae, fid, dev_rows)
            c["mean_dla"] = dla_info["mean_dla"]
            c["dla_same_sign_fraction"] = dla_info["same_sign_fraction"]
            c["per_token_pair_mean_dla"] = dla_info["per_token_pair_mean"]
            c["per_prompt_dla"] = dla_info["per_prompt"]
            c["decoder_norm"] = feature_decoder_norm(sae, fid)
            c["dev_steer_shift_at_alpha10"] = steer_shift_at_alpha(model, sae, dev_rows, fid, alpha=10.0)

                                                                                          
                                                                                                 
        eligible = [c for c in candidates if c.get("eligible_pre_rank")]
        strict = [c for c in eligible if c["cohens_d"] >= 1.0 and c["dev_steer_shift_at_alpha10"] > 0]
        pool = strict if strict else [c for c in eligible if c["cohens_d"] >= 1.0] or eligible or candidates
        def score(c):
            return (
                0.55 * c["cohens_d"] +
                0.25 * c["mean_diff_pos_minus_neg"] +
                0.10 * max(c["dev_steer_shift_at_alpha10"], 0.0) +
                0.10 * min(c["confound_same"] - c["confound_similar"], c["mean_diff_pos_minus_neg"])                            
            )
        selected = max(pool, key=score)
        selected = dict(selected)
        selected["selection_rule"] = "strict filter cohens_d>=1.0 and steer@10>0 (fallback cohens_d>=1.0 then eligible); score=0.55*cohens_d+0.25*diff+0.10*max(steer@10,0)+0.10*min(confound_same-similar,diff)"

        sweep = strength_sweep(model, sae, dev_rows, selected["feature_id"], ALPHAS)

                                                                         
        compare_latents = []
        if name == "past_vs_present":
            for fid in [20311, 1786]:
                                               
                cand = next((c for c in candidates if c["feature_id"] == fid), None)
                if cand is None:
                                            
                    conf = score_confounds(model, sae, conf_rows, fid)
                    dla_info = per_prompt_dla_for_feature(model, sae, fid, dev_rows)
                    cand = {
                        "latent_id": fid, "feature_id": fid,
                        "pct_pos_active": float((ranking["pos_acts"][:, fid].numpy() > 0).mean()),
                        "n_pos_active": int((ranking["pos_acts"][:, fid].numpy() > 0).sum()),
                        "n_pos": int(ranking["pos_acts"].shape[0]),
                        "mean_pos": float(ranking["pos_acts"][:, fid].mean().item()),
                        "mean_neg": float(ranking["neg_acts"][:, fid].mean().item()),
                        "mean_diff_pos_minus_neg": float((ranking["pos_acts"][:, fid].mean() - ranking["neg_acts"][:, fid].mean()).item()),
                        "cohens_d": float(cohens_d(ranking["pos_acts"][:, fid].numpy(), ranking["neg_acts"][:, fid].numpy())),
                        **conf,
                        "mean_dla": dla_info["mean_dla"],
                        "dla_same_sign_fraction": dla_info["same_sign_fraction"],
                        "per_token_pair_mean_dla": dla_info["per_token_pair_mean"],
                        "dev_steer_shift_at_alpha10": steer_shift_at_alpha(model, sae, dev_rows, fid, alpha=10.0),
                        "decoder_norm": feature_decoder_norm(sae, fid),
                    }
                cand = dict(cand)
                cand["sweep"] = strength_sweep(model, sae, dev_rows, fid, ALPHAS)
                                                     
                rows = []
                for p in dev_rows:
                    if p["label"] not in {"positive", "negative"}:
                        continue
                    a = float(get_all_sae_acts_at_pos(model, sae, p["text"])[fid].item())
                    rows.append({"prompt_id": p["prompt_id"], "label": p["label"], "pair_id": p["pair_id"], "text": p["text"], "activation": a})
                rows_sorted = sorted(rows, key=lambda r: r["activation"], reverse=True)
                cand["active_examples"] = [r for r in rows_sorted if r["activation"] > 0][:3]
                cand["weak_or_zero_examples"] = sorted(rows, key=lambda r: (abs(r["activation"]), r["activation"]))[:3]
                compare_latents.append(cand)

                                                                               
        top_candidates_detail = []
        for c in candidates[:3]:
            cd = dict(c)
            if c["feature_id"] == selected["feature_id"]:
                cd["sweep"] = sweep
            else:
                cd["sweep"] = strength_sweep(model, sae, dev_rows, c["feature_id"], ALPHAS)
            top_candidates_detail.append(cd)

        feature_report = {
            "feature": name,
            "baseline": baseline,
            "mean_resid_l2_norm": resid_l2,
            "eligible_count": ranking["eligible_count"],
            "candidates": candidates,
            "selected_candidate": selected,
            "strength_sweep": sweep,
            "compare_latents": compare_latents,
            "top_candidates_detail": top_candidates_detail,
        }
        feature_reports.append(feature_report)

        candidate_log["features"][name] = {
            "baseline": baseline,
            "mean_resid_l2_norm_at_pos_-1": resid_l2,
            "eligible_count": ranking["eligible_count"],
            "candidates_top15": candidates,
            "selected_candidate": selected,
            "strength_sweep": sweep,
        }

                                                                                                                    
                                                                                           
        frozen_features[name] = {
            "feature_id": int(selected["feature_id"]),
            "hook_name": HOOK_NAME,
            "position_rule": "last_token",
            "position": -1,
            "selection_rule": selected["selection_rule"],
            "provisional": True,
            "notes": "Per-prompt target/contrast tokens are defined in data/prompts.json; Stage 2 must use each prompt's own tokens."
        }

    save_json(results_dir / "candidate_log.json", candidate_log)

    frozen_config = {
        "stage": "provisional_after_stage1_recalibrated",
        "approved": False,
        "provisional": True,
        "model_name": "gpt2-small",
        "release": "gpt2-small-res-jb",
        "sae_id": HOOK_NAME,
        "hook_name": HOOK_NAME,
        "position": -1,
        "prompts_sha256": prompts_sha,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": "Provisional config from recalibrated Stage 1 (dev-only). Per-prompt token pairs used. Review dev_report.md before running Stage 2.",
        "features": frozen_features,
    }
    save_json(data_dir / "frozen_config.json", frozen_config)

    report = build_report(feature_reports, env, prompts_sha)
    (results_dir / "dev_report.md").write_text(report, encoding="utf-8")

    print("=== Stage 1 recalibrated complete (dev + dev_confound only) ===")
    print(f"Prompts SHA-256: {prompts_sha}")
    print(f"Splits loaded: {sorted({p['split'] for p in stage1_prompts})}")
    for fr in feature_reports:
        b = fr["baseline"]
        s = fr["selected_candidate"]
        print(f"\nFeature: {fr['feature']}")
        print(f"  baseline: pos>0 {b['positive_logit_diff_gt_0']}/{b['n_pairs']}, neg<0 {b['negative_logit_diff_lt_0']}/{b['n_pairs']}, mean_gap={b['mean_gap_pos_minus_neg']:.4f}")
        print(f"  mean_resid_l2_norm@-1: {fr['mean_resid_l2_norm']:.4f}")
        print(f"  eligible candidates: {fr['eligible_count']}")
        print(f"  selected latent: {s['latent_id']} (pct_pos_active={s['pct_pos_active']*100:.1f}%, mean_pos={s['mean_pos']:.4f}, mean_neg={s['mean_neg']:.4f}, d={s['cohens_d']:.4f}, mean_dla={s['mean_dla']:.4f}, conf_same={s['confound_same']:.4f}, conf_sim={s['confound_similar']:.4f}, steer@10={s['dev_steer_shift_at_alpha10']:.4f})")
        print("  sweep:")
        for row in fr['strength_sweep']:
            print(f"    alpha={row['alpha']:<4} shift={row['mean_logit_diff_shift']:.4f} kl={row['mean_kl_baseline_to_intervened']:.6f}")
    print("\nWrote: results/environment.json, results/candidate_log.json, results/dev_report.md, data/frozen_config.json")
    print("STOP: Do not run Stage 2 until the frozen config is reviewed/approved.")


if __name__ == "__main__":
    main()
