"""Shared utilities for the SAE feature investigation pipeline.

CPU-only, deterministic helpers for GPT-2 Small + SAE interventions.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import psutil
import torch
import torch.nn.functional as F

                               
                     
                               

def set_determinism(seed: int = 42, num_threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
                                 
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def get_environment_info() -> Dict[str, Any]:
    import transformer_lens
    import sae_lens
    import scipy
    import pandas
    import matplotlib

    def _ver(mod, dist_names):
        v = getattr(mod, "__version__", None)
        if v:
            return str(v)
        for dn in dist_names:
            try:
                import importlib.metadata as im
                return im.version(dn)
            except Exception:
                pass
        return "unknown"

    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "torch_version": torch.__version__,
        "transformer_lens_version": _ver(transformer_lens, ["transformer_lens", "transformer-lens"]),
        "sae_lens_version": _ver(sae_lens, ["sae_lens", "sae-lens"]),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pandas.__version__,
        "matplotlib_version": matplotlib.__version__,
        "psutil_version": psutil.__version__,
        "pytest_version": _safe_pkg_version("pytest"),
    }


def _safe_pkg_version(name: str) -> str:
    try:
        import importlib.metadata as im

        return im.version(name)
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


                               
                     
                               

@dataclass
class LoadedSAE:
    sae: Any
    cfg_dict: Dict[str, Any]
    sparsity: Any


def load_model_and_sae(
    model_name: str = "gpt2-small",
    release: str = "gpt2-small-res-jb",
    sae_id: str = "blocks.8.hook_resid_pre",
    device: str = "cpu",
):
    """Load GPT-2 Small and pretrained SAE. Handles transformer_lens/sae_lens API variants."""
                                                                                  
    try:
        from transformer_lens import HookedTransformer                
        model = HookedTransformer.from_pretrained(model_name, device=device)
    except Exception:
        from transformer_lens import TransformerBridge
        model = TransformerBridge.boot_transformers(model_name, device=device)
        if hasattr(model, "enable_compatibility_mode"):
            try:
                model.enable_compatibility_mode(no_processing=False)
            except TypeError:
                model.enable_compatibility_mode()
    from sae_lens import SAE

    model.eval()
    try:
        model.requires_grad_(False)
    except Exception:
                                                                                      
        for p in model.parameters():
            p.requires_grad_(False)

    sae_out = SAE.from_pretrained(release=release, sae_id=sae_id, device=device)
    if isinstance(sae_out, tuple):
        if len(sae_out) == 3:
            sae, cfg_dict, sparsity = sae_out
        elif len(sae_out) == 2:
            sae, cfg_dict = sae_out
            sparsity = None
        else:
                                            
            sae = sae_out[0]
            cfg_dict = sae_out[1] if len(sae_out) > 1 else {}
            sparsity = sae_out[2] if len(sae_out) > 2 else None
    else:
        sae = sae_out
        cfg_dict = getattr(sae, "cfg", None)
        if cfg_dict is None:
            cfg_dict = {}
        elif not isinstance(cfg_dict, dict):
                                                       
            if hasattr(cfg_dict, "to_dict"):
                cfg_dict = cfg_dict.to_dict()
            else:
                cfg_dict = dict(getattr(cfg_dict, "__dict__", {}))
        sparsity = None

    sae.eval()
    sae.requires_grad_(False)
                                  
    for p in sae.parameters():
        p.requires_grad_(False)

    return model, LoadedSAE(sae=sae, cfg_dict=cfg_dict, sparsity=sparsity)


                               
                        
                               

def get_single_token_id(model, token_str: str) -> int:
    """Return token id for a string that must tokenize to exactly one token."""
    token_ids = model.to_tokens(token_str, prepend_bos=False)[0].tolist()
    if len(token_ids) != 1:
                                                                 
        alt = model.tokenizer.encode(token_str, add_special_tokens=False)
        if len(alt) == 1:
            return int(alt[0])
        raise ValueError(
            f"Token {token_str!r} is not a single token: got ids {token_ids} (alt {alt})"
        )
    return int(token_ids[0])


def prompt_len_tokens(model, text: str) -> int:
    return int(model.to_tokens(text, prepend_bos=True).shape[1])


def validate_prompt_record(model, rec: Dict[str, Any]) -> None:
    required = {
        "prompt_id",
        "feature",
        "split",
        "family",
        "pair_id",
        "label",
        "text",
        "target_token",
        "contrast_token",
    }
    missing = required - set(rec.keys())
    if missing:
        raise ValueError(f"Prompt {rec.get('prompt_id')} missing fields: {sorted(missing)}")
                         
    get_single_token_id(model, rec["target_token"])
    get_single_token_id(model, rec["contrast_token"])
    n = prompt_len_tokens(model, rec["text"])
    if n > 64:
        raise ValueError(f"Prompt {rec['prompt_id']} too long: {n} tokens")


                               
                
                               

def logit_diff_from_logits(logits: torch.Tensor, target_id: int, contrast_id: int) -> float:
    """logit_diff = logits[0, -1, target_id] - logits[0, -1, contrast_id]."""
    return float((logits[0, -1, target_id] - logits[0, -1, contrast_id]).item())


def direct_logit_attribution(sae, model, feature_id: int, target_id: int, contrast_id: int) -> float:
    """DLA = W_dec[i] @ (W_U[:, target_id] - W_U[:, contrast_id])."""
    w_dec_i = sae.W_dec[feature_id].detach().float().cpu()
    w_u = model.W_U.detach().float().cpu()
    direction = w_u[:, target_id] - w_u[:, contrast_id]
    return float(torch.dot(w_dec_i, direction).item())


def per_prompt_dla(sae, model, feature_id: int, prompts: list[dict]) -> dict:
    """Compute DLA per prompt using that prompt's own target/contrast token IDs; return mean + per-item."""
    items = []
    for p in prompts:
        tid = get_single_token_id(model, p["target_token"])
        cid = get_single_token_id(model, p["contrast_token"])
        dla = direct_logit_attribution(sae, model, feature_id, tid, cid)
        items.append({
            "prompt_id": p.get("prompt_id"),
            "pair_id": p.get("pair_id"),
            "label": p.get("label"),
            "target_token": p["target_token"],
            "contrast_token": p["contrast_token"],
            "dla": dla,
        })
    vals = [x["dla"] for x in items]
    return {"mean_dla": float(np.mean(vals)) if vals else float("nan"), "items": items}


def final_token_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits[0, -1, :].float(), dim=-1)


def kl_baseline_intervened(baseline_logits: torch.Tensor, intervened_logits: torch.Tensor) -> Dict[str, Any]:
    """KL(baseline || intervened) on final-token distribution."""
    p = final_token_probs(baseline_logits)                                  
    q = final_token_probs(intervened_logits)              
                                                                                              
    log_q = torch.log(q.clamp_min(1e-45))
    kl = float(F.kl_div(log_q, p, reduction="sum", log_target=False).item())
    argmax_changed = bool(int(torch.argmax(p).item()) != int(torch.argmax(q).item()))
    return {"kl_baseline_to_intervened": kl, "argmax_changed": argmax_changed}


                               
                      
                               

HOOK_NAME = "blocks.8.hook_resid_pre"


def _get_feature_decoder_vector(sae, feature_id: int) -> torch.Tensor:
    return sae.W_dec[feature_id].detach()


def feature_decoder_norm(sae, feature_id: int) -> float:
    v = _get_feature_decoder_vector(sae, feature_id).float()
    return float(torch.linalg.vector_norm(v).item())


def sae_encode_feature_activation(sae, resid_vec: torch.Tensor, feature_id: int) -> float:
    """resid_vec: [d_model] or [1, d_model]. Returns scalar activation a_i."""
    x = resid_vec.detach()
    if x.ndim == 1:
        x = x.unsqueeze(0)
    acts = sae.encode(x)              
    return float(acts[0, feature_id].item())


def make_intervention_hook(
    sae,
    feature_id: int,
    mode: str,
    alpha: float = 0.0,
    pos: int = -1,
    random_delta: Optional[torch.Tensor] = None,
):
    """Create a hook function for resid_pre interventions.

    Modes:
      - no_change: return x unmodified
      - ablation: subtract a_i * W_dec[i] at position p
      - steer: add alpha * W_dec[i] at position p
      - random: add random_delta at position p (random_delta must be [d_model])
    """
    w_dec_i = _get_feature_decoder_vector(sae, feature_id)

    def hook(value: torch.Tensor, hook=None):                                         
        x = value
        if mode == "no_change":
            return x
        if mode == "random":
            if random_delta is None:
                return x
            out = x.clone()
            out[:, pos, :] = out[:, pos, :] + random_delta.to(out.device, dtype=out.dtype)
            return out
        if mode == "ablation":
                                                         
            resid_vec = x[:, pos, :]
            a_i = sae.encode(resid_vec.detach())[:, feature_id]           
            delta = a_i[:, None] * w_dec_i[None, :].to(x.device, dtype=x.dtype)
            out = x.clone()
            out[:, pos, :] = out[:, pos, :] - delta
            return out
        if mode == "steer":
            out = x.clone()
            delta = alpha * w_dec_i.to(out.device, dtype=out.dtype)
            out[:, pos, :] = out[:, pos, :] + delta
            return out
        raise ValueError(f"Unknown intervention mode: {mode}")

    return hook


def run_with_intervention(
    model,
    sae,
    text: str,
    feature_id: int,
    mode: str,
    alpha: float = 0.0,
    pos: int = -1,
    random_delta: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Run model with a single resid_pre hook. Returns (logits, meta)."""
    tokens = model.to_tokens(text, prepend_bos=True)
    hook_fn = make_intervention_hook(
        sae=sae,
        feature_id=feature_id,
        mode=mode,
        alpha=alpha,
        pos=pos,
        random_delta=random_delta,
    )
                                                           
    meta: Dict[str, Any] = {"mode": mode, "alpha": alpha, "pos": pos}

                                                                  
    with torch.inference_mode():
        _, cache = model.run_with_cache(tokens, names_filter=[HOOK_NAME])
        resid_pre = cache[HOOK_NAME].detach()                     
        resid_vec = resid_pre[:, pos, :].clone()
        if mode == "no_change":
            delta_vec = torch.zeros_like(resid_vec)
        elif mode == "random":
            delta_vec = torch.zeros_like(resid_vec) if random_delta is None else random_delta.to(resid_vec.device, dtype=resid_vec.dtype).unsqueeze(0)
        elif mode == "ablation":
            a_i = sae.encode(resid_vec)[:, feature_id]
            delta_vec = -(a_i[:, None] * _get_feature_decoder_vector(sae, feature_id)[None, :].to(resid_vec.device, dtype=resid_vec.dtype))
            meta["feature_activation"] = float(a_i.item())
        elif mode == "steer":
            delta_vec = (alpha * _get_feature_decoder_vector(sae, feature_id).to(resid_vec.device, dtype=resid_vec.dtype)).unsqueeze(0)
        else:
            raise ValueError(mode)
        meta["perturbation_norm"] = float(torch.linalg.vector_norm(delta_vec.float()).item())

        logits = model.run_with_hooks(tokens, fwd_hooks=[(HOOK_NAME, hook_fn)])
    return logits.detach(), meta


def run_baseline(model, text: str) -> torch.Tensor:
    tokens = model.to_tokens(text, prepend_bos=True)
    with torch.inference_mode():
        logits = model(tokens)
    return logits.detach()


                               
                
                               

def make_random_control_delta(norm: float, d_model: int, seed: int, device: str = "cpu", dtype=torch.float32) -> Optional[torch.Tensor]:
    """Sample r ~ N(0,I), scale to exact norm. Return None only if norm == 0."""
    if norm == 0.0:
        return None
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    r = torch.randn(d_model, generator=g, device=device, dtype=dtype)
    r_norm = torch.linalg.vector_norm(r)
    if float(r_norm.item()) == 0.0:
                                                    
        r = torch.ones(d_model, device=device, dtype=dtype)
        r_norm = torch.linalg.vector_norm(r)
    r = r * (float(norm) / float(r_norm.item()))
    return r


def random_control_for_intervention(
    model,
    text: str,
    norm: float,
    seed: int,
    pos: int = -1,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Run a norm-matched random control (adds scaled random vector at pos)."""
    tokens = model.to_tokens(text, prepend_bos=True)
    with torch.inference_mode():
        _, cache = model.run_with_cache(tokens, names_filter=[HOOK_NAME])
        d_model = cache[HOOK_NAME].shape[-1]
        delta = make_random_control_delta(norm=norm, d_model=d_model, seed=seed, device="cpu", dtype=cache[HOOK_NAME].dtype)
        meta = {"mode": "random_control", "seed": seed, "target_norm": float(norm)}
        if delta is None:
            meta["perturbation_norm"] = 0.0
            logits = model(tokens)
            return logits.detach(), meta

        def hook(value: torch.Tensor, hook=None):
            out = value.clone()
            out[:, pos, :] = out[:, pos, :] + delta.to(out.device, dtype=out.dtype)
            return out

        logits = model.run_with_hooks(tokens, fwd_hooks=[(HOOK_NAME, hook)])
                            
        meta["perturbation_norm"] = float(torch.linalg.vector_norm(delta.float()).item())
    return logits.detach(), meta


                               
           
                               

def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
    ci: float = 0.95,
) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    low = float(np.quantile(means, alpha))
    high = float(np.quantile(means, 1.0 - alpha))
    return {"mean": float(arr.mean()), "ci_low": low, "ci_high": high, "n": int(arr.size)}


def bootstrap_intact_pairs(
    pair_records: Sequence[Dict[str, Any]],
    value_fn,
    n_boot: int = 10000,
    seed: int = 42,
    ci: float = 0.95,
) -> Dict[str, float]:
    """Resample pair_ids with replacement, carrying both pos/neg and all conditions.

    pair_records: list of items (one per pair) that value_fn can consume.
    value_fn(sampled_records) -> float
    """
    recs = list(pair_records)
    if not recs:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    n = len(recs)
    stats = []
    for _ in range(n_boot):
        sample = [recs[i] for i in rng.integers(0, n, size=n)]
        stats.append(float(value_fn(sample)))
    arr = np.asarray(stats, dtype=float)
    alpha = (1.0 - ci) / 2.0
    return {
        "mean": float(arr.mean()),
        "ci_low": float(np.quantile(arr, alpha)),
        "ci_high": float(np.quantile(arr, 1.0 - alpha)),
        "n": n,
    }


                               
                          
                               

def load_prompts(path: Path) -> List[Dict[str, Any]]:
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError("prompts.json must be a list")
    return data


def filter_prompts(prompts: List[Dict[str, Any]], **kwargs) -> List[Dict[str, Any]]:
    out = []
    for p in prompts:
        ok = True
        for k, v in kwargs.items():
            if isinstance(v, (list, tuple, set)):
                if p.get(k) not in v:
                    ok = False
                    break
            else:
                if p.get(k) != v:
                    ok = False
                    break
        if ok:
            out.append(p)
    return out


def group_by_pair(prompts: List[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Return {pair_id: {label: record}}."""
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for p in prompts:
        pid = p["pair_id"]
        grouped.setdefault(pid, {})[p["label"]] = p
    return grouped


                               
                 
                               

def score_prompt_logit_diff(model, text: str, target_token: str, contrast_token: str) -> Dict[str, Any]:
    target_id = get_single_token_id(model, target_token)
    contrast_id = get_single_token_id(model, contrast_token)
    logits = run_baseline(model, text)
    ld = logit_diff_from_logits(logits, target_id, contrast_id)
    return {
        "logit_diff": ld,
        "target_token_id": target_id,
        "contrast_token_id": contrast_id,
        "target_logit": float(logits[0, -1, target_id].item()),
        "contrast_logit": float(logits[0, -1, contrast_id].item()),
    }


def get_resid_pre_at_pos(model, text: str, pos: int = -1, hook_name: str = HOOK_NAME) -> torch.Tensor:
    tokens = model.to_tokens(text, prepend_bos=True)
    with torch.inference_mode():
        _, cache = model.run_with_cache(tokens, names_filter=[hook_name])
        resid = cache[hook_name].detach()
    return resid[:, pos, :].detach().clone()                


def get_all_sae_acts_at_pos(model, sae, text: str, pos: int = -1, hook_name: str = HOOK_NAME) -> torch.Tensor:
    resid_vec = get_resid_pre_at_pos(model, text, pos=pos, hook_name=hook_name)
    with torch.inference_mode():
        acts = sae.encode(resid_vec)              
    return acts.detach().cpu()[0]


                               
      
                               

def mean(xs: Sequence[float]) -> float:
    return float(np.mean(np.asarray(list(xs), dtype=float))) if xs else float("nan")


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Cohen's d for two independent samples (a - b)."""
    a = np.asarray(list(a), dtype=float)
    b = np.asarray(list(b), dtype=float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va = a.var(ddof=1)
    vb = b.var(ddof=1)
    pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)
