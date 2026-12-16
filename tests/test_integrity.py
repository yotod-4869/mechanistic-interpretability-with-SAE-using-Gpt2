import json
from pathlib import Path

import pytest
import torch

from src.utils import (
    get_single_token_id,
    load_model_and_sae,
    make_random_control_delta,
    prompt_len_tokens,
    run_baseline,
    run_with_intervention,
    set_determinism,
)

ROOT = Path(__file__).resolve().parents[1]
PROMPTS_PATH = ROOT / "data" / "prompts.json"
HOOK_NAME = "blocks.8.hook_resid_pre"


@pytest.fixture(scope="session")
def prompts():
    return json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def model_and_sae():
    set_determinism(seed=42, num_threads=4)
    model, sae_bundle = load_model_and_sae(
        model_name="gpt2-small",
        release="gpt2-small-res-jb",
        sae_id=HOOK_NAME,
        device="cpu",
    )
    return model, sae_bundle.sae


def _pairs(prompts, feature, split):
    rows = [p for p in prompts if p["feature"] == feature and p["split"] == split]
    pair_ids = {p["pair_id"] for p in rows}
    return rows, pair_ids


def test_zero_duplicate_prompt_texts(prompts):
    texts = [p["text"] for p in prompts]
    assert len(texts) == len(set(texts))


def test_prompt_lengths_lte_64_tokens(prompts, model_and_sae):
    model, _ = model_and_sae
    for p in prompts:
        n = prompt_len_tokens(model, p["text"])
        assert n <= 64, (p["prompt_id"], n)


def test_target_contrast_single_tokens(prompts, model_and_sae):
    model, _ = model_and_sae
    for p in prompts:
        tid = get_single_token_id(model, p["target_token"])
        cid = get_single_token_id(model, p["contrast_token"])
        assert isinstance(tid, int)
        assert isinstance(cid, int)
        assert tid != cid


def test_dev_and_test_have_10_pairs_each(prompts):
    for feature in ["past_vs_present", "obligation_vs_permission"]:
        dev_rows, dev_pairs = _pairs(prompts, feature, "dev")
        test_rows, test_pairs = _pairs(prompts, feature, "test")
        assert len(dev_pairs) == 10
        assert len(test_rows) == 20
                                   
        for pid in dev_pairs:
            labels = {p["label"] for p in dev_rows if p["pair_id"] == pid}
            assert labels == {"positive", "negative"}
        assert len(test_pairs) == 10
        for pid in test_pairs:
            labels = {p["label"] for p in test_rows if p["pair_id"] == pid}
            assert labels == {"positive", "negative"}


def test_test_has_2_families_of_5_pairs(prompts):
    for feature in ["past_vs_present", "obligation_vs_permission"]:
        test_rows = [p for p in prompts if p["feature"] == feature and p["split"] == "test"]
        families = {}
        for p in test_rows:
            families.setdefault(p["family"], set()).add(p["pair_id"])
        assert len(families) == 2
        sizes = sorted(len(v) for v in families.values())
        assert sizes == [5, 5]


def test_unrelated_has_10_prompts(prompts):
    unrelated = [p for p in prompts if p["split"] == "unrelated"]
    assert len(unrelated) == 10
    assert all(p["label"] == "unrelated" for p in unrelated)


def test_no_change_matches_baseline_within_1e_5(prompts, model_and_sae):
    model, sae = model_and_sae
    sample = next(p for p in prompts if p["feature"] == "past_vs_present" and p["split"] == "dev")
    baseline = run_baseline(model, sample["text"])
    no_change_logits, meta = run_with_intervention(
        model=model,
        sae=sae,
        text=sample["text"],
        feature_id=0,
        mode="no_change",
        alpha=0.0,
        pos=-1,
    )
    max_abs = float((baseline - no_change_logits).abs().max().item())
    assert max_abs < 1e-5, max_abs
    assert meta["perturbation_norm"] == 0.0


def test_random_control_norm_matches_feature_norm_within_1e_5(prompts, model_and_sae):
    model, sae = model_and_sae
    sample = next(p for p in prompts if p["feature"] == "past_vs_present" and p["split"] == "dev")
                                                                            
    feature_id = 0
                        
    _, steer_meta = run_with_intervention(
        model=model,
        sae=sae,
        text=sample["text"],
        feature_id=feature_id,
        mode="steer",
        alpha=1.0,
        pos=-1,
    )
    norm = steer_meta["perturbation_norm"]
    assert norm > 0
    delta = make_random_control_delta(norm=norm, d_model=model.cfg.d_model, seed=0, device="cpu", dtype=torch.float32)
    assert delta is not None
    rand_norm = float(torch.linalg.vector_norm(delta).item())
    assert abs(rand_norm - norm) < 1e-5, (rand_norm, norm)
