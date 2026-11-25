from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from data.loader import LunarInputDataset
from data.normalization import fit_normalization
from data.path_features import prepare_profiles
from experiments.single_frequency.evaluate import edge_counts, edge_report, evaluate
from test_frequency_workflow import data_root
from training.config import resolve_config
from training.evaluation import evaluate_model
from training.frequency_checkpoint import load_inference
from training.frequency_engine import train_frequency


def test_jump_tolerance_keeps_sign_and_orientation():
    gt = np.zeros((3, 8))
    gt[:, 3:] = 10
    pred = np.zeros_like(gt)
    pred[:, 4:] = 8
    valid = np.ones_like(gt, dtype=bool)
    shifted = edge_report(edge_counts(gt, pred, valid, valid, valid))
    assert shifted["recall"] == 0 and shifted["precision_radius2"] == shifted["recall_radius2"] == 1
    assert shifted["matched_gt_db"] is None
    opposite = edge_report(edge_counts(gt, -pred, valid, valid, valid))
    assert opposite["recall_radius2"] == 0
    exact = edge_report(edge_counts(gt, .8*gt, valid, valid, valid))
    assert exact["matched_prediction_db"] == 8 and exact["matched_gt_db"] == 10


def test_train_resume_and_regional_scores(data_root, tmp_path_factory):
    root = tmp_path_factory.mktemp("single_frequency_replay")
    cache = root / "profiles"
    norm = prepare_profiles(data_root, cache, fit_normalization(LunarInputDataset(data_root)),
                            workers=0, splits=("train",))
    norm_path = root / "path_norm.json"
    norm.save(norm_path)
    cfg = resolve_config(experiment="frequency_clearance", overrides={
        "data_root": str(data_root), "device": "cpu", "cache_dir": str(cache),
        "normalization_file": str(norm_path), "output_dir": str(root / "single_frequency_replay"),
        "paired_sampling": True, "delta_loss_weight": .1, "edge_loss_weight": .05,
        "gap_neighbor_weight": 2, "decoder_refinement": True, "epochs": 2, "batch_size": 2,
    })
    first = train_frequency(cfg, mode="execute", max_steps=2, max_seconds=180, pause_after_steps=1)
    assert first["global_step"] == 1
    history = first["history"][0]
    assert {"delta_db2", "edge_db2", "map_db2"} <= history.keys()
    assert history["samples"][0][1] == history["samples"][1][1]
    del first
    checkpoint = str(Path(cfg.output_dir) / "last.pt")
    final = train_frequency(replace(cfg, resume=checkpoint), mode="execute", max_steps=2, max_seconds=180)
    assert final["global_step"] == 2
    del final
    model, ds, state = load_inference(checkpoint, supervised=True)
    del state
    reference = evaluate_model(model, ds, batch_size=2, device="cpu", num_workers=0)
    metrics = evaluate(model, ds, "cpu", None, 1)
    assert metrics["pairs"] == 2
    assert metrics["equal_band_rmse_db"] == pytest.approx(reference["equal_band_rmse_db"], abs=1e-4)
    for band in ds.bands:
        regions = metrics["regions"]
        assert (regions[band + "/gap"]["pixels"] + regions[band + "/away_from_gap"]["pixels"]
                == regions[band + "/all"]["pixels"])
    inputs = load_inference(checkpoint, split="test")[1]
    item = inputs[0]
    assert "target_db" not in item and "valid_mask" not in item
    with torch.inference_mode():
        prediction = model(item["features"][None], item["baseline_db"][None], [item["frequency_hz"]])
    assert prediction.shape == (1, 1, 256, 256)
