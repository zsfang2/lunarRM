"""Step-boundary replay and fail-closed budget integration on synthetic data."""
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from test_frequency_workflow import data_root  # shared published-layout fixture
from data.loader import LunarInputDataset
from data.normalization import fit_normalization
from training.config import resolve_config


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def configuration(data_root, tmp_path, name="run"):
    artifact = fit_normalization(LunarInputDataset(data_root, "train"))
    norm = tmp_path.parent / (tmp_path.name + "-normalization.json")
    if not norm.exists():
        artifact.save(norm)
    return resolve_config(experiment="frequency_film", overrides={
        "device": "cpu", "data_root": str(data_root), "normalization_file": str(norm),
        "output_dir": str(tmp_path.parent / (tmp_path.name + "-" + name)),
        "batch_size": 2, "epochs": 3})


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_tree_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_tree_equal(x, y)
    else:
        assert a == b


def test_model_construction_does_not_seed_accelerators(monkeypatch):
    from models.network import build_model
    def forbidden(*a, **kw):
        pytest.fail("CPU construction seeded an accelerator")
    monkeypatch.setattr(torch.cuda, "manual_seed_all", forbidden)
    if hasattr(torch, "xpu"):
        monkeypatch.setattr(torch.xpu, "manual_seed_all", forbidden)
    before = torch.get_rng_state().clone()
    build_model(resolve_config(experiment="frequency_film", overrides={"device": "cpu"}))
    assert torch.equal(before, torch.get_rng_state())


def test_consumed_sampler_ignores_prefetch():
    from data.sampling import ConsumedBatchSampler
    sampler = ConsumedBatchSampler(9, [1, 4, 6, 8], 2, seed=42)
    prefetched = list(sampler)
    assert sampler.cursor == 0
    sampler.mark_consumed()
    restored = ConsumedBatchSampler(9, [1, 4, 6, 8], 2, seed=42)
    restored.load_state_dict(sampler.state_dict())
    assert list(restored) == prefetched[1:]
    assert all(len(x) == 2 and x[0] < 9 <= x[1] for x in prefetched)


def test_exact_step_resume_and_label_free_load(data_root, tmp_path):
    from training.frequency_engine import train_frequency
    from training.checkpoint import read_checkpoint
    from training.frequency_checkpoint import load_inference
    cfg = configuration(data_root, tmp_path)
    options = dict(mode="execute", max_steps=3, max_seconds=120)
    full = train_frequency(cfg, **options)
    split_cfg = replace(cfg, output_dir=cfg.output_dir + "-split")
    first = train_frequency(split_cfg, pause_after_steps=1, **options)
    assert first["global_step"] == 1 and first["sampler"]["cursor"] == 1
    resumed_cfg = replace(split_cfg, resume=split_cfg.output_dir + "/last.pt")
    final = train_frequency(resumed_cfg, **options)
    assert final["global_step"] == 3 and final["epoch"] == 1
    assert not torch.equal(first["model"]["backbone.head.weight"], final["model"]["backbone.head.weight"])
    for key in ("model", "optimizer", "scheduler", "scaler", "rng", "sampler"):
        assert_tree_equal(full[key], final[key])
    assert not (Path(cfg.output_dir) / "best.pt").exists()  # synthetic != official
    exhausted = train_frequency(resumed_cfg, **options)
    assert exhausted["global_step"] == 3
    for change in ({"epochs": 4}, {"output_dir": split_cfg.output_dir + "-bypass"},
                   {"features": tuple(reversed(cfg.features))}):
        with pytest.raises(ValueError):
            train_frequency(replace(resumed_cfg, **change), **options)
    with pytest.raises(ValueError, match="execution|budget"):
        train_frequency(resumed_cfg, **{**options, "max_steps": 4})
    ledger = Path(final["budget"]["ledger_path"])
    saved = ledger.read_bytes()
    ledger.unlink()
    with pytest.raises(ValueError, match="budget|ledger"):
        train_frequency(resumed_cfg, **options)
    ledger.write_bytes(saved)
    normalization_bytes = Path(cfg.normalization_file).read_bytes()
    changed = json.loads(normalization_bytes)
    changed["statistics"]["log_distance_mean"] += 1
    Path(cfg.normalization_file).write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="normalization"):
        train_frequency(resumed_cfg, **options)
    Path(cfg.normalization_file).write_bytes(normalization_bytes)
    # Old checkpoint no longer matches the current ledger boundary.
    from training.checkpoint import atomic_save
    atomic_save(first, Path(split_cfg.output_dir) / "stale.pt")
    with pytest.raises(ValueError):
        train_frequency(replace(resumed_cfg, resume=split_cfg.output_dir + "/stale.pt"), **options)
    # Neither normalization file nor any labels are needed for inference.
    Path(cfg.normalization_file).unlink()
    for path in data_root.glob("*.npy"):
        if "_pl" in path.name or "_mask" in path.name:
            path.unlink()
    model, dataset, _ = load_inference(Path(cfg.output_dir) / "last.pt", data_root=data_root, split="test")
    from torch.utils.data import DataLoader
    from models.network import forward_batch
    with torch.inference_mode():
        result = forward_batch(model, next(iter(DataLoader(dataset, batch_size=2))))
    assert result.shape == (2, 1, 256, 256) and torch.isfinite(result).all()
    _, val_inputs, _ = load_inference(Path(cfg.output_dir) / "last.pt", data_root=data_root, split="val")
    assert not val_inputs.has_supervision and "target_db" not in val_inputs[0]
    assert read_checkpoint(Path(cfg.output_dir) / "last.pt")["format_version"] == 2


def test_no_progress_stops_without_optimizer_or_scheduler(data_root, tmp_path):
    import numpy as np
    from training.frequency_engine import train_frequency
    for path in data_root.glob("train_mask*.npy"):
        value = np.load(path)
        np.save(path, np.zeros_like(value))
    cfg = configuration(data_root, tmp_path)
    state = train_frequency(cfg, mode="execute", max_steps=5, max_seconds=120, max_skips=2)
    assert state["global_step"] == 0 and state["total_consumed"] == 2
    assert state["stop_reason"] == "no_progress"
    again = train_frequency(replace(cfg, resume=cfg.output_dir + "/last.pt"),
                            mode="execute", max_steps=5, max_seconds=120, max_skips=2)
    assert again["total_consumed"] == 2
    assert state["scheduler"]["last_epoch"] == 0 and not state["optimizer"]["state"]


def test_budget_caps_and_uncommitted_boundary(tmp_path):
    from training.budget import BudgetLedger
    path = tmp_path / "ledger.json"
    with BudgetLedger(path, "smoke") as ledger:
        with pytest.raises(ValueError):
            ledger.attach("geometry_residual", tmp_path / "b", 51, 300)
        ledger.attach("geometry_residual", tmp_path / "b", 2, 10)
        ledger.begin()
    with BudgetLedger(path, "smoke") as ledger:
        with pytest.raises(ValueError, match="unsafe|resume|existing"):
            ledger.attach("geometry_residual", tmp_path / "b", 2, 10)


def test_time_budget_counts_inflight_and_prevents_next_batch(data_root, tmp_path):
    from training.frequency_engine import train_frequency
    cfg = configuration(data_root, tmp_path)
    options = dict(mode="execute", max_steps=3, max_seconds=.00001)
    state = train_frequency(cfg, **options)
    assert state["global_step"] == 1 and state["total_consumed"] == 1
    assert state["stop_reason"] == "time_budget"
    assert state["budget"]["overrun_seconds"] > 0
    again = train_frequency(replace(cfg, resume=cfg.output_dir + "/last.pt"), **options)
    assert again["budget"] == state["budget"]


def test_smoke_shared_ledger_and_cli_default(data_root, tmp_path, monkeypatch, capsys):
    import training.frequency_engine as engine
    from train import main
    from training.evaluation import evaluate_checkpoint
    cfg = configuration(data_root, tmp_path)
    ledger_path = Path(cfg.output_dir + "-shared.json")
    monkeypatch.setattr(engine, "SMOKE_LEDGER", ledger_path)
    main(["--experiment", "frequency_film", "--device", "cpu", "--output-dir", cfg.output_dir])
    assert not Path(cfg.output_dir).exists() and '"training_started": false' in capsys.readouterr().out
    with pytest.raises(ValueError, match="shared ledger"):
        engine.train_frequency(cfg, mode="smoke", budget_file=cfg.output_dir + "-other.json")
    main(["--experiment", "frequency_film", "--device", "cpu", "--data-root", cfg.data_root,
          "--normalization-file", cfg.normalization_file, "--output-dir", cfg.output_dir,
          "--batch-size", "2", "--epochs", "3", "--smoke", "--max-steps", "2",
          "--max-seconds", "30", "--pause-after-steps", "1"])
    checkpoint = Path(cfg.output_dir) / "last.pt"
    from training.checkpoint import read_checkpoint, atomic_save
    state = read_checkpoint(checkpoint)
    assert state["global_step"] == 1 and state["validation"]["scope"] != "full"
    assert not (Path(cfg.output_dir) / "best.pt").exists()
    report = evaluate_checkpoint(cfg, checkpoint, max_per_band=1)
    assert report["metrics"]["items_seen"] == 2
    assert report["data_identity"]["val"]["supervision"]
    with pytest.raises(ValueError, match="existing budget"):
        engine.train_frequency(replace(cfg, output_dir=cfg.output_dir + "-reset"), mode="smoke")
    # A separate allocation for B shares the same ledger and limits.
    b = resolve_config(experiment="geometry_residual", overrides={k: v for k, v in cfg.to_dict().items()
                       if k not in ("experiment", "film_enabled", "output_dir") } |
                       {"output_dir": cfg.output_dir + "-b"})
    bs = engine.train_frequency(b, mode="smoke", max_steps=1, max_seconds=30)
    ledger = json.loads(ledger_path.read_text())
    assert sum(r["steps"] for r in ledger["runs"].values()) == 2
    assert bs["budget"]["ledger_id"] == state["budget"]["ledger_id"]
    # Every contract mutation is rejected before any optimizer step or ledger mutation.
    original = checkpoint.read_bytes()
    ledger_bytes = ledger_path.read_bytes()
    import copy
    variants = []
    bad = copy.deepcopy(state); bad["contract"]["frequency_unit"] = "MHz"; variants.append(bad)
    bad = copy.deepcopy(state); bad["contract"]["features"].reverse(); variants.append(bad)
    bad = copy.deepcopy(state); bad["normalization"]["statistics"]["log_distance_mean"] += 1; variants.append(bad)
    bad = copy.deepcopy(state); bad["scheduler"]["last_epoch"] += 1; variants.append(bad)
    bad = copy.deepcopy(state); bad["optimizer"]["state"] = {}; variants.append(bad)
    bad = copy.deepcopy(state); bad["format_version"] = 1; variants.append(bad)
    for bad in variants:
        atomic_save(bad, checkpoint)
        with pytest.raises(ValueError):
            engine.train_frequency(replace(cfg, resume=str(checkpoint)), mode="smoke")
        assert ledger_path.read_bytes() == ledger_bytes
    checkpoint.write_bytes(original)
    ledger_path.unlink()
    with pytest.raises(ValueError, match="ledger missing"):
        engine.train_frequency(replace(cfg, output_dir=cfg.output_dir + "-deleted-ledger"), mode="smoke")


def test_workers_resume_consumed_not_prefetched():
    from torch.utils.data import DataLoader, TensorDataset
    from data.sampling import ConsumedBatchSampler
    ds = TensorDataset(torch.arange(18))
    sampler = ConsumedBatchSampler(9, [1, 4, 6, 8], 2)
    expected = list(sampler)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=1, prefetch_factor=4,
                        multiprocessing_context="spawn", timeout=30)
    iterator = iter(loader)
    assert next(iterator)[0].tolist() == expected[0]
    sampler.mark_consumed()
    state = sampler.state_dict()
    del iterator, loader
    restored = ConsumedBatchSampler(9, [1, 4, 6, 8], 2)
    restored.load_state_dict(state)
    loader = DataLoader(ds, batch_sampler=restored, num_workers=1,
                        multiprocessing_context="spawn", timeout=30)
    assert [batch[0].tolist() for batch in loader] == expected[1:]


@pytest.mark.parametrize("empty", [False, True])
def test_interrupted_terminal_validation_is_recovered(data_root, tmp_path, monkeypatch, empty):
    import numpy as np
    import training.frequency_engine as engine
    from training.checkpoint import read_checkpoint
    if empty:
        for path in data_root.glob("train_mask*.npy"):
            np.save(path, np.zeros_like(np.load(path)))
    cfg = configuration(data_root, tmp_path)
    options = dict(mode="execute", max_steps=5 if empty else 1, max_seconds=120, max_skips=10)
    original_evaluate = engine.evaluate_model
    def interrupt(*args, **kwargs):
        raise RuntimeError("injected evaluation interruption")
    monkeypatch.setattr(engine, "evaluate_model", interrupt)
    with pytest.raises(RuntimeError, match="injected"):
        engine.train_frequency(cfg, **options)
    saved = read_checkpoint(Path(cfg.output_dir) / "last.pt")
    if empty:
        assert saved["stop_reason"] == "no_progress"
    monkeypatch.setattr(engine, "evaluate_model", original_evaluate)
    def no_training_loader(*args, **kwargs):
        pytest.fail("terminal recovery constructed a training loader")
    monkeypatch.setattr(engine, "DataLoader", no_training_loader)
    recovered = engine.train_frequency(replace(cfg, resume=cfg.output_dir + "/last.pt"), **options)
    assert recovered["validation"] is not None
    assert (Path(cfg.output_dir) / "result.json").exists()
    for key in ("global_step", "total_consumed", "epoch", "model", "optimizer", "scheduler", "sampler"):
        assert_tree_equal(saved[key], recovered[key])


@pytest.mark.parametrize("fault", ["evaluated", "before_best", "after_best", "before_report", "after_report"])
def test_finalization_faults_keep_best_and_resume_without_updates(data_root, tmp_path, monkeypatch, fault):
    import training.frequency_engine as engine
    from training.checkpoint import read_checkpoint
    from training.validation_population import load_population, classify_coverage
    population = load_population()
    pairs = [(b, sid) for b in population["bands"] for sid in population["sample_ids"]]
    coverage = classify_coverage(pairs, population["source_sha256"], limited=False)
    scores = [10.]
    def evaluate(*args, **kwargs):
        report = {**coverage, "items_seen": 4660, "items_expected": 4660, "equal_band_rmse_db": scores[0],
                  "bands": {b: {"rmse_db": scores[0], "mae_db": scores[0]} for b in ("415", "58")}}
        if fault == "evaluated" and not fired:
            fired.append(True)
            raise RuntimeError("injected interruption after evaluation before persistence")
        return report
    monkeypatch.setattr(engine, "evaluate_model", evaluate)
    cfg = replace(configuration(data_root, tmp_path), batch_size=4)
    options = dict(mode="execute", max_steps=2, max_seconds=120)
    save, write = engine.atomic_save, engine.atomic_json
    fired = []
    def saving(state, path):
        is_best = Path(path).name == "best.pt"
        if not fired and fault == "before_best" and is_best:
            fired.append(True)
            raise RuntimeError("injected persistence interruption")
        save(state, path)
        if not fired and fault == "after_best" and is_best:
            fired.append(True)
            raise RuntimeError("injected persistence interruption")
    def writing(value, path):
        if not fired and fault == "before_report" and Path(path).name == "result.json":
            fired.append(True)
            raise RuntimeError("injected report interruption")
        write(value, path)
        if not fired and fault == "after_report" and Path(path).name == "result.json":
            fired.append(True)
            raise RuntimeError("injected report interruption")
    monkeypatch.setattr(engine, "atomic_save", saving)
    monkeypatch.setattr(engine, "atomic_json", writing)
    with pytest.raises(RuntimeError, match="injected"):
        engine.train_frequency(cfg, **options)
    assert fired
    # Faults are outside the indivisible checkpoint/ledger commit window.
    checkpoint = Path(cfg.output_dir) / "last.pt"
    before = read_checkpoint(checkpoint)
    scores[0] = 20.
    monkeypatch.setattr(engine, "atomic_save", save)
    monkeypatch.setattr(engine, "atomic_json", write)
    final = engine.train_frequency(replace(cfg, resume=str(checkpoint)), **options)
    assert final["global_step"] == 2 and final["total_consumed"] == 2
    best = read_checkpoint(Path(cfg.output_dir) / "best.pt")
    # If evaluation wasn't persisted, repeat it; otherwise retain committed minimum 10.
    assert best["best_metric"] == (20. if fault == "evaluated" else 10.)
    assert final["best_metric"] == best["best_metric"]
    assert final["validation"] is not None and (Path(cfg.output_dir) / "result.json").is_file()
    if fault in ("before_report", "after_report"):
        assert_tree_equal(before["optimizer"], final["optimizer"])


@pytest.mark.parametrize("fault_step", [0, 2])
def test_formal_checkpoint_commit_interruption_recovers(data_root, tmp_path, monkeypatch, fault_step):
    import training.frequency_engine as engine
    cfg = configuration(data_root, tmp_path)
    save = engine.atomic_save
    calls = []
    def interrupted(state, path):
        save(state, path)
        if state["global_step"] == fault_step:
            calls.append(True)
            raise RuntimeError("injected checkpoint-to-ledger interruption")
    monkeypatch.setattr(engine, "atomic_save", interrupted)
    with pytest.raises(RuntimeError, match="injected"):
        engine.train_frequency(cfg, mode="execute", max_steps=2, max_seconds=120)
    assert calls
    monkeypatch.setattr(engine, "atomic_save", save)
    result = engine.train_frequency(replace(cfg, resume=cfg.output_dir + "/last.pt"),
                                    mode="execute", max_steps=2, max_seconds=120)
    assert result["global_step"] == 2


def test_early_stopping_selects_best_epoch_and_survives_interruption(data_root, tmp_path, monkeypatch):
    from training.checkpoint import read_checkpoint
    from training.validation_population import load_population, classify_coverage

    engine = fast_training(monkeypatch)
    official = load_population()
    pairs = [(b, sid) for b in official["bands"] for sid in official["sample_ids"]]
    coverage = classify_coverage(pairs, official["source_sha256"], limited=False)
    # The third evaluation is a mid-epoch pause. It cannot select best or reset patience.
    scores = iter([5.1, 5.2, .5, 4.9, 4.9, 5.0])

    def validation(*args, **kwargs):
        score = next(scores)
        return {**coverage, "items_seen": 4660, "items_expected": 4660, "equal_band_rmse_db": score,
                "bands": {b: {"rmse_db": score, "mae_db": score} for b in official["bands"]}}

    monkeypatch.setattr(engine, "evaluate_model", validation)
    cfg = replace(configuration(data_root, tmp_path), epochs=10, early_stopping_patience=2)
    out = Path(cfg.output_dir)
    paused = engine.train_frequency(cfg, mode="execute", pause_after_steps=5)
    assert (paused["best_validation"]["epoch"], paused["epochs_without_improvement"]) == (1, 1)
    resumed = replace(cfg, resume=str(out / "last.pt"))
    save = engine.atomic_save

    def interrupt_final_write(state, path):
        if state["finalized"] and state["stop_reason"] == "early_stopping":
            raise RuntimeError("interrupted early-stop finalization")
        save(state, path)

    monkeypatch.setattr(engine, "atomic_save", interrupt_final_write)
    with pytest.raises(RuntimeError, match="interrupted early-stop"):
        engine.train_frequency(resumed, mode="execute")
    monkeypatch.setattr(engine, "atomic_save", save)
    final = engine.train_frequency(resumed, mode="execute")
    best = read_checkpoint(out / "best.pt")
    assert (best["epoch"], best["best_metric"]) == (3, 4.9)
    assert (final["epoch"], final["epochs_without_improvement"], final["stop_reason"]) == (5, 2, "early_stopping")
    report = json.loads((out / "result.json").read_text())
    assert report["completed_epochs"] == 5
    assert report["best_validation"] == {"checkpoint": "best.pt", "epoch": 3, "equal_band_rmse_db": 4.9,
                                          "rmse_415mhz": 4.9, "rmse_5775mhz": 4.9}
    assert report["validation"]["equal_band_rmse_db"] == 5.0
    assert engine.train_frequency(resumed, mode="execute")["global_step"] == 10


def test_scaler_fallback_when_unified_api_is_absent(data_root, tmp_path, monkeypatch):
    from training.frequency_engine import train_frequency
    legacy_scaler = torch.cuda.amp.GradScaler
    calls = []

    def legacy(**kwargs):
        calls.append(kwargs)
        return legacy_scaler(**kwargs)

    monkeypatch.delattr(torch.amp, "GradScaler")
    monkeypatch.setattr(torch.cuda.amp, "GradScaler", legacy)
    cfg = configuration(data_root, tmp_path)
    state = train_frequency(cfg, mode="execute", max_steps=1, max_seconds=120)
    assert calls == [{"enabled": False}]
    assert state["global_step"] == 1 and state["scaler"] == {}
    recovered = train_frequency(replace(cfg, resume=cfg.output_dir + "/last.pt"), mode="execute")
    assert recovered["global_step"] == 1 and recovered["scaler"] == {}


@pytest.mark.parametrize("field", ["pl415", "pl58", "mask415", "mask58"])
def test_supervised_checkpoint_rejects_changed_labels(data_root, tmp_path, monkeypatch, field):
    import numpy as np
    from training.frequency_engine import train_frequency
    from training.frequency_checkpoint import load_inference
    from training.evaluation import evaluate_checkpoint
    cfg = configuration(data_root, tmp_path)
    train_frequency(cfg, mode="execute", max_steps=1, max_seconds=120)
    checkpoint = Path(cfg.output_dir) / "last.pt"
    assert evaluate_checkpoint(cfg, checkpoint, max_per_band=1)["metrics"]["items_seen"] == 2
    path = data_root / f"val_{field}.npy"
    value = np.load(path)
    value.flat[0] += 1
    np.save(path, value)
    with pytest.raises(ValueError, match="supervision.*identity"):
        load_inference(checkpoint, data_root=data_root, supervised=True)
    with pytest.raises(ValueError, match="supervision.*identity"):
        evaluate_checkpoint(cfg, checkpoint)

    # Predict still ignores even changed/missing labels, including their stat calls.
    for path in data_root.glob("*.npy"):
        if "_pl" in path.name or "_mask" in path.name:
            path.unlink()
    original_open, original_stat = Path.open, Path.stat
    def guard(method):
        def checked(path, *args, **kwargs):
            assert "_pl" not in path.name and "_mask" not in path.name
            return method(path, *args, **kwargs)
        return checked
    monkeypatch.setattr(Path, "open", guard(original_open))
    monkeypatch.setattr(Path, "stat", guard(original_stat))
    _, inputs, _ = load_inference(checkpoint, data_root=data_root)
    assert not inputs.has_supervision and "target_db" not in inputs[0]


def test_fp32_nonfinite_gradient_keeps_last_good_checkpoint(data_root, tmp_path, monkeypatch):
    import training.frequency_engine as engine
    original_build = engine.build_model
    def build(cfg):
        model = original_build(cfg)
        next(model.parameters()).register_hook(lambda grad: torch.full_like(grad, float("inf")))
        return model
    monkeypatch.setattr(engine, "build_model", build)
    cfg = configuration(data_root, tmp_path)
    with pytest.raises(FloatingPointError, match="nonfinite parameter gradient"):
        engine.train_frequency(cfg, mode="execute", max_steps=1, max_seconds=120)
    ledger = json.loads(Path(cfg.output_dir + ".budget.json").read_text())
    assert ledger["runs"][cfg.experiment]["status"] == "ready"
    assert ledger["runs"][cfg.experiment]["steps"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real CUDA FP16 GradScaler regression")
def test_amp_overflow_commits_scale_and_resumes_actual_updates(data_root, tmp_path, monkeypatch):
    import csv
    import numpy as np
    import training.frequency_engine as engine
    from training.checkpoint import read_checkpoint
    from test_frequency_workflow import write_index
    # Enough batches for scale calibration before the existing empty-epoch guard.
    with (data_root / "train_index.csv").open() as f:
        original_rows = list(csv.DictReader(f))
    rows = [{**original_rows[i % 2], "sample_id": f"train_terrain_{i:02d}", "tx_index": i}
            for i in range(10)]
    write_index(data_root, "train", rows)
    for path in data_root.glob("train_*.npy"):
        if "_pl" in path.name or "_mask" in path.name:
            np.save(path, np.tile(np.load(path), (5, 1, 1) if "_pl" in path.name else (5, 1)))
    cfg = replace(configuration(data_root, tmp_path), device="cuda:0", amp=True)

    def build(_):
        model = torch.nn.Conv2d(1, 1, 1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(20)
        return model

    def forward(model, batch, *, device):
        target = batch["training_target_db"].to(device)
        # A finite raw-dB residual of 20 through an actual FP16 convolution.
        return target + model(torch.zeros_like(target))

    monkeypatch.setattr(engine, "build_model", build)
    monkeypatch.setattr(engine, "forward_batch", forward)
    monkeypatch.setattr(engine, "evaluate_model", lambda *a, **kw: {
        "scope": "synthetic", "equal_band_rmse_db": None,
        "bands": {b: {"rmse_db": None, "mae_db": None} for b in ("415", "58")}})
    options = dict(mode="execute", max_steps=2, max_seconds=120, save_every_steps=1)
    full = engine.train_frequency(cfg, **options)
    split_cfg = replace(cfg, output_dir=cfg.output_dir + "-interrupted")
    commit = engine.BudgetLedger.commit
    def interrupt_after_skip(ledger, checkpoint):
        commit(ledger, checkpoint)
        if ledger.record["consumed"] == 1:
            raise RuntimeError("interrupt after committed overflow")
    monkeypatch.setattr(engine.BudgetLedger, "commit", interrupt_after_skip)
    with pytest.raises(RuntimeError, match="committed overflow"):
        engine.train_frequency(split_cfg, **options)
    saved = read_checkpoint(Path(split_cfg.output_dir) / "last.pt")
    assert saved["global_step"] == saved["budget"]["steps"] == 0
    assert saved["total_consumed"] == saved["budget"]["consumed"] == 1
    assert saved["scaler"]["scale"] == 32768 and not saved["optimizer"]["state"]
    assert float(saved["model"]["bias"]) == 20
    assert saved["history"][0]["skip_reason"] == "amp_overflow"
    assert saved["history"][0]["loss_db2"] == pytest.approx(400)
    assert not saved["history"][0]["optimizer_updated"]
    monkeypatch.setattr(engine.BudgetLedger, "commit", commit)
    resumed = engine.train_frequency(replace(split_cfg, resume=split_cfg.output_dir + "/last.pt"), **options)
    assert resumed["global_step"] == resumed["budget"]["steps"] == 2
    assert resumed["total_consumed"] == resumed["budget"]["consumed"] == 8
    assert resumed["scaler"]["scale"] == 1024
    assert resumed["scheduler"]["last_epoch"] == 0  # eight of ten batches consumed
    assert [h["optimizer_updated"] for h in resumed["history"]] == [False]*6 + [True]*2
    assert all(h["training_seconds"] > 0 for h in resumed["history"])
    assert all(float(v["step"]) == 2 for v in resumed["optimizer"]["state"].values())
    assert float(resumed["model"]["bias"]) < 20
    for key in ("model", "optimizer", "scheduler", "scaler", "rng", "sampler"):
        assert_tree_equal(full[key], resumed[key])

    # Overflow is bounded like other skipped work, including a fully skipped epoch.
    for name, changes, limits, count, reason in (
            ("skips", {}, {"max_skips": 2}, 2, "no_progress"),
            ("time", {}, {"max_seconds": 1e-9}, 1, "time_budget"),
            ("epoch", {"batch_size": 20}, {}, 1, "no_progress")):
        stopped_cfg = replace(cfg, output_dir=cfg.output_dir + "-" + name, **changes)
        terminal = engine.train_frequency(stopped_cfg, **{**options, **limits})
        assert terminal["global_step"] == terminal["budget"]["steps"] == 0
        assert terminal["total_consumed"] == count and terminal["stop_reason"] == reason
        assert terminal["scheduler"]["last_epoch"] == 0 and not terminal["optimizer"]["state"]
        assert terminal["scaler"]["scale"] == 65536 / 2**count
        again = engine.train_frequency(replace(stopped_cfg, resume=stopped_cfg.output_dir + "/last.pt"),
                                       **{**options, **limits})
        assert again["budget"] == terminal["budget"]
        assert again["scaler"] == terminal["scaler"]


def fast_training(monkeypatch):
    """Small model for storage/worker integration; real data pipeline and optimizer."""
    import training.frequency_engine as engine
    class Residual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.1))

        def forward(self, features, baseline):
            return baseline + self.bias
    monkeypatch.setattr(engine, "build_model", lambda cfg: Residual())
    monkeypatch.setattr(engine, "evaluate_model", lambda *a, **kw: {
        "scope": "synthetic", "equal_band_rmse_db": None,
        "bands": {b: {"rmse_db": None, "mae_db": None} for b in ("415", "58")}})
    return engine


@pytest.mark.parametrize("interval, expected", [(0, {0, 2, 3}), (1, {0, 1, 2, 3}), (2, {0, 2, 3})])
def test_periodic_saves_avoid_batch_io(data_root, tmp_path, monkeypatch, interval, expected):
    engine = fast_training(monkeypatch)
    import training.budget as budget
    cfg = configuration(data_root, tmp_path)
    saved, writes = [], []
    save, write = engine.atomic_save, budget.atomic_json
    def saving(state, path):
        saved.append(state["global_step"])
        save(state, path)
    def writing(value, path):
        writes.append(value["runs"][cfg.experiment]["steps"])
        write(value, path)
    monkeypatch.setattr(engine, "atomic_save", saving)
    monkeypatch.setattr(budget, "atomic_json", writing)
    result = engine.train_frequency(cfg, mode="execute", max_steps=3, max_seconds=120,
                                    save_every_steps=interval)
    assert result["global_step"] == 3
    assert set(saved) == set(writes) == expected


def test_unsaved_updates_replay_from_last_checkpoint(data_root, tmp_path, monkeypatch):
    engine = fast_training(monkeypatch)
    from training.checkpoint import read_checkpoint
    cfg = configuration(data_root, tmp_path)
    options = dict(mode="execute", max_steps=3, max_seconds=120, save_every_steps=0)
    full = engine.train_frequency(cfg, **options)
    split = replace(cfg, output_dir=cfg.output_dir + "-crash")
    forward, calls = engine.forward_batch, []
    def interrupted(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError("injected before unsaved second batch")
        return forward(*args, **kwargs)
    monkeypatch.setattr(engine, "forward_batch", interrupted)
    with pytest.raises(RuntimeError, match="injected"):
        engine.train_frequency(split, **options)
    last = read_checkpoint(Path(split.output_dir) / "last.pt")
    assert last["global_step"] == 0
    monkeypatch.setattr(engine, "forward_batch", forward)
    resumed = engine.train_frequency(replace(split, resume=split.output_dir + "/last.pt"), **options)
    for key in ("model", "optimizer", "scheduler", "rng", "sampler"):
        assert_tree_equal(full[key], resumed[key])


def test_persistent_training_workers_match_serial_epochs(data_root, tmp_path, monkeypatch):
    engine = fast_training(monkeypatch)
    cfg = configuration(data_root, tmp_path)
    options = dict(mode="execute", max_steps=4, max_seconds=120)
    serial = engine.train_frequency(cfg, **options)
    workers = replace(cfg, num_workers=1, output_dir=cfg.output_dir + "-workers")
    loaders, original = [], engine.DataLoader
    def loader(*a, **kw):
        value = original(*a, **kw)
        loaders.append(value)
        return value
    monkeypatch.setattr(engine, "DataLoader", loader)
    parallel = engine.train_frequency(workers, **options)
    assert len(loaders) == 1 and loaders[0].persistent_workers and loaders[0].prefetch_factor == 2
    for key in ("model", "optimizer", "scheduler", "sampler"):
        assert_tree_equal(serial[key], parallel[key])
    assert [(x["samples"], x["augmentation"]) for x in serial["history"]] == [
        (x["samples"], x["augmentation"]) for x in parallel["history"]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 integration")
def test_bfloat16_training_and_resume(data_root, tmp_path, monkeypatch):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unsupported")
    engine = fast_training(monkeypatch)
    cfg = replace(configuration(data_root, tmp_path), device="cuda:0", amp=True, amp_dtype="bfloat16")
    monkeypatch.setattr(engine, "build_model", lambda cfg: torch.nn.Conv2d(1, 1, 1))
    dtypes = []
    def forward(model, batch, *, device):
        baseline = batch["baseline_db"].to(device, non_blocking=True)
        residual = model(torch.ones_like(baseline))
        dtypes.append(residual.dtype)
        return baseline + residual.float()
    monkeypatch.setattr(engine, "forward_batch", forward)
    options = dict(mode="execute", max_steps=2, max_seconds=120)
    first = engine.train_frequency(cfg, pause_after_steps=1, **options)
    resumed = engine.train_frequency(replace(cfg, resume=cfg.output_dir + "/last.pt"), **options)
    assert dtypes == [torch.bfloat16, torch.bfloat16]
    assert first["scaler"] == resumed["scaler"] == {}
    assert resumed["global_step"] == 2
