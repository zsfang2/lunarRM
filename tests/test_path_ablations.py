"""Physical references, cache/augmentation parity, and checkpoint replay for path ablations."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from test_frequency_workflow import data_root
from data.features import profile_features
from data.path_features import PathFeatureStore, prepare_profiles
from data.loader import LunarInputDataset, dataset_from_config
from data.normalization import fit_normalization
from data.transforms import spatial_transform
from models.network import build_model, forward_batch
from training.config import resolve_config


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("code", range(8))
def test_profile_rotation_and_frequency_reference(code, tmp_path):
    rr, cc = np.indices((12, 12))
    dem = (.2*rr + .1*cc).astype(np.float32)
    dem[5:7, :] += 8
    tx = (2, 3)
    geometry = {"spacing_m": 1., "tx_agl_m": 3., "rx_agl_m": 1., "min_distance_m": .001}
    store = PathFeatureStore(tmp_path / "cache", data_root=tmp_path / "data", geometry=geometry)
    features = store.get(dem, tx)
    marker = np.zeros_like(dem); marker[tx] = 1
    moved_tx = tuple(int(v) for v in np.argwhere(spatial_transform(marker, code))[0])
    transformed = profile_features(spatial_transform(dem, code), moved_tx, 5775e6)
    expected_clear = spatial_transform(features[0], code)
    np.testing.assert_allclose(transformed["clearance_m"], expected_clear, atol=1e-6)
    np.testing.assert_allclose(transformed["fresnel"], spatial_transform(features[1], code)*np.sqrt(5.775), atol=2e-6)
    assert transformed["los"].any() and (~transformed["los"]).any()
    np.testing.assert_array_equal(store.get(dem, tx), features)


def test_flat_profile_matches_antenna_line():
    dem = np.zeros((1, 9))
    # Interior t=1/8..7/8, gap=3-2t. Minimum gap=1.25 at t=7/8.
    result = profile_features(dem, (0, 0), 1e9)
    t = np.arange(1, 8)/8
    ratio = (3-2*t)/np.sqrt((299792458/1e9)*np.sqrt(68)*t*(1-t))
    assert result["clearance_m"][0, 8] == pytest.approx(1.25)
    assert result["fresnel"][0, 8] == pytest.approx(ratio.min())
    assert result["los"].all()
    dem[0,4] = 20
    blocked = profile_features(dem, (0, 0), 1e9)
    assert blocked["clearance_m"][0,8] == pytest.approx(-18)


def test_all_variants_and_capacity():
    counts = []
    for name, channels, width in (("frequency_film",7,32), ("frequency_los",8,32),
                                  ("frequency_clearance",9,32), ("frequency_fresnel",10,32),
                                  ("frequency_wide",7,64)):
        cfg = resolve_config(experiment=name, overrides={"device":"cpu"})
        model = build_model(cfg)
        assert len(cfg.features) == channels and cfg.width == width and cfg.film_enabled
        output = model(torch.randn(2,channels,32,32), torch.zeros(2,1,32,32), torch.tensor([415e6,5775e6]))
        assert output.shape == (2,1,32,32) and torch.isfinite(output).all()
        output.square().mean().backward()
        assert model.backbone.enc1.block[0].weight.grad is not None
        counts.append(sum(p.numel() for p in model.parameters()))
    assert counts[0] == 7911009
    assert 3.8 < counts[-1]/counts[0] < 4.1


def test_incremental_variants_share_initial_predictor():
    baseline = build_model(resolve_config(experiment="frequency_film"))
    x = torch.randn(1,7,32,32)
    f = torch.tensor([415e6])
    expected = baseline.residual_db(x, f)
    for name in ("frequency_los", "frequency_clearance", "frequency_fresnel"):
        model = build_model(resolve_config(experiment=name))
        reference = dict(baseline.named_parameters())
        for key, value in model.named_parameters():
            if key == "backbone.enc1.block.0.weight":
                assert torch.equal(value[:,:7], reference[key])
                assert torch.count_nonzero(value[:,7:]) == 0
            else:
                assert torch.equal(value, reference[key]), key
        extended = torch.cat((x, torch.randn(1,model.channels-7,32,32)), dim=1)
        actual = model.residual_db(extended,f)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
        actual.square().mean().backward()
        assert torch.count_nonzero(model.backbone.enc1.block[0].weight.grad[:,7:]) > 0


def test_train_only_scales_cache_augmentation_and_checkpoint(data_root, tmp_path, monkeypatch):
    from training.frequency_engine import train_frequency
    from training.frequency_checkpoint import load_inference
    base = fit_normalization(LunarInputDataset(data_root, "train"))
    cache = tmp_path.parent / (tmp_path.name + "-profiles")
    # Block all label access during preprocessing.
    original_open = np.load
    def guarded(path, *args, **kwargs):
        assert "_pl" not in str(path) and "_mask" not in str(path)
        return original_open(path, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(np, "load", guarded)
        norm = prepare_profiles(data_root, cache, base, workers=0, splits=("train",))
    replay = prepare_profiles(data_root, cache, base, workers=1, splits=("train",))
    assert replay.identity == norm.identity
    assert norm.to_dict()["statistics"] == base.to_dict()["statistics"]
    stats = norm.to_dict()["path_statistics"]
    store = PathFeatureStore(cache, data_root=data_root, geometry=base.to_dict()["geometry_config"])
    raw = LunarInputDataset(data_root, "train")
    arrays = [store.get(raw.store.array("hm")[int(r["hm_row"])], (int(r["tx_row"]), int(r["tx_col"]))) for r in raw.rows]
    squares = np.mean(np.stack(arrays).astype(np.float64)**2, axis=(0,2,3))
    assert stats["rms_clearance_m"] == pytest.approx(np.sqrt(squares[0]))
    assert stats["rms_fresnel"] == pytest.approx(np.sqrt(squares[1]*(.415+5.775)/2))
    file = tmp_path.parent / (tmp_path.name + "-path-norm.json")
    norm.save(file)
    cfg = resolve_config(experiment="frequency_fresnel", overrides={"data_root":str(data_root),
        "device":"cpu", "cache_dir":str(cache), "normalization_file":str(file), "batch_size":2,
        "epochs":3, "output_dir":str(tmp_path.parent / (tmp_path.name + "-path-run"))})
    ds = dataset_from_config(cfg, "train", augment=True)
    monkeypatch.setattr("data.loader.augment_code", lambda *a: 5)
    first = ds[0]
    np.testing.assert_array_equal(first["raw_path_features"], spatial_transform(arrays[0],5))
    assert first["features"].shape == (10,256,256)
    with pytest.raises(ValueError, match="sampling step"):
        dataset_from_config(replace(cfg, profile_step_m=2.), "train")
    # Actual optimizer updates, then exact save/load/resume of the new input contract.
    state = train_frequency(cfg, mode="execute", max_steps=2, max_seconds=120, pause_after_steps=1)
    assert state["global_step"] == 1 and "path_statistics" in state["normalization"]
    final = train_frequency(replace(cfg, resume=cfg.output_dir+"/last.pt"), mode="execute", max_steps=2, max_seconds=120)
    assert final["global_step"] == 2
    assert (Path(cfg.output_dir)/"metrics.csv").is_file()
    file.unlink()
    for p in data_root.glob("val_*.npy"):
        if "_pl" in p.name or "_mask" in p.name:
            p.unlink()
    model, inputs, _ = load_inference(cfg.output_dir+"/last.pt", supervised=False)
    sample = inputs[0]
    batch = {"features":sample["features"][None], "baseline_db":sample["baseline_db"][None],
             "frequency_hz":torch.tensor([sample["frequency_hz"]])}
    with torch.inference_mode():
        assert torch.isfinite(forward_batch(model,batch)).all()


def test_boundary_stats_do_not_use_invalid_labels():
    from training.error_analysis import check_math
    check_math()


def test_experiment_launcher_records_overrides(tmp_path):
    import json
    import os
    import subprocess
    root = Path(__file__).resolve().parents[1]
    stub = tmp_path / "python-stub"
    stub.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
a=sys.argv[1:]
with open(os.environ['CAPTURE'], 'a') as f:
    f.write(json.dumps(a)+'\\n')
if 'train.py' in a:
    output=Path(a[a.index('--output-dir')+1])
    output.mkdir(parents=True)
    (output/'best.pt').touch()
''')
    stub.chmod(0o755)
    capture = tmp_path / "argv.jsonl"
    env = {**os.environ, "LUNAR_PYTHON":str(stub), "BACKGROUND":"false", "GPU_ID":"1",
           "BATCH_SIZE":"8", "LR":"0.0002", "EPOCHS":"3", "RUN_DIR":str(tmp_path / "run"),
           "CAPTURE":str(capture)}
    subprocess.run(["bash", str(root/"experiments/wider_unet/train.sh")], env=env, cwd=tmp_path, check=True)
    train, evaluate = [json.loads(line) for line in capture.read_text().splitlines()]
    assert train[train.index('--config')+1] == 'experiments/wider_unet/config.json'
    for flag, value in (('-gpu','1'),('--batch-size','8'),('--lr','0.0002'),('--epochs','3'),('--seed','42')):
        assert train[train.index(flag)+1] == value
    assert evaluate[:2] == ['-m','training.error_analysis']
    assert evaluate[evaluate.index('--checkpoint')+1] == str(tmp_path/'run/best.pt')
    # A repeated invocation preserves the previous run and does not launch again.
    result = subprocess.run(["bash", str(root/"experiments/wider_unet/train.sh")], env=env, capture_output=True)
    assert result.returncode != 0 and len(capture.read_text().splitlines()) == 2


def test_comparison_checks_population_and_actual_training(tmp_path):
    import copy
    import json
    from training.compare import compare_reports
    config = resolve_config(experiment="frequency_film").to_dict()
    report = {"scope":"full", "data_identity":{"val":"same"}, "training_data_identity":{"train":"same"},
              "training_rows":[0,1], "base_normalization_statistics":{"scale":1}, "config":config,
              "completed_training_epochs":config["epochs"], "training_stop_reason":"step_budget",
              "skipped_batches":0, "model":{"parameters":7911009}, "best_epoch":10,
              "equal_band_rmse_db":5., "training_code_identity":{"commit":"fixture"},
              "bands":{b:{"total":{"rmse_db":score}, "groups":{
                  "near_target_boundary":[{}, {"rmse_db":score+1}],
                  "fresnel_sampled":[{}, {"rmse_db":score+2}]}} for b,score in (("415",4.),("58",6.))}}
    a,b=tmp_path/'a',tmp_path/'b'
    a.mkdir(); b.mkdir()
    (a/'metrics.json').write_text(json.dumps(report))
    other=copy.deepcopy(report)
    other['equal_band_rmse_db']=4.5
    other['config']['batch_size']=8
    other['completed_training_epochs']=1
    (b/'metrics.json').write_text(json.dumps(other))
    rows=compare_reports([a,b],tmp_path/'comparison')
    assert rows[1]['delta_rmse_db'] == -.5
    assert 'batch_size' in rows[1]['changed_training_controls']
    assert 'training_incomplete' in rows[1]['changed_training_controls']
    other['training_data_identity']={'train':'different'}
    (b/'metrics.json').write_text(json.dumps(other))
    with pytest.raises(ValueError,match='training population'):
        compare_reports([a,b],tmp_path/'invalid')
