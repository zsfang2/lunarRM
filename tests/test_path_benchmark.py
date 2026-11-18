"""CPU/device physical parity and uncached inference timing contracts."""

import numpy as np
import pytest
import torch

from data.features import profile_features
from data.torch_profiles import profile_features_torch
from test_frequency_workflow import data_root
from test_frequency_prediction import checkpoint


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("shape,tx,step,spacing", [((1, 1), (0, 0), 1., 1.),
    ((1, 9), (0, 0), 1., 1.), ((9, 1), (8, 0), .7, 1.3),
    ((17, 19), (0, 18), 1., 1.), ((17, 19), (8, 9), 2.1, .7)])
def test_device_profiles_match_reference(device, shape, tx, step, spacing):
    rr, cc = np.indices(shape)
    dem = (300 + .3*rr + .1*cc).astype(np.float32)
    dem[shape[0]//2, :] += 12
    kwargs = {"step_m": step, "spacing_m": spacing}
    reference = profile_features(dem, tx, 5775e6, **kwargs)
    actual = profile_features_torch(torch.tensor(dem, dtype=torch.float64, device=device), tx,
                                    5775e6, chunk_size=7, **kwargs)
    for key in ("clearance_m", "fresnel"):
        np.testing.assert_allclose(actual[key].cpu(), reference[key], atol=2e-10, rtol=1e-10)
    np.testing.assert_array_equal(actual["los"].cpu(), reference["los"])


def test_grazing_path_preserves_sign_and_frequency_scaling():
    # For Rx at column 8, antenna line is 2 m at column 4; test both sides of it.
    for epsilon in (0., -1e-5, 1e-5):
        dem = np.zeros((1, 9), np.float32)
        dem[0, 4] = 2+epsilon
        reference = profile_features(dem, (0, 0), 415e6)
        tensor = torch.tensor(dem, dtype=torch.float64)
        low = profile_features_torch(tensor, (0, 0), 415e6)
        high = profile_features_torch(tensor, (0, 0), 5775e6)
        np.testing.assert_array_equal(low["los"], reference["los"])
        torch.testing.assert_close(high["fresnel"], low["fresnel"]*np.sqrt(5775/415))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_integer_length_cuda_ray_has_same_sampling_count():
    # sqrt(27**2+120**2)=123; CUDA hypot can overshoot by one ULP, then ceil=124.
    rr, cc = np.indices((28, 121))
    dem = (200 + np.sin(cc*.3)*3 + np.cos(rr*.4)).astype(np.float32)
    expected = profile_features(dem, (0, 0), 1e9)
    actual = profile_features_torch(torch.tensor(dem, dtype=torch.float64, device="cuda:0"), (0, 0), 1e9)
    for name in ("clearance_m", "fresnel"):
        np.testing.assert_allclose(actual[name].cpu(), expected[name], atol=2e-10, rtol=1e-10)


def test_uncached_inputs_match_training_and_require_statistics(data_root, tmp_path, monkeypatch):
    from data.loader import LunarInputDataset, dataset_from_config
    from data.normalization import fit_normalization
    from data.path_features import prepare_profiles
    from training.benchmark import prepare_from_memory
    from training.config import resolve_config
    base = fit_normalization(LunarInputDataset(data_root, "train"))
    cache = tmp_path.parent/(tmp_path.name+"-cache")
    norm = prepare_profiles(data_root, cache, base, workers=0, splits=("train",))
    normfile = tmp_path.parent/(tmp_path.name+"-norm.json")
    norm.save(normfile)
    cfg = resolve_config(experiment="frequency_fresnel", overrides={"device": "cpu",
        "data_root": str(data_root), "normalization_file": str(normfile), "cache_dir": str(cache)})
    sample = dataset_from_config(cfg, "val", input_only=True)[0]
    dem, tx = sample["raw_dem_m"][0].numpy(), (sample["tx_row"], sample["tx_col"])
    with pytest.raises(ValueError, match="frozen train path statistics"):
        prepare_from_memory(dem, tx, "415", base, cfg)
    # No feature cache can be consulted even when cfg.cache_dir points to one.
    monkeypatch.setattr("data.path_features.PathFeatureStore.get", lambda *a, **kw: pytest.fail("cache read"))
    for backend in ("numpy", "torch"):
        batch = prepare_from_memory(dem, tx, "415", norm, cfg, profile_backend=backend)
        torch.testing.assert_close(batch["features"][0], sample["features"], atol=2e-6, rtol=2e-6)
        assert torch.equal(batch["baseline_db"][0], sample["baseline_db"])


def test_benchmark_recomputes_profiles_inside_each_pipeline_timing(monkeypatch):
    import training.benchmark as benchmark
    events = []
    class Model(torch.nn.Module):
        pass
    def prepare(*args, **kwargs):
        assert kwargs["profile_backend"] == "torch"
        events.append("profiles")
        return {"features": torch.zeros(1, 10, 256, 256)}
    def forward(*args):
        events.append("network")
        return torch.zeros(1, 1, 256, 256)
    def clock():
        events.append("clock")
        return len(events)*.01
    monkeypatch.setattr(benchmark, "prepare_from_memory", prepare)
    monkeypatch.setattr(benchmark, "forward_batch", forward)
    monkeypatch.setattr(benchmark.time, "perf_counter", clock)
    benchmark.benchmark_case(Model(), None, None, "415", None, None, warmups=1, repeats=2,
                              prepare_options={"profile_backend": "torch"})
    marks = [i for i, e in enumerate(events) if e == "clock"]
    windows = [events[i+1:j] for i, j in zip(marks[::2], marks[1::2])]
    assert windows == [["network"]]*2 + [["profiles", "network"]]*2


def test_grazing_difference_records_binary_disagreement():
    from training.path_benchmark import difference
    ref = {"clearance_m": np.array([1e-10, 1.]), "fresnel": np.array([1e-11, 2.]),
           "los": np.array([True, True])}
    actual = {**ref, "los": np.array([False, True])}
    report = difference(ref, actual)
    assert report["los_changed_pixels"] == 1
    assert report["los_changed_reference_max_abs_clearance_m"] == 1e-10


def test_prediction_uses_device_profiles_without_cache(checkpoint, data_root, tmp_path, monkeypatch):
    from data.loader import LunarInputDataset
    from data.normalization import FrozenNormalization
    from data.path_features import prepare_profiles
    from models.network import build_model
    from training.checkpoint import read_checkpoint, atomic_save
    from training.config import resolve_config
    from training.frequency_checkpoint import input_output_contract
    from training.prediction import predict_maps, read_manifest
    state = read_checkpoint(checkpoint)
    base = FrozenNormalization(state["normalization"])
    cache = tmp_path.parent/(tmp_path.name+"-prediction-cache")
    norm = prepare_profiles(data_root, cache, base, workers=0, splits=("train",))
    cfg = resolve_config(experiment="frequency_fresnel", overrides={"device": "cpu", "data_root": str(data_root),
        "normalization_file": str(tmp_path.parent/"unused-path-normalization.json"), "cache_dir": str(cache)})
    model = build_model(cfg)
    # Nonzero extra-channel weights make output comparison sensitive to the inputs.
    with torch.no_grad():
        torch.manual_seed(42)
        model.backbone.enc1.block[0].weight[:, 7:].normal_(0, .01)
    state.update(config=cfg.to_dict(), normalization=norm.to_dict(), model=model.state_dict(),
                 contract=input_output_contract(cfg, norm))
    path = tmp_path.parent/(tmp_path.name+"-path-inference.pt")
    atomic_save(state, path)
    for file in data_root.glob("*.npy"):
        if "_pl" in file.name or "_mask" in file.name:
            file.unlink()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    outputs = []
    for backend in ("numpy", "torch"):
        if backend == "torch":
            monkeypatch.setattr("data.path_features.PathFeatureStore.get", lambda *a, **kw: pytest.fail("cache access"))
        out = tmp_path.parent/(tmp_path.name+"-"+backend)
        result = predict_maps(path, data_root=data_root, split="test", output_dir=out, device=device,
                              batch_size=1, sample_ids=["test_terrain_01"], profile_backend=backend)
        manifest, files = read_manifest(result["manifest"])
        if backend == "torch":
            assert manifest["execution"]["path_feature_execution"] == "torch_recompute"
        outputs.append({k: np.load(v) for k, v in files.items()})
    for key in outputs[0]:
        np.testing.assert_allclose(outputs[0][key], outputs[1][key], atol=3e-5, rtol=1e-6)
