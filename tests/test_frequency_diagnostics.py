"""Independent masking, identity, profile-axis and timing-boundary checks."""
import numpy as np
import pytest
import torch


def asymmetric_pair():
    rr, cc = np.indices((256, 256))
    masks = [(rr % 2 == 0), (cc % 3 == 0)]
    items = {}
    for band, mask, offset in zip(("415", "58"), masks, (10., 40.)):
        target = (offset+rr+cc*.01).astype(np.float32)
        target[~mask] = np.nan
        items[band] = {"sample_id":"fixed_terrain_00", "terrain_id":"fixed_terrain", "band":band,
                       "split":"val", "tx_row":14, "tx_col":27,
                       "raw_dem_m":torch.tensor((rr+cc*.2)[None], dtype=torch.float32),
                       "target_db":torch.from_numpy(target[None]), "valid_mask":torch.from_numpy(mask[None])}
    predictions = np.stack([np.stack([(12+rr+cc*.01), (43+rr+cc*.01)]),
                            np.stack([(11+rr+cc*.01), (44+rr+cc*.01)])]).astype(np.float32)
    return items, predictions


def test_paired_arrays_mask_before_arithmetic_and_use_tx_row():
    from training.diagnostics import paired_arrays, shared_limits
    items, prediction = asymmetric_pair()
    arrays = paired_arrays(items, prediction)
    masks = np.stack([items[b]["valid_mask"][0].numpy() for b in ("415", "58")])
    intersection = masks[0] & masks[1]
    assert np.array_equal(arrays["intersection_mask"], intersection)
    assert np.isnan(arrays["target_db"][~masks]).all()
    assert np.isnan(arrays["absolute_error_db"][:, ~masks]).all()
    assert np.isnan(arrays["gt_difference_db"][~intersection]).all()
    np.testing.assert_allclose(arrays["gt_difference_db"][intersection], 30, atol=3e-5)
    np.testing.assert_allclose(arrays["prediction_difference_db"][0], 31, atol=3e-5)
    np.testing.assert_allclose(arrays["profile_target_db"][0], 24+np.arange(256)*.01, atol=2e-6)
    assert int(arrays["profile_row"]) == 14
    assert np.isnan(arrays["profile_prediction_db"][:, 1, ~masks[1,14]]).all()
    assert np.isnan(arrays["profile_gt_difference_db"][~intersection[14]]).all()
    limits = shared_limits([arrays])
    assert limits["pathloss_db"][0] <= 10 and limits["pathloss_db"][1] >= prediction.max()
    assert limits["absolute_error_db"][0] == 0 and limits["absolute_error_db"][1] >= 4
    # Nonoverlapping masks must yield no GT difference, not fill-value artifacts.
    items["58"]["valid_mask"] = ~items["415"]["valid_mask"]
    items["58"]["target_db"] = torch.ones((1,256,256))*40
    assert np.isnan(paired_arrays(items, prediction)["gt_difference_db"]).all()


@pytest.mark.parametrize("field,value", [("sample_id","wrong"), ("tx_row",15), ("band","415"), ("split","test")])
def test_reject_mismatched_pair(field, value):
    from training.diagnostics import paired_arrays
    items, prediction = asymmetric_pair()
    items["58"][field] = value
    with pytest.raises(ValueError):
        paired_arrays(items, prediction)


def test_prepared_input_matches_dataset_and_recomputes(data_root, tmp_path, monkeypatch):
    from test_frequency_training import configuration
    from data.loader import dataset_from_config
    from training.benchmark import prepare_from_memory
    from training.config import resolve_config
    import training.benchmark as benchmark
    cfg = configuration(data_root, tmp_path)
    dataset = dataset_from_config(cfg,"val",input_only=True)
    sample = dataset[0]
    dem = sample["raw_dem_m"][0].numpy().copy()
    calls=[]
    original = benchmark.physical_geometry
    def geometry(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(benchmark,"physical_geometry",geometry)
    for _ in range(2):
        result = prepare_from_memory(dem,(sample["tx_row"],sample["tx_col"]),"415",dataset.normalization,cfg)
        assert torch.equal(result["features"][0],sample["features"])
        assert torch.equal(result["baseline_db"][0],sample["baseline_db"])
    assert len(calls)==2


def test_benchmark_times_recomputed_pipeline_and_resident_network(tmp_path, monkeypatch):
    import training.benchmark as benchmark
    events=[]
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=torch.nn.Parameter(torch.zeros(()))
    model=Model()
    def prepare(*args):
        events.append("geometry_normalization")
        return {"features":torch.zeros(1,7,256,256), "baseline_db":torch.zeros(1,1,256,256),
                "frequency_hz":torch.tensor([415e6])}
    def transfer(batch, device):
        events.append("transfer")
        return batch
    def forward(model, batch):
        assert not torch.is_grad_enabled() and not model.training
        assert not torch.backends.cudnn.allow_tf32
        events.append("forward")
        return torch.zeros(1,1,256,256)
    def cpu(value):
        events.append("cpu_copy")
        return value.cpu().numpy()
    def clock():
        events.append("clock")
        return len(events)*.001
    monkeypatch.setattr(benchmark,"prepare_from_memory",prepare)
    monkeypatch.setattr(benchmark,"device_batch",transfer)
    monkeypatch.setattr(benchmark,"forward_batch",forward)
    monkeypatch.setattr(benchmark,"cpu_map",cpu)
    monkeypatch.setattr(benchmark,"synchronize",lambda device:events.append("sync"))
    monkeypatch.setattr(benchmark.time,"perf_counter",clock)
    report, value = benchmark.benchmark_case(model, np.zeros((256,256)), (14,27), "415", None, None,
                                              device="cpu",warmups=1,repeats=2)
    clock_indices=[i for i,event in enumerate(events) if event=="clock"]
    windows=[events[i+1:j] for i,j in zip(clock_indices[::2],clock_indices[1::2])]
    assert windows == [["forward","sync"]]*2 + [
        ["geometry_normalization","transfer","forward","cpu_copy","sync"]]*2
    assert events.count("geometry_normalization")==4  # one preparation + 1 warmup + 2 timed
    assert value.shape==(1,256,256)
    for part in ("network","raw_to_cpu"):
        assert len(report[part]["milliseconds"])==2
        assert report[part]["median_ms"]>0


def test_legacy_renderer_passes_explicit_frequency(data_root, tmp_path):
    from test_frequency_training import configuration
    from data.loader import dataset_from_config
    from training.reporting import render_examples
    cfg=configuration(data_root,tmp_path)
    dataset=dataset_from_config(cfg,"val")
    class ExplicitFrequency(torch.nn.Module):
        model_kind="frequency_unet"
        def forward(self,features,baseline,frequency):
            assert frequency is not None and float(frequency[0])==415e6
            return baseline
    output=tmp_path.parent/(tmp_path.name+"-render")
    output.mkdir()
    render_examples(ExplicitFrequency(),dataset,[{"band":"415","sample_id":"val_terrain_00"}],output)
    assert (output/"example-000.png").is_file()
    assert np.load(output/"example-000.npz")["prediction_db"].shape==(256,256)


def test_sizes_separate_weights_from_optimizer_checkpoint(tmp_path):
    from training.benchmark import model_size
    model=torch.nn.Linear(64,64)
    checkpoint=tmp_path/"checkpoint.pt"
    torch.save({"model":model.state_dict(),"optimizer":{"exp_avg":torch.ones(64,64),
                                                         "exp_avg_sq":torch.ones(64,64)}},checkpoint)
    pure=tmp_path/"weights.pt"
    sizes=model_size(model,checkpoint,pure)
    assert sizes["parameters"]==64*64+64
    assert sizes["state_dict_bytes"]==pure.stat().st_size < sizes["checkpoint_bytes"]==checkpoint.stat().st_size
    saved=torch.load(pure,weights_only=True)
    assert set(saved)=={"weight","bias"}
    torch.testing.assert_close(saved["weight"],model.weight)


from test_frequency_workflow import data_root
