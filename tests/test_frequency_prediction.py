"""Input-only public prediction and ordered raw-dB map export contracts."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from test_frequency_workflow import data_root
from test_frequency_training import configuration


def template(path, ids, header=("ID", "PL")):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows((identity, -999) for identity in ids)
    return path


@pytest.fixture
def checkpoint(data_root, tmp_path):
    from data.normalization import FrozenNormalization
    from models.network import build_model
    from training.frequency_checkpoint import input_output_contract
    from training.checkpoint import atomic_save
    cfg = configuration(data_root, tmp_path)
    norm = FrozenNormalization.from_file(cfg.normalization_file)
    # Inference fixture only: no optimizer execution or claimed trained accuracy.
    state = {k: {} for k in ("optimizer", "scheduler", "scaler", "rng", "sampler", "budget",
                             "execution", "data_identity", "code_identity")}
    state.update(format_version=2, resume_granularity="consumed_batch_boundary", config=cfg.to_dict(),
                 model=build_model(cfg).state_dict(), normalization=norm.to_dict(),
                 contract=input_output_contract(cfg, norm), epoch=0, global_step=0, total_consumed=0,
                 consecutive_skips=0, validation=None, best_metric=None, history=[], pending=None, finalized=False)
    path = Path(cfg.output_dir + "-inference.pt")
    atomic_save(state, path)
    Path(cfg.normalization_file).unlink()
    return path


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_public_label_free_prediction_export(data_root, checkpoint, tmp_path, monkeypatch):
    from predict import main
    # Neither inference nor export can even stat labels, including train labels.
    for p in data_root.glob("*.npy"):
        if "_pl" in p.name or "_mask" in p.name:
            p.unlink()
    original_open, original_stat = Path.open, Path.stat
    def guard(fn):
        def checked(path, *args, **kwargs):
            assert "_pl" not in path.name and "_mask" not in path.name, path
            return fn(path, *args, **kwargs)
        return checked
    monkeypatch.setattr(Path, "open", guard(original_open))
    monkeypatch.setattr(Path, "stat", guard(original_stat))
    out = tmp_path.parent / (tmp_path.name + "-pred")
    ids = ["pl58_test_terrain_01_65535", "pl415_test_terrain_00_257",
           "pl58_test_terrain_00_3", "pl415_test_terrain_01_512"]
    source = template(tmp_path.parent / (tmp_path.name + ".csv"), ids)
    main(["--checkpoint", str(checkpoint), "--data-root", str(data_root), "--split", "test",
          "--device", "cpu", "--output-dir", str(out), "--batch-size", "2",
          "--sample-ids", "test_terrain_01", "test_terrain_00", "--template", str(source)])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["split"] == "test" and manifest["units"] == "dB" and len(manifest["maps"]) == 4
    maps = {}
    for record in manifest["maps"]:
        path = out / record["path"]
        value = np.load(path, allow_pickle=False)
        assert value.shape == (1, 256, 256) and value.dtype == np.float32 and np.isfinite(value).all()
        assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        maps[(record["band"], record["sample_id"])] = value
    rows = list(csv.DictReader((out / "predictions.csv").open()))
    assert [r["ID"] for r in rows] == ids
    for row in rows:
        prefix, tail = row["ID"].split("_", 1)
        sid, pixel = tail.rsplit("_", 1)
        assert float(row["PL"]) == float(maps[(prefix[2:], sid)].reshape(-1)[int(pixel)])
    other_csv = out / "standalone.csv"
    main(["--manifest", str(out / "manifest.json"), "--template", str(source), "--csv", str(other_csv)])
    assert other_csv.read_bytes() == (out / "predictions.csv").read_bytes()
    with pytest.raises(SystemExit):
        main(["--manifest", str(out / "manifest.json"), "--template", str(source), "--csv", str(other_csv)])


def test_prediction_preflight_refuses_bad_selection_and_destinations(data_root, checkpoint, tmp_path, monkeypatch):
    from training.prediction import predict_maps
    def no_forward(*args, **kwargs):
        pytest.fail("invalid request reached inference")
    monkeypatch.setattr("training.prediction.forward_batch", no_forward)
    out = tmp_path.parent / (tmp_path.name + "-bad")
    for ids in (["absent"], ["val_terrain_00", "val_terrain_00"], []):
        with pytest.raises(ValueError):
            predict_maps(checkpoint, data_root=data_root, split="val", output_dir=out, sample_ids=ids)
        assert not out.exists()
    for destination in (data_root / "predictions", data_root):
        with pytest.raises(ValueError):
            predict_maps(checkpoint, data_root=data_root, split="val", output_dir=destination)
    source = template(tmp_path.parent / (tmp_path.name + "-overlap.csv"), ["pl415_val_terrain_00_0"])
    for csv_path in (out / "manifest.json", out / "maps/00000000.npy"):
        with pytest.raises(ValueError):
            predict_maps(checkpoint, data_root=data_root, split="val", output_dir=out,
                         template=source, csv_path=csv_path)
        assert not out.exists()
    out.mkdir()
    with pytest.raises(ValueError):
        predict_maps(checkpoint, data_root=data_root, split="val", output_dir=out)
    (data_root / "test_index.csv").unlink()
    with pytest.raises(FileNotFoundError, match="test"):
        predict_maps(checkpoint, data_root=data_root, split="test", output_dir=out / "missing-test")


def test_requested_frequency_is_selected_before_forward(data_root, checkpoint, tmp_path_factory, monkeypatch):
    from predict import main
    from training import prediction
    calls = []
    original = prediction.forward_batch

    def record(model, batch, **kwargs):
        calls.append(batch["frequency_hz"].tolist())
        return original(model, batch, **kwargs)

    monkeypatch.setattr(prediction, "forward_batch", record)
    output = tmp_path_factory.mktemp("single-map") / "pred"
    main(["--checkpoint", str(checkpoint), "--split", "test", "--sample-ids", "test_terrain_00",
          "--output-dir", str(output), "--frequency-hz", "5775000000"])
    manifest, maps = prediction.read_manifest(output / "manifest.json")
    assert manifest["bands"] == ["58"] and len(maps) == 1
    saved = np.load(maps["58", "test_terrain_00"])[0]
    dem = np.load(data_root / "test_hm.npy")[0]
    predictor = prediction.SingleFrequencyPredictor(checkpoint)
    np.testing.assert_allclose(predictor((11, 47), dem, 5775e6), saved, atol=1e-5)
    assert predictor((11, 47), dem, 415e6).shape == (256, 256)
    with pytest.raises(ValueError, match="frequency_hz"):
        predictor((11, 47), dem, 500e6)
    assert calls == [[5775e6], [5775e6], [415e6]]


def test_nonfinite_model_output_never_publishes_manifest(data_root, checkpoint, tmp_path, monkeypatch):
    from training.prediction import predict_maps
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    def invalid_forward(model, batch, **kwargs):
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        return torch.full((len(batch["sample_id"]), 1, 256, 256), float("inf"))
    monkeypatch.setattr("training.prediction.forward_batch", invalid_forward)
    out = tmp_path.parent / (tmp_path.name + "-nonfinite")
    with pytest.raises(ValueError, match="finite"):
        predict_maps(checkpoint, data_root=data_root, split="val", output_dir=out)
    assert not (out / "manifest.json").exists()
    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32


def known_maps(tmp_path):
    """Asymmetric row/column values independent of the exporter implementation."""
    from training.prediction import publish_map, write_manifest
    out = tmp_path / "known"
    out.mkdir()
    rr, cc = np.indices((256, 256))
    records = []
    for band, offset in (("415", -200.), ("58", 100.)):
        value = (offset + rr*2 + cc*.125)[None].astype(np.float32)
        records.append(publish_map(out, len(records), "terrain_with_parts_00", band, value))
    manifest = {"format_version": 1, "kind": "full_pathloss_maps", "split": "test", "units": "dB",
                "shape": [1, 256, 256], "dtype": "float32", "flatten_order": "C",
                "data_root": str(tmp_path / "source"), "bands": ["415", "58"],
                "sample_ids": ["terrain_with_parts_00"], "maps": records,
                "checkpoint": {"sha256": "a"*64}, "normalization_id": "b"*64}
    return write_manifest(out, manifest)


def test_asymmetric_order_and_signed_values(tmp_path):
    from training.prediction import export_template
    manifest = known_maps(tmp_path)
    ids = ["pl58_terrain_with_parts_00_257", "pl415_terrain_with_parts_00_3",
           "pl58_terrain_with_parts_00_512", "pl415_terrain_with_parts_00_65535"]
    source = template(tmp_path / "small.csv", ids)
    export_template(manifest, source, tmp_path / "export.csv")
    rows = list(csv.DictReader((tmp_path / "export.csv").open()))
    assert [row["ID"] for row in rows] == ids
    assert [float(row["PL"]) for row in rows] == [102.125, -199.625, 104., 341.875]


@pytest.mark.parametrize("ids", [["pl415_terrain_with_parts_00_0"]*2, ["pl415_missing_0"],
    ["pl415_terrain_with_parts_00_65536"], ["pl415_terrain_with_parts_00_-1"],
    ["pl58__0"], ["pl5800_terrain_with_parts_00_0"], ["pl415_terrain_with_parts_00_1.5"], []])
def test_template_rejects_invalid_rows(tmp_path, ids):
    from training.prediction import export_template
    manifest = known_maps(tmp_path)
    source = template(tmp_path / "bad.csv", ids)
    with pytest.raises(ValueError):
        export_template(manifest, source, tmp_path / "out.csv")
    assert not (tmp_path / "out.csv").exists()


@pytest.mark.parametrize("damage", ["duplicate", "missing", "shape", "nan", "hash", "path", "frequency", "header"])
def test_rejects_damaged_maps_and_metadata(tmp_path, damage):
    from training.prediction import export_template
    manifest_path = known_maps(tmp_path)
    value = json.loads(manifest_path.read_text())
    record = value["maps"][0]
    if damage == "duplicate":
        value["maps"].append(record.copy())
    elif damage == "missing":
        value["maps"].pop()
    elif damage in ("shape", "nan"):
        path = manifest_path.parent / record["path"]
        array = np.zeros((1, 128, 256) if damage == "shape" else (1, 256, 256), dtype=np.float32)
        if damage == "nan":
            array[0, 0, 0] = np.nan
        np.save(path, array)
        record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    elif damage == "hash":
        record["sha256"] = "0"*64
    elif damage == "path":
        record["path"] = "../escape.npy"
    elif damage == "frequency":
        record["frequency_hz"] = 5800e6
    manifest_path.write_text(json.dumps(value))
    source = template(tmp_path / "small.csv", ["pl415_terrain_with_parts_00_0"],
                      header=("PL", "ID") if damage == "header" else ("ID", "PL"))
    with pytest.raises(ValueError):
        export_template(manifest_path, source, tmp_path / "out.csv")
    assert not (tmp_path / "out.csv").exists()


@pytest.mark.parametrize("frequency", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_evaluation_precision_scope_and_restoration(data_root, checkpoint, monkeypatch, frequency, failure):
    import training.evaluation as evaluation
    from training.frequency_checkpoint import load_inference
    from data.loader import LunarDataset
    if frequency:
        model, dataset, _ = load_inference(checkpoint, data_root=data_root, supervised=True)
    else:
        model, dataset = torch.nn.Identity(), LunarDataset(data_root, "val")
    model.train()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    calls = []
    def probe(model, batch, **kwargs):
        assert not model.training
        assert torch.backends.cuda.matmul.allow_tf32 is (not frequency)
        assert torch.backends.cudnn.allow_tf32 is (not frequency)
        product = torch.mm(torch.ones(2, 2), torch.ones(2, 2))
        assert product.dtype == (torch.float32 if frequency else torch.bfloat16)
        calls.append(True)
        if failure:
            raise RuntimeError("injected evaluation forward failure")
        return batch["target_db"].clone()
    monkeypatch.setattr(evaluation, "forward_batch", probe)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        if failure:
            with pytest.raises(RuntimeError, match="injected evaluation"):
                evaluation.evaluate_model(model, dataset, batch_size=2, max_per_band=1)
        else:
            report = evaluation.evaluate_model(model, dataset, batch_size=2, max_per_band=1)
            assert report["mean_rmse"] == 0 and report["items_seen"] == 2
        assert torch.mm(torch.ones(2, 2), torch.ones(2, 2)).dtype == torch.bfloat16
    assert calls and model.training
    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="matched CUDA evaluation/prediction precision")
def test_cuda_evaluation_matches_exported_predictions(data_root, checkpoint, tmp_path, monkeypatch):
    import training.evaluation as evaluation
    from training.frequency_checkpoint import load_inference
    from training.prediction import predict_maps
    model, dataset, _ = load_inference(checkpoint, data_root=data_root, device="cuda:0", supervised=True)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    captured = {}
    original_forward = evaluation.forward_batch
    def capture(model, batch, **kwargs):
        value = original_forward(model, batch, **kwargs)
        for band, sid, output in zip(batch["band"], batch["sample_id"], value):
            captured[(band, sid)] = output.cpu().numpy().copy()
        return value
    monkeypatch.setattr(evaluation, "forward_batch", capture)
    out = tmp_path.parent / (tmp_path.name + "-precision")
    with torch.autocast("cuda", dtype=torch.float16):
        report = evaluation.evaluate_model(model, dataset, device="cuda:0", batch_size=2)
        result = predict_maps(checkpoint, data_root=data_root, split="val", device="cuda:0",
                              batch_size=2, output_dir=out)
        assert torch.is_autocast_enabled()
    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    manifest = json.loads(Path(result["manifest"]).read_text())
    assert len(manifest["maps"]) == len(captured) == 4
    for record in manifest["maps"]:
        np.testing.assert_array_equal(np.load(out / record["path"]),
                                      captured[(record["band"], record["sample_id"])])
    # Independent float64 metric reference over the identical exported outputs.
    rmses = []
    for band, key in (("415", "rmse_415mhz"), ("58", "rmse_5775mhz")):
        sse, count = 0., 0
        for sample in dataset:
            if sample["band"] != band:
                continue
            mask = sample["valid_mask"].numpy().astype(bool)
            prediction = captured[(band, sample["sample_id"])].astype(np.float64)
            error = prediction[mask] - sample["target_db"].numpy().astype(np.float64)[mask]
            sse += np.sum(error**2)
            count += error.size
        rmses.append(float(np.sqrt(sse/count)))
        assert report[key] == pytest.approx(rmses[-1], abs=1e-8, rel=0)
    assert report["mean_rmse"] == pytest.approx(sum(rmses)/2, abs=1e-8, rel=0)
