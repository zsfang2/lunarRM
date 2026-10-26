"""Data fixtures and opt-in comparisons to the published read-only dataset."""

import csv
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from data.features import BAND_FREQUENCIES_HZ
from data.loader import LunarDataset, LunarInputDataset, LunarGeometryDataset
from data.storage import read_index
from data.transforms import spatial_transform
from training.evaluation import evaluate_model
from data.normalization import FrozenNormalization, NormalizedDataset, fit_normalization


def write_index(root, split, rows):
    with (root / f"{split}_index.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def data_root(tmp_path):
    metadata = {"grid": [256, 256], "heightmap_range_m": [0, 496],
                "pathloss_range_db": [20, 228], "bands_hz": BAND_FREQUENCIES_HZ,
                "resolution_m_per_px": 1,
                "simulation": {"tx_height_m_agl": 3, "rx_height_m_agl": 1}}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    rr, cc = np.indices((256, 256))
    for split in ("train", "val", "test"):
        rows = [{"sample_id": f"{split}_terrain_{i:02d}", "terrain_id": f"{split}_terrain",
                 "hm_row": 0, "tx_row": r, "tx_col": c, "tx_index": i, "group": "multi"}
                for i, (r, c) in enumerate(((11, 47), (190, 84)))]
        write_index(tmp_path, split, rows)
        np.save(tmp_path / f"{split}_hm.npy", (rr * .5 + cc * .25)[None].astype("float32"))
        if split == "test":
            continue
        for band in ("415", "58"):
            pattern = (30 + rr*.25 + cc*.125 + (0 if band == "415" else 28)).astype("float16")
            pl = np.stack((pattern, pattern+2))
            pl[:,3,0] = 145 if band == "415" else 173
            mask = np.zeros_like(pl, dtype=bool)
            mask[:, 3, [0, 3, 11]] = True
            mask[:, 79, 121] = True
            np.save(tmp_path / f"{split}_pl{band}.npy", pl)
            np.save(tmp_path / f"{split}_mask{band}.npy", np.packbits(mask.reshape(2, -1), axis=1, bitorder="big"))
    return tmp_path


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_inputs_never_access_supervision(data_root, monkeypatch, split):
    # Remove labels entirely, and also guard stat/open attempts (including identity).
    for path in data_root.glob(f"{split}_*.npy"):
        if "_pl" in path.name or "_mask" in path.name:
            path.unlink()
    original_open, original_stat = Path.open, Path.stat

    def guard(method):
        def checked(path, *args, **kwargs):
            assert "_pl" not in path.name and "_mask" not in path.name, path
            return method(path, *args, **kwargs)
        return checked

    monkeypatch.setattr(Path, "open", guard(original_open))
    monkeypatch.setattr(Path, "stat", guard(original_stat))
    ds = LunarInputDataset(data_root, split)
    assert len(ds) == 4 and not ds.has_supervision
    with pytest.raises(ValueError, match="not enabled"):
        ds.store.array("pl415")
    for item in ds:
        assert item["raw_geometry"].shape == (6, 256, 256)
        assert item["frequency_hz"] == BAND_FREQUENCIES_HZ[item["band"]]
        assert "target_db" not in item and "valid_mask" not in item
    if split == "val":
        with pytest.raises(ValueError, match="supervision"):
            evaluate_model(torch.nn.Identity(), ds)


def test_supervision_mask_pairing_and_legacy(data_root):
    ds = LunarGeometryDataset(data_root, "val")
    legacy = LunarDataset(data_root, "val")
    assert ds.has_supervision
    for i in range(len(ds)):
        item, old = ds[i], legacy[i]
        for key in ("raw_dem_m", "tx_map", "target_db", "valid_mask", "training_target_db"):
            torch.testing.assert_close(item[key], old[key], rtol=0, atol=0)
        assert item["valid_mask"][0, 3, 0] and not item["valid_mask"][0, 3, 7]
        assert item["valid_mask"].sum() == 4
        assert item["target_db"][0, 3, 0] == (145 if i < 2 else 173)
        pair = ds[(i+2) % 4]
        assert pair["sample_id"] == item["sample_id"] and pair["band"] != item["band"]
        torch.testing.assert_close(pair["raw_geometry"], item["raw_geometry"])
    assert ds.input_identity == LunarInputDataset(data_root, "val").input_identity
    assert ds.supervision_identity != ds.input_identity
    with pytest.raises(ValueError, match="test"):
        LunarGeometryDataset(data_root, "test")


@pytest.mark.parametrize("code", range(8))
def test_dataset_aligned_d4(data_root, monkeypatch, code):
    monkeypatch.setattr("data.loader.augment_code", lambda *args: code)
    plain = LunarGeometryDataset(data_root, "train")[0]
    item = LunarGeometryDataset(data_root, "train", augment=True)[0]
    for key in ("raw_dem_m", "tx_map", "target_db", "training_target_db", "valid_mask"):
        np.testing.assert_array_equal(item[key], spatial_transform(plain[key].numpy(), code))
    r, c = np.argwhere(item["tx_map"][0].numpy() == 1)[0]
    rr, cc = np.indices((256, 256))
    np.testing.assert_array_equal(item["raw_geometry"][2], cc-c)
    np.testing.assert_array_equal(item["raw_geometry"][3], rr-r)
    np.testing.assert_array_equal(item["raw_geometry"][4], item["raw_dem_m"][0] - item["raw_dem_m"][0,r,c] - 2)


@pytest.mark.parametrize("field,value", [("sample_id", ""), ("sample_id", "train_terrain_00"),
    ("terrain_id", ""), ("hm_row", 1), ("tx_row", -1), ("tx_col", 256),
    ("tx_index", -1), ("tx_index", "bad"), ("tx_index", 0), ("group", "bad")])
def test_malformed_index(data_root, field, value):
    rows = read_index(data_root / "train_index.csv")
    rows[1][field] = value
    write_index(data_root, "train", rows)
    with pytest.raises(ValueError):
        LunarInputDataset(data_root, "train")


def test_overlap_and_band_validation(data_root):
    for bands in (("58", "58"), ("5800",), ()):
        with pytest.raises(ValueError, match="bands"):
            LunarInputDataset(data_root, "train", bands=bands)
    rows = read_index(data_root / "train_index.csv")
    write_index(data_root, "val", rows)
    with pytest.raises(ValueError, match="overlap"):
        LunarInputDataset(data_root, "train")


def test_band_path_pairing_and_array_shapes(data_root):
    rows = read_index(data_root / "train_index.csv")
    for row in rows:
        row["pl58"] = f"pl58/pl_{row['sample_id']}.npy"
    rows[0]["pl58"] = rows[1]["pl58"]
    write_index(data_root, "train", rows)
    with pytest.raises(ValueError, match="mismatched band"):
        LunarGeometryDataset(data_root)
    rows[0]["pl58"] = f"pl58/pl_{rows[0]['sample_id']}.npy"
    write_index(data_root, "train", rows)
    np.save(data_root / "train_mask58.npy", np.zeros((2, 8191), dtype="uint8"))
    with pytest.raises(ValueError, match="mask58"):
        LunarGeometryDataset(data_root)
    assert len(LunarInputDataset(data_root)) == 4


@pytest.mark.parametrize("nested", [False, True])
def test_heightmap_row_mapping_and_readonly_copies(data_root, nested):
    rows = read_index(data_root / "train_index.csv")
    rows[0].update(hm_row=1, terrain_id="other_terrain", sample_id="other_terrain_00")
    write_index(data_root, "train", rows)
    dem = np.load(data_root / "train_hm.npy")
    np.save(data_root / "train_hm.npy", np.concatenate((dem, dem+100)))
    if nested:
        (data_root / "train").mkdir()
        for path in data_root.glob("train_*"):
            path.rename(data_root / "train" / path.name.removeprefix("train_"))
    ds = LunarGeometryDataset(data_root)
    item = ds[0]
    assert item["raw_dem_m"][0, 0, 0] == 100 and ds[1]["raw_dem_m"][0, 0, 0] == 0
    item["raw_dem_m"].zero_()
    item["target_db"].zero_()
    assert ds[0]["raw_dem_m"][0, 0, 0] == 100 and ds[0]["target_db"][0, 3, 0] == 145
    assert all(isinstance(a, np.memmap) and not a.flags.writeable for a in ds.store._arrays.values())
    assert ds.store.__getstate__()["_arrays"] == {}


@pytest.mark.parametrize("field,value", [("resolution_m_per_px", 0), ("resolution_m_per_px", True),
                                         ("grid", [128, 256]), ("bands_hz", {"415": 415, "58": 5800e6})])
def test_invalid_metadata(data_root, field, value):
    path = data_root / "metadata.json"
    meta = json.loads(path.read_text())
    meta[field] = value
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        LunarInputDataset(data_root)


def test_nonfinite_dem_and_label_independent_inputs(data_root):
    original = LunarGeometryDataset(data_root)[0]["raw_geometry"]
    target_path = data_root / "train_pl415.npy"
    targets = np.load(target_path)
    targets.fill(11)
    np.save(target_path, targets)
    torch.testing.assert_close(LunarGeometryDataset(data_root)[0]["raw_geometry"], original)
    dem_path = data_root / "train_hm.npy"
    dem = np.load(dem_path)
    dem[0, 255, 0] = np.inf
    np.save(dem_path, dem)
    with pytest.raises(ValueError, match="finite"):
        LunarInputDataset(data_root)[0]


def test_epoch_shared_with_spawn_worker(data_root, monkeypatch):
    monkeypatch.setenv("MKL_THREADING_LAYER", "GNU")
    ds = LunarGeometryDataset(data_root, augment=True, seed=42)
    ds[0]  # Open maps before spawning to exercise map-free pickling.
    loader = torch.utils.data.DataLoader(ds, batch_size=2, num_workers=1,
        multiprocessing_context="spawn", persistent_workers=True, timeout=30)
    codes = []
    try:
        for epoch in (0, 2, 0):
            ds.set_epoch(epoch)
            seen = []
            for batch_idx, batch in enumerate(loader):
                for j in range(len(batch["sample_id"])):
                    item = ds[batch_idx*2+j]
                    for key in ("raw_geometry", "target_db", "valid_mask", "tx_map"):
                        torch.testing.assert_close(batch[key][j], item[key], rtol=0, atol=0)
                    seen.append(int(batch["augmentation_code"][j]))
            codes.append(seen)
    finally:
        del loader
    assert codes[0] == codes[2] and codes[0] != codes[1]


def test_finite_valid_targets_only(data_root):
    path = data_root / "train_pl415.npy"
    target = np.load(path)
    target[0, 0, 0] = np.nan
    np.save(path, target)
    assert torch.isnan(LunarGeometryDataset(data_root)[0]["target_db"][0, 0, 0])
    target[0, 3, 0] = np.inf
    np.save(path, target)
    with pytest.raises(ValueError, match="non-finite"):
        LunarGeometryDataset(data_root)[0]


@pytest.mark.parametrize("split", ["train", "val"])
def test_real_official_parity(split):
    root = os.environ.get("LUNAR_TEST_DATA_ROOT")
    if not root:
        pytest.skip("set LUNAR_TEST_DATA_ROOT for real official-loader comparisons")
    root = Path(root)
    spec = importlib.util.spec_from_file_location("published_lunar", root / "lunar_dataset.py")
    published = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(published)
    official = published.LunarRadioMapDataset(str(root), split=split, band="both",
        normalize=False, augment=False, return_mask=True, return_name=True)
    ds = LunarGeometryDataset(root, split)
    inputs = LunarInputDataset(root, split)
    assert len(ds) == len(official)
    for group in ("single", "multi"):
        idx = next(i for i, row in enumerate(ds.rows) if row["group"] == group
                   and (group == "single" or row["tx_index"] == "17"))
        for b, band in enumerate(("415", "58")):
            i = b * len(ds.rows) + idx
            x, y, mask, name = official[i]
            item, raw = ds[i], inputs[i]
            for key, expected in (("raw_dem_m", x[0:1]), ("tx_map", x[1:2]),
                                  ("target_db", y), ("valid_mask", mask.bool())):
                torch.testing.assert_close(item[key], expected, rtol=0, atol=0)
            torch.testing.assert_close(item["raw_geometry"], raw["raw_geometry"], rtol=0, atol=0)
            assert name == f"{item['sample_id']}_{band}"
            assert item["frequency_hz"] == BAND_FREQUENCIES_HZ[band]
            assert item["band"] == band and item["terrain_id"] == ds.rows[idx]["terrain_id"]
            assert item["hm_row"] == int(ds.rows[idx]["hm_row"]) and item["index_row"] == idx
            assert (item["tx_row"], item["tx_col"]) == (int(ds.rows[idx]["tx_row"]), int(ds.rows[idx]["tx_col"]))
            print(f"official parity: {split}/{group}/{band} row={idx} sample={item['sample_id']}")


def test_train_statistics_weighting_and_order(data_root):
    ds = LunarInputDataset(data_root, bands=("415", "58"))
    norm = fit_normalization(ds)
    artifact = norm.to_dict()
    rr, cc = np.indices((256, 256), dtype=np.float64)
    raw = []
    for row in ds.rows:
        dem = np.asarray(ds.store.array("hm")[int(row["hm_row"])], dtype=np.float64)
        r, c = int(row["tx_row"]), int(row["tx_col"])
        dx, dy, dz = cc-c, rr-r, dem-dem[r,c]-2
        raw.append(np.stack([dx, dy, dz, np.log(np.sqrt(dx*dx+dy*dy+dz*dz))]))
    raw = np.stack(raw)
    expected_rms = np.sqrt((raw[:, :3]**2).mean(axis=(0,2,3)))
    stats = artifact["statistics"]
    np.testing.assert_allclose(stats["rms_xyz"], expected_rms, rtol=1e-12)
    assert stats["log_distance_mean"] == pytest.approx(raw[:,3].mean(), abs=1e-12)
    assert stats["log_distance_std"] == pytest.approx(raw[:,3].std(), abs=1e-12)
    assert artifact["sample_count"] == 2 and artifact["pixel_count"] == 2*256*256
    rows = read_index(data_root / "train_index.csv")
    write_index(data_root, "train", list(reversed(rows)))
    reversed_norm = fit_normalization(LunarInputDataset(data_root, bands=("58",)))
    assert reversed_norm.to_dict()["statistics"] == stats


def test_normalization_replay_and_no_leakage(data_root, tmp_path):
    ds = LunarInputDataset(data_root)
    norm = fit_normalization(ds)
    path = tmp_path / "frozen.json"
    norm.save(path)
    replay = FrozenNormalization.from_file(path)
    assert norm.to_dict() == replay.to_dict()
    for split in ("train", "val", "test"):
        raw = LunarInputDataset(data_root, split)
        adapted = NormalizedDataset(raw, replay)
        item = adapted[0]
        assert item["features"].shape == (7,256,256)
        torch.testing.assert_close(item["features"][0], item["raw_dem_m"][0]/496)
        torch.testing.assert_close(item["features"][1], item["tx_map"][0])
        assert torch.all(item["features"][6] == np.float32(np.log(415e6/1e9)))
        assert item["normalization_id"] == norm.identity
        assert item["baseline_db"].shape == (1,256,256)
        torch.testing.assert_close(norm.apply(raw[0])["features"], item["features"], rtol=0, atol=0)
        with pytest.raises(ValueError, match="already"):
            norm.apply(item)
        with pytest.raises(ValueError, match="already"):
            NormalizedDataset(adapted, replay)
    for split in ("val", "test"):
        with pytest.raises(ValueError, match="train"):
            fit_normalization(LunarInputDataset(data_root, split))
        np.save(data_root / f"{split}_hm.npy", np.full((1,256,256), 800, dtype="float32"))
    assert fit_normalization(LunarInputDataset(data_root)).to_dict() == norm.to_dict()
    high = NormalizedDataset(LunarInputDataset(data_root, "val"), replay)[0]
    assert torch.all(high["features"][0] == 1)  # recorded clipping applies only to H
    assert high["raw_dem_m"][0,0,0] == 800
    with pytest.raises(ValueError, match="augmentation"):
        fit_normalization(LunarInputDataset(data_root, augment=True))


def test_zero_scale_and_incompatible_normalization(data_root, tmp_path):
    np.save(data_root / "train_hm.npy", np.zeros((1,256,256), dtype="float32"))
    ds = LunarInputDataset(data_root)
    ds.geometry_config.update(tx_agl_m=1, rx_agl_m=1, min_distance_m=1e6)
    norm = fit_normalization(ds)
    assert set(norm.to_dict()["zero_scale_channels"]) == {"dz", "log_distance"}
    normalized = norm.apply(ds[0])
    assert torch.isfinite(normalized["features"]).all()
    torch.testing.assert_close(normalized["features"][4:6], torch.zeros_like(normalized["features"][4:6]), atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match="geometry"):
        NormalizedDataset(LunarInputDataset(data_root), norm)
    with pytest.raises(FileNotFoundError):
        FrozenNormalization.from_file(tmp_path / "absent.json")
    for field, value in (("feature_names", ["tx", "H"]), ("format_version", 999),
                         ("units", ["MHz"]), ("statistics", {"rms_xyz": [0,0,0]})):
        artifact = norm.to_dict()
        artifact[field] = value
        with pytest.raises(ValueError):
            FrozenNormalization(artifact)
    artifact = norm.to_dict()
    artifact["statistics"]["rms_xyz"][0] = float("nan")
    with pytest.raises(ValueError):
        FrozenNormalization(artifact)


def test_normalized_input_guards_and_no_supervision(data_root, tmp_path, monkeypatch):
    ds = LunarInputDataset(data_root)
    norm = fit_normalization(ds)
    path = tmp_path / "frozen.json"
    norm.save(path)
    with pytest.raises(FileExistsError):
        norm.save(path)
    bad = ds[0]
    bad["frequency_hz"] = 415  # MHz as Hz must not silently enter the model.
    with pytest.raises(ValueError, match="Hz"):
        norm.apply(bad)
    for split in ("val", "test"):
        raw = LunarInputDataset(data_root, split)
        original = raw.store.array
        def inputs_only(field, original=original):
            assert field == "hm"
            return original(field)
        monkeypatch.setattr(raw.store, "array", inputs_only)
        sample = NormalizedDataset(raw, norm)[0]
        assert "target_db" not in sample and sample["features"].shape == (7, 256, 256)
        assert torch.isfinite(sample["baseline_db"]).all()
    dem = np.load(data_root / "train_hm.npy")
    np.save(data_root / "train_hm.npy", dem+1)
    with pytest.raises(ValueError, match="identity"):
        fit_normalization(ds)
    with pytest.raises(ValueError, match="identity"):
        NormalizedDataset(LunarInputDataset(data_root), norm)


def test_normalized_augmentation_and_unclipped_geometry(data_root, monkeypatch):
    norm = fit_normalization(LunarInputDataset(data_root))
    monkeypatch.setattr("data.loader.augment_code", lambda *args: 5)
    raw = LunarGeometryDataset(data_root, augment=True)
    sample = NormalizedDataset(raw, norm)[0]
    torch.testing.assert_close(sample["features"], norm.apply(raw[0])["features"])
    assert sample["features"][2:4].abs().max() > 1
    dem = sample["raw_dem_m"][0].numpy().astype(np.float64)
    r, c = sample["tx_row"], sample["tx_col"]
    rr, cc = np.indices(dem.shape)
    distance = np.sqrt((cc-c)**2 + (rr-r)**2 + (dem-dem[r,c]-2)**2)
    reference = 20*np.log10(4*np.pi*distance*sample["frequency_hz"]/299792458.)
    np.testing.assert_allclose(sample["baseline_db"][0], reference, rtol=0, atol=1e-4)


def test_reused_dataset_revalidates_live_inputs(data_root):
    raw = LunarInputDataset(data_root)
    norm = fit_normalization(raw)
    attached = NormalizedDataset(raw, norm)
    changed = np.load(data_root / "train_hm.npy", mmap_mode="r+")
    changed[:] *= 2
    changed.flush()
    with pytest.raises(ValueError, match="identity"):
        NormalizedDataset(raw, norm)
    with pytest.raises(ValueError, match="identity"):
        attached.validate_inputs()


def test_frequency_factories_label_free_forward_and_controls(data_root, tmp_path):
    from data.loader import dataset_from_config
    from training.config import resolve_config
    from models.network import build_model, forward_batch
    norm = fit_normalization(LunarInputDataset(data_root))
    path = tmp_path / "norm.json"
    norm.save(path)
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for name in ("geometry_residual", "frequency_film", "geometry_fspl_only"):
            cfg = resolve_config(experiment=name, overrides={"data_root": str(data_root),
                "normalization_file": str(path), "device": "cpu"})
            inputs = dataset_from_config(cfg, "test", input_only=True)
            assert not inputs.has_supervision
            batch = next(iter(torch.utils.data.DataLoader(inputs, batch_size=2)))
            assert "target_db" not in batch and batch["features"].shape == (2,7,256,256)
            model = build_model(cfg).eval()
            with torch.inference_mode():
                pred = forward_batch(model, batch, device="cpu")
            assert pred.shape == (2,1,256,256) and torch.isfinite(pred).all()
            if name == "geometry_fspl_only":
                assert not torch.count_nonzero(batch["features"][:,6])
        cfg = resolve_config(experiment="frequency_film", overrides={"data_root": str(data_root),
            "normalization_file": str(path), "geometry_enabled": False, "device": "cpu"})
        assert dataset_from_config(cfg, "val")[0]["features"].shape == (3,256,256)
    finally:
        torch.set_num_threads(before)


def test_frequency_dry_run_without_cuda_data_or_run_writes(tmp_path, monkeypatch, capsys):
    from train import main
    output = tmp_path / "must_not_exist"
    def forbidden():
        raise AssertionError("schema check must not probe training CUDA")
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    main(["--experiment", "frequency_film", "--device", "cuda:999", "--dry-run",
          "--data-root", str(tmp_path / "absent_data"), "--normalization-file", str(tmp_path / "absent_stats"),
          "--output-dir", str(output)])
    report = json.loads(capsys.readouterr().out)
    assert report["training_started"] is False and report["model"]["parameters"] > 0
    assert not output.exists()


def test_audit_required_failures_are_not_skipped(data_root, tmp_path, tmp_path_factory, monkeypatch):
    import training.audit as audit
    def failed_dataset(*args, **kwargs):
        raise ValueError("forced project construction failure")
    monkeypatch.setattr(audit, "LunarGeometryDataset", failed_dataset)
    report = audit.run_audit(data_root, tmp_path / "missing_baseline")
    assert not report["passed"]
    checks = {entry["name"]: entry for entry in report["checks"]}
    for split in ("train", "val"):
        assert not checks[f"project/{split}"]["pass"]
        assert not checks[f"official_parity/{split}"]["pass"]
    output = tmp_path_factory.mktemp("audit_reports") / "audit_failure.json"
    assert audit.main(["--data-root", str(data_root), "--baseline-root", str(tmp_path / "absent"),
                       "--output", str(output)]) == 1
    assert json.loads(output.read_text())["passed"] is False


def test_small_dataset_cannot_claim_official_full_or_best(data_root):
    from training.config import resolve_config
    from models.network import build_model
    from training.metrics import selection_score
    norm = fit_normalization(LunarInputDataset(data_root))
    ds = NormalizedDataset(LunarGeometryDataset(data_root, "val"), norm)
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = build_model(resolve_config(experiment="geometry_residual"))
        report = evaluate_model(model, ds, batch_size=2)
        assert report["scope"] == "synthetic" and report["items_seen"] == 4
        with pytest.raises(ValueError, match="official"):
            selection_score(report)
        with pytest.raises(ValueError, match="duplicate"):
            evaluate_model(model, ds, indices=[0,0])
        with pytest.raises(ValueError, match="indices"):
            evaluate_model(model, ds, indices=[len(ds)])
    finally:
        torch.set_num_threads(before)
