"""Independent physical references for the shared frequency model inputs."""

import numpy as np
import pytest

from data.geometry import GEOMETRY_CHANNELS, physical_geometry
from data.transforms import spatial_transform
from data.features import fspl_from_distance, fspl_db
from models.network import compose_pathloss_db
import torch
from training.config import resolve_config
from models.network import build_model, forward_batch


@pytest.fixture(autouse=True)
def single_torch_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("code", range(8))
def test_geometry_after_d4(code):
    rr, cc = np.indices((7, 7))
    dem = (3 * rr + 0.25 * cc + rr * cc).astype(np.float32)
    tx_map = np.zeros_like(dem)
    tx_map[1, 4] = 1
    transformed = spatial_transform(dem, code)
    r, c = np.argwhere(spatial_transform(tx_map, code) == 1)[0]
    assert (r, c) == [(1, 4), (2, 1), (5, 2), (4, 5),
                      (1, 2), (2, 5), (5, 4), (4, 1)][code]
    result = physical_geometry(transformed, (r, c), spacing_m=2)
    assert GEOMETRY_CHANNELS == ("H", "tx", "dx", "dy", "dz", "log_distance")
    expected_dz = transformed.astype(np.float64) - transformed[r, c] - 2
    distance = np.sqrt(((cc-c)*2)**2 + ((rr-r)*2)**2 + expected_dz**2)
    np.testing.assert_allclose(result["channels"], np.stack([
        transformed, spatial_transform(tx_map, code), (cc-c)*2, (rr-r)*2,
        expected_dz, np.log(distance)]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(result["distance_m"], distance, rtol=1e-6)
    assert result["channels"][2, r, c] == result["channels"][3, r, c] == 0
    assert result["channels"][4, r, c] == -2
    assert result["distance_m"][r, c] == 2
    # Transforming old vectors as scalar images must fail for nonidentity D4.
    if code:
        wrong = spatial_transform(physical_geometry(dem, (1, 4), spacing_m=2)["channels"][2:4], code)
        assert not np.array_equal(wrong, result["channels"][2:4])


def test_flat_distance_and_antenna_configuration():
    result = physical_geometry(np.full((5, 5), 30.), (1, 1))
    assert result["distance_m"][4, 3] == pytest.approx(np.sqrt(17))
    equal_height = physical_geometry(np.zeros((3, 3)), (1, 1), tx_agl_m=1, rx_agl_m=1)
    assert equal_height["distance_m"][1, 1] == pytest.approx(1e-3)
    assert np.isfinite(equal_height["channels"]).all()


@pytest.mark.parametrize("kwargs", [
    {"spacing_m": 0}, {"spacing_m": -1}, {"spacing_m": float("nan")},
    {"tx_agl_m": -1}, {"rx_agl_m": float("inf")}, {"rx_agl_m": True},
    {"min_distance_m": 0}, {"dtype": "float16"},
    {"spacing_m": np.bool_(True)},
])
def test_invalid_geometry_configuration(kwargs):
    with pytest.raises(ValueError):
        physical_geometry(np.zeros((3, 3)), (0, 0), **kwargs)


@pytest.mark.parametrize("dem,tx", [
    (np.full((3, 3), np.nan), (0, 0)), (np.zeros((3, 3)), (3, 0)),
    (np.zeros((3, 3)), (1.5, 0)), (np.zeros((0, 3)), (0, 0)),
])
def test_invalid_dem_and_tx(dem, tx):
    with pytest.raises(ValueError):
        physical_geometry(dem, tx)


@pytest.mark.parametrize("dtype,atol", [(np.float64, 1e-11), (np.float32, 1e-4)])
def test_fspl_distance_reference_and_legacy(dtype, atol):
    distance = np.array([1e-3, 2, 4, 127, 360], dtype=dtype)
    expected = 20 * np.log10(4*np.pi * distance.astype(np.float64) * 415e6 / 299792458.)
    low = fspl_from_distance(distance, 415e6, dtype=dtype)
    high = fspl_from_distance(distance, 5775e6, dtype=dtype)
    np.testing.assert_allclose(low, expected, atol=atol, rtol=0)
    np.testing.assert_allclose(high-low, 20*np.log10(5775/415), atol=atol, rtol=0)
    assert low[2]-low[1] == pytest.approx(20*np.log10(2), abs=atol)
    dem = np.arange(35).reshape(5, 7) * .25
    rr, cc = np.indices(dem.shape)
    exact_distance = np.sqrt((rr-2)**2 + (cc-4)**2 + (dem-dem[2,4]-2)**2)
    old_reference = 20*np.log10(exact_distance.astype(dtype)) + 20*np.log10(415e6) + 20*np.log10(4*np.pi/299792458.)
    np.testing.assert_allclose(fspl_db(dem, (2,4), 415e6, dtype=dtype), old_reference, atol=atol, rtol=0)


@pytest.mark.parametrize("distance,f", [(np.array([-1]), 415e6), (np.array([np.nan]), 415e6),
    (np.array([np.inf]), 415e6), (np.array([1]), 0), (np.array([1]), -1),
    (np.array([1]), np.inf), (np.array([1]), True)])
def test_fspl_rejects_invalid_physics(distance, f):
    with pytest.raises(ValueError):
        fspl_from_distance(distance, f)


def test_fspl_minimum_and_signed_output():
    baseline = fspl_from_distance(np.array([0, 1e-10, 1e-3]), 415e6)
    np.testing.assert_array_equal(baseline, np.repeat(baseline[-1], 3))
    base = torch.tensor(baseline, dtype=torch.float32).reshape(1, 1, 1, 3)
    residual = torch.tensor([0., -4., 2.], requires_grad=True).reshape_as(base)
    pred = compose_pathloss_db(residual, base)
    torch.testing.assert_close(pred, base+residual, atol=0, rtol=0)
    assert pred[0,0,0,1] < base[0,0,0,1]
    assert compose_pathloss_db(residual, None, use_fspl=False) is residual
    grad, = torch.autograd.grad(pred.sum(), residual)
    torch.testing.assert_close(grad, torch.ones_like(residual))
    with pytest.raises(ValueError, match="shape"):
        compose_pathloss_db(residual, base.reshape(3))
    with pytest.raises(ValueError, match="finite"):
        compose_pathloss_db(torch.full_like(base, torch.nan), base)


def test_frequency_common_initialization_identity_and_shapes():
    b = build_model(resolve_config(experiment="geometry_residual"))
    c = build_model(resolve_config(experiment="frequency_film"))
    bp, cp = dict(b.named_parameters()), dict(c.named_parameters())
    assert set(bp) < set(cp)
    assert all(name.startswith(("frequency_mlp.", "film_projections.")) for name in set(cp)-set(bp))
    for name in bp:
        assert torch.equal(bp[name], cp[name]), name
    b.eval(); c.eval()
    with torch.inference_mode():
        for batch in (1, 2):
            x = torch.randn(batch, 7, 256, 256)
            baseline = torch.full((batch,1,256,256), 80.)
            frequency = torch.tensor([415e6,5775e6][:batch])
            pred_b = b(x, baseline, frequency)
            pred_c = c(x, baseline, frequency)
            assert pred_c.shape == (batch,1,256,256)
            torch.testing.assert_close(pred_b, pred_c, atol=0, rtol=0)
    assert sum(p.numel() for p in c.parameters()) > sum(p.numel() for p in b.parameters())


def test_film_gradients_then_conditional_sensitivity():
    model = build_model(resolve_config(experiment="frequency_film"))
    x = torch.randn(2,7,32,32)
    baseline = torch.full((2,1,32,32), 80.)
    frequency = torch.tensor([415e6,5775e6])
    loss = model(x, baseline, frequency).square().mean()
    loss.backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.film_projections.parameters())
    assert all(p.grad is not None and torch.count_nonzero(p.grad) == 0 for p in model.frequency_mlp.parameters())
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    model(x, baseline, frequency).square().mean().backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.frequency_mlp.parameters())
    model.eval()
    with torch.no_grad():
        for projection in model.film_projections.values():
            projection.weight.fill_(.1)
        fixed = x[:1].expand(2,-1,-1,-1)
        output = model.residual_db(fixed, frequency)
        assert not torch.allclose(output[0], output[1], atol=1e-6, rtol=0)


def test_frequency_ablation_signed_head_and_forward_adapter():
    cfg = resolve_config(experiment="geometry_fspl_only")
    model = build_model(cfg)
    x = torch.randn(1,7,32,32).repeat(2,1,1,1)
    x[0,6] = np.log(415e6/1e9); x[1,6] = np.log(5775e6/1e9)
    freq = torch.tensor([415e6,5775e6])
    with torch.no_grad():
        residual = model.residual_db(x, freq)
        torch.testing.assert_close(residual[0], residual[1], atol=0, rtol=0)
        model.backbone.head.weight.zero_(); model.backbone.head.bias.fill_(-5)
        baseline = torch.full((2,1,32,32), 80.)
        batch = {"features": x, "baseline_db": baseline, "frequency_hz": freq}
        torch.testing.assert_close(forward_batch(model, batch), baseline-5, atol=0, rtol=0)
    direct = build_model(resolve_config(experiment="geometry_residual", overrides={"use_fspl": False}))
    with torch.no_grad():
        direct.backbone.head.weight.zero_(); direct.backbone.head.bias.fill_(-5)
        assert torch.all(direct(x, None, freq) == -5)


def test_frequency_config_parity_controls_and_rejections():
    b = resolve_config(experiment="geometry_residual").to_dict()
    c = resolve_config(experiment="frequency_film").to_dict()
    assert {k for k in b if b[k] != c[k]} == {"experiment", "output_dir", "film_enabled"}
    assert b["features"] == ["H","tx","dx","dy","dz","log_distance","log_frequency"]
    no_geo = resolve_config(experiment="frequency_film", overrides={"geometry_enabled": False})
    assert no_geo.features == ("H", "tx", "log_frequency")
    assert build_model(no_geo).backbone.enc1.block[0].in_channels == 3
    for changes in ({"film_layers": ["bad"]}, {"condition_dim": 0}, {"width": 16},
                    {"features": ["tx", "H"]}, {"normalization_file": None},
                    {"ignored_typo": True}, {"loss": "mae"}, {"bands": ["415"]}):
        with pytest.raises(ValueError):
            resolve_config(experiment="frequency_film", overrides=changes)
    with pytest.raises(ValueError):
        resolve_config(experiment="geometry_fspl_only", overrides={"film_enabled": True})
    with pytest.raises(ValueError):
        resolve_config(experiment="tiny_unet", overrides={"features": ["H", "tx", "log_frequency"]})
    assert "film_enabled" not in resolve_config(experiment="tiny_unet").to_dict()
