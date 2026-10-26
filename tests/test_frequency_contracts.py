"""Independent physical references for the shared frequency model inputs."""

import numpy as np
import pytest

from data.geometry import GEOMETRY_CHANNELS, physical_geometry
from data.transforms import spatial_transform
from data.features import fspl_from_distance, fspl_db
from models.network import compose_pathloss_db
import torch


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
