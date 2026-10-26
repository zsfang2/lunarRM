"""Unnormalized geometry in local raster coordinates: x=column, y=row.

Published rasters are already oriented; no extra flipud is applied. Antenna
heights are above local ground. These raw channels are not normalized model
inputs: their fixed order and units are the source for frozen normalization.
"""

import numpy as np

from data.features import _geometry


GEOMETRY_CHANNELS = ("H", "tx", "dx", "dy", "dz", "log_distance")
GEOMETRY_UNITS = ("m", "one_hot", "m", "m", "m", "ln(distance/1m)")


def physical_geometry(dem_m, tx, *, spacing_m=1.0, tx_agl_m=3.0,
                      rx_agl_m=1.0, min_distance_m=1e-3, dtype=np.float32):
    """Return six raw channels and protected 3D antenna distance in metres."""
    for name, value in (("spacing_m", spacing_m), ("tx_agl_m", tx_agl_m), ("rx_agl_m", rx_agl_m),
                        ("min_distance_m", min_distance_m)):
        if (isinstance(value, (bool, np.bool_)) or not np.isscalar(value)
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive finite metres")
    dem, (r, c), dtype = _geometry(dem_m, tx, spacing_m, dtype)
    rr, cc = np.indices(dem.shape, dtype=dtype)
    dx, dy = (cc-c) * spacing_m, (rr-r) * spacing_m
    dz = dem - dem[r, c] + rx_agl_m - tx_agl_m
    distance = np.maximum(np.hypot(np.hypot(dx, dy), dz), min_distance_m)
    tx_map = np.zeros_like(dem)
    tx_map[r, c] = 1
    channels = np.stack((dem, tx_map, dx, dy, dz, np.log(distance))).astype(dtype)
    if not np.isfinite(channels).all() or not np.isfinite(distance).all() or (distance <= 0).any():
        raise ValueError("non-finite geometry or unrepresentable distance in requested precision")
    return {"channels": channels, "distance_m": distance.astype(dtype)}
