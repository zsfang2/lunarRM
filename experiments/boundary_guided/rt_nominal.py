"""Trace one global Fibonacci lattice in consecutive blocks; accumulate face gains in float64."""

import argparse
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt as rt

from .rt_face_audit import Recorder, save_npz, scene_geometry, tagged_solver, toy


def block_lattice(total, offset):
    def generate(size):
        # Match Sionna 1.1.0 utils.ray_tracing.fibonacci_lattice before the Point2f cast.
        golden_ratio = (1. + dr.sqrt(mi.Float64(5.))) / 2.
        ns = dr.arange(mi.Float64, 0, size) + dr.opaque(mi.Float64, float(offset))
        x = ns / golden_ratio
        return mi.Point2f(x - dr.floor(x), ns / (total - 1.))
    return generate


def run(args):
    metadata = json.loads((args.data / "metadata.json").read_text())
    sim = metadata["simulation"]
    with TemporaryDirectory() as tmp:
        solver = tagged_solver(tmp)
        stock = rt.RadioMapSolver()
        stock_module = importlib.import_module(stock.__class__.__module__)
        environment = solver.__call__.__globals__
        # _shoot_and_bounce uses @dr.syntax. Its generated function resolves
        # globals in the disposable module, never the installed upstream module.
        previous = environment["fibonacci_lattice"]
        try:
            dest = args.output / f"blocked_n{args.rays}_b{args.block}"
            dest.mkdir(parents=True, exist_ok=True)
            items = {r["sample_id"]: r for r in json.loads((args.output / "terrains.json").read_text())}
            height = np.load(args.data / "train_hm.npy", mmap_mode="r")
            for name in args.scenes or items:
                if name in ("flat", "ridge"):
                    dem, tx = toy(name)
                else:
                    dem, tx = height[items[name]["hm_row"]], tuple(items[name]["tx"])
                scene, receiver, material = scene_geometry(dem, tx, sim)
                scene.frequency = metadata["bands_hz"][args.band]
                scene.bandwidth = sim["bandwidth_hz"][args.band]
                material.conductivity = sim["material"]["conductivity_s_per_m"][args.band]
                mode = "direct" if args.only_direct else "full"
                path = dest / f"{name}_{args.band}_{mode}_42.npz"
                if path.exists():
                    with np.load(path) as saved:
                        if not args.direct_control or "direct_only" in saved:
                            continue
                start = monotonic()
                accum = {}
                for b, offset in enumerate(range(0, args.rays, args.block)):
                    size = min(args.rays - offset, args.block)
                    environment["fibonacci_lattice"] = block_lattice(args.rays, offset)
                    arrays = {}
                    if not args.only_direct:
                        solver.recorder = Recorder(scene, receiver)
                        rm = solver(scene, measurement_surface=receiver, samples_per_tx=size, max_depth=sim["max_depth"],
                                    los=True, specular_reflection=True, diffuse_reflection=True, refraction=True,
                                    seed=42 + b, stop_threshold=None, rr_depth=-1)
                        arrays.update(total=rm.path_gain.numpy().ravel(), **solver.recorder.read())
                    if args.direct_control or args.only_direct:
                        with patch.object(stock_module, "fibonacci_lattice", environment["fibonacci_lattice"]):
                            pure = stock(scene, measurement_surface=receiver, samples_per_tx=size, max_depth=0,
                                         los=True, specular_reflection=False, diffuse_reflection=False,
                                         refraction=False, seed=42 + b, rr_depth=-1, stop_threshold=None)
                            arrays["direct_only"] = pure.path_gain.numpy().ravel()
                    for key, value in arrays.items():
                        if not np.isfinite(value).all():
                            raise ValueError(f"Nonfinite {name} {key} at block {b}")
                        counts = key.endswith("_hits")
                        if key not in accum:
                            accum[key] = np.zeros(value.shape, np.uint64 if counts else np.float64)
                        # Upstream uses 4*pi/size for each ray in a block.
                        # Weight the independent estimates by size/N to recover 4*pi/N.
                        accum[key] += value if counts else value.astype(np.float64) * (size / args.rays)
                    if b % 10 == 0:
                        print(name, offset + size, "/", args.rays, flush=True)
                save_npz(path, dict(**accum, seconds=monotonic() - start, variant=mi.variant()))
        finally:
            environment["fibonacci_lattice"] = previous


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/home/DataDisk/zsfang/lunarRM"))
    parser.add_argument("--output", type=Path, default=Path("reports/boundary_guided/rt110"))
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--rays", type=int, required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--band", choices=["58", "415"], default="58")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--direct-control", action="store_true")
    group.add_argument("--only-direct", action="store_true")
    args = parser.parse_args()
    if not 1 < args.block <= args.rays:
        parser.error("Require 1 < block <= rays.")
    run(args)
