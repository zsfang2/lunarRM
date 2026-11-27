"""Audit Sionna RT 1.1.0 at reception, using a read-only copy of its transport loop."""

import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt as rt


SOLVER_SHA256 = "fc9edca842a1ea811edce5be49fc07cc7466f00f0aeeef5347c5556fcd2ca920"


def tagged_solver(directory):
    upstream = Path(inspect.getfile(rt.RadioMapSolver)).read_bytes()
    if rt.__version__ != "1.1.0" or hashlib.sha256(upstream).hexdigest() != SOLVER_SHA256:
        raise RuntimeError("The audit hook requires the original 1.1.0 wheel.")
    source = upstream.decode()
    call = ("            radio_map.add(e_fields, solid_angle, array_w, si_mp, ray.d,\n"
            "                          tx_indices, update_radio_map)")
    if source.count(call) != 1:
        raise RuntimeError("Expected a single mesh receiver accumulation site.")
    instrumented = source.replace(call, call + """
            self.recorder.add(depth, e_fields, solid_angle, array_w, si_mp,
                              ray.d, tx_indices, update_radio_map)""")
    path = Path(directory) / "tagged_solver.py"
    path.write_text(instrumented)
    spec = importlib.util.spec_from_file_location("sionna.rt.radio_map_solvers.tagged_solver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RadioMapSolver()


class Recorder:
    def __init__(self, scene, receiver):
        self.direct = rt.MeshRadioMap(scene, receiver)
        self.indirect = rt.MeshRadioMap(scene, receiver)
        self.direct_hits = dr.zeros(mi.UInt, receiver.face_count())
        self.indirect_hits = dr.zeros(mi.UInt, receiver.face_count())

    def add(self, depth, fields, angle, weights, intersection, direction, tx, active):
        for mask, channel, counts in ((depth == 0, self.direct, self.direct_hits),
                                      (depth > 0, self.indirect, self.indirect_hits)):
            hit = active & mask
            channel.add(fields, angle, weights, intersection, direction, tx, hit)
            dr.scatter_reduce(dr.ReduceOp.Add, counts, mi.UInt(1), intersection.prim_index, hit)

    def read(self):
        self.direct.finalize()
        self.indirect.finalize()
        return dict(tagged=self.direct.path_gain.numpy().ravel(), indirect=self.indirect.path_gain.numpy().ravel(),
                    direct_hits=self.direct_hits.numpy(), indirect_hits=self.indirect_hits.numpy())


def make_mesh(name, vertices, faces):
    props = mi.Properties()
    props["bsdf"] = mi.load_dict({"type": "holder-material"})
    mesh = mi.Mesh(name, len(vertices), len(faces), props, False, False)
    params = mi.traverse(mesh)
    params["vertex_positions"] = mi.Float(vertices.astype(np.float32).ravel())
    params["faces"] = mi.UInt(faces.astype(np.uint32).ravel())
    params.update()
    return mesh


def scene_geometry(dem, tx, sim):
    height, width = dem.shape
    row, col = np.indices(dem.shape)
    vertices = np.column_stack((col.ravel(), (height - 1 - row).ravel(), dem.ravel()))
    top = (row * width + col)[:-1, :-1].ravel()
    bottom = top + width
    # Upward winding, main diagonal in released row-column coordinates.
    faces = np.stack(((top, bottom, bottom + 1), (top, bottom + 1, top + 1)), axis=-1)
    faces = faces.transpose(1, 2, 0).reshape(-1, 3)
    ground = make_mesh("terrain", vertices, faces)
    receiver = make_mesh("receiver", vertices + [0, 0, sim["rx_height_m_agl"]], faces)
    mat = sim["material"]
    material = rt.RadioMaterial(name="regolith", relative_permittivity=mat["relative_permittivity"],
                                thickness=mat["thickness_m"], scattering_coefficient=mat["scattering_coefficient"],
                                xpd_coefficient=mat["xpd_coefficient"], scattering_pattern=mat["scattering_pattern"])
    # The symbolic BSDF dispatcher traces every registered holder. Receiver
    # intersections are excluded from material sampling by the upstream mask.
    receiver.bsdf().radio_material = material
    scene = rt.load_scene()
    scene.edit(add=rt.SceneObject(mi_mesh=ground, name="terrain", radio_material=material))
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
                                    pattern="iso", polarization="V")
    scene.add(rt.Transmitter(name="tx", position=[tx[1], height - 1 - tx[0], float(dem[tx]) + sim["tx_height_m_agl"]],
                             power_dbm=sim["tx_power_dbm"]))
    return scene, receiver, material


def toy(scene_id):
    row, col = np.indices((49, 49))
    dem = np.zeros_like(row, dtype=np.float32)
    if scene_id == "ridge":
        dem = np.maximum(0, 9 - np.abs(col - 22 - row // 12) * 2).astype(np.float32)
    return dem, (15, 12)


def save_npz(path, arrays):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_geometry(output, name, scene, receiver):
    path = output / f"{name}_geometry.npz"
    if path.exists():
        return
    face_ids = dr.arange(mi.UInt, receiver.face_count())
    vertex_ids = dr.arange(mi.UInt, receiver.vertex_count())
    faces = receiver.face_indices(face_ids).numpy().T
    vertices = receiver.vertex_position(vertex_ids).numpy().T
    centers = rt.MeshRadioMap(scene, receiver).cell_centers.numpy().T
    np.testing.assert_allclose(centers, vertices[faces].mean(axis=1), rtol=1e-6, atol=2e-5)
    save_npz(path, dict(vertices_xyz=vertices, faces=faces, centers_xyz=centers,
                        tx_xyz=scene.transmitters["tx"].position.numpy().ravel()))


def run(args):
    metadata = json.loads((args.data / "metadata.json").read_text())
    sim = metadata["simulation"]
    manifest = json.loads((args.output / "terrains.json").read_text())
    items = {r["sample_id"]: r for r in manifest}
    data = np.load(args.data / "train_hm.npy", mmap_mode="r")
    destination = args.output / f"n{args.rays}"
    destination.mkdir(parents=True, exist_ok=True)
    scenes = args.scenes or ["flat", "ridge", *items]
    with TemporaryDirectory() as tmp:
        solver, stock = tagged_solver(tmp), rt.RadioMapSolver()
        for name in scenes:
            synthetic = name in ("flat", "ridge")
            if synthetic:
                dem, tx = toy(name)
            else:
                dem, tx = data[items[name]["hm_row"]], tuple(items[name]["tx"])
            scene, receiver, material = scene_geometry(dem, tx, sim)
            save_geometry(args.output, name, scene, receiver)
            for band in args.bands:
                scene.frequency = metadata["bands_hz"][band]
                scene.bandwidth = sim["bandwidth_hz"][band]
                material.conductivity = sim["material"]["conductivity_s_per_m"][band]
                for seed in args.seeds:
                    for mode in args.modes:
                        path = destination / f"{name}_{band}_{mode}_{seed}.npz"
                        if path.exists():
                            continue
                        settings = dict(measurement_surface=receiver, samples_per_tx=args.rays, seed=seed, los=True,
                                        rr_depth=-1, stop_threshold=None)
                        start = monotonic()
                        settings.update(max_depth=sim["max_depth"], specular_reflection=True,
                                        diffuse_reflection=True, refraction=mode == "full")
                        solver.recorder = Recorder(scene, receiver)
                        result = solver(scene, **settings)
                        arrays = dict(total=result.path_gain.numpy().ravel(), **solver.recorder.read())
                        if mode == "full" and seed == args.seeds[0]:
                            if synthetic:
                                arrays["stock_total"] = stock(scene, **settings).path_gain.numpy().ravel()
                            settings.update(max_depth=0, specular_reflection=False,
                                            diffuse_reflection=False, refraction=False)
                            arrays["direct_only"] = stock(scene, **settings).path_gain.numpy().ravel()
                        arrays.update(seconds=monotonic() - start, variant=mi.variant())
                        for field, values in arrays.items():
                            if isinstance(values, np.ndarray) and not np.isfinite(values).all():
                                raise ValueError(f"Nonfinite {field}: {path}")
                        save_npz(path, arrays)
                        print(path.name, f"{arrays['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/home/DataDisk/zsfang/lunarRM"))
    parser.add_argument("--output", type=Path, default=Path("reports/boundary_guided/rt110"))
    parser.add_argument("--rays", type=int, nargs="+", default=[1048576])
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--bands", nargs="+", default=["415", "58"], choices=["415", "58"])
    parser.add_argument("--modes", nargs="+", default=["full"], choices=["full", "no_refraction"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = parser.parse_args()
    for rays in args.rays:
        run(argparse.Namespace(**(vars(args) | {"rays": rays})))
