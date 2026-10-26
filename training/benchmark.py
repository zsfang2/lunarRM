"""Batch-one inference timing with explicit computation and transfer boundaries."""
import platform
import time

import numpy as np
import torch

from data.features import BAND_FREQUENCIES_HZ
from data.geometry import physical_geometry
from models.network import forward_batch
from training.prediction import full_precision, publish


def prepare_from_memory(dem, tx, band, normalization, cfg):
    geometry_config = normalization.to_dict()["geometry_config"]
    geometry = physical_geometry(dem, tx, **geometry_config)
    sample = normalization.apply({"raw_geometry": torch.from_numpy(geometry["channels"]),
                                  "distance_m": torch.from_numpy(geometry["distance_m"][None]),
                                  "geometry_config": geometry_config,
                                  "input_contract": "raw-antenna-geometry-v1",
                                  "frequency_hz": BAND_FREQUENCIES_HZ[band], "band": band})
    features = sample["features"]
    if not cfg.geometry_enabled:
        features = features[[0, 1, 6]]
    if not cfg.frequency_channel:
        features[-1].zero_()
    return {"features": features[None], "baseline_db": sample["baseline_db"][None],
            "frequency_hz": torch.tensor([BAND_FREQUENCIES_HZ[band]], dtype=torch.float64)}


def device_batch(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def cpu_map(value):
    return value.cpu().numpy()


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def measure(operation, device, warmups, repeats):
    for _ in range(warmups):
        operation()
    durations = []
    result = None
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        result = operation()
        synchronize(device)
        durations.append((time.perf_counter() - start) * 1000)
    return {"milliseconds": durations, "median_ms": float(np.median(durations)),
            "p95_ms": float(np.percentile(durations, 95))}, result


def benchmark_case(model, dem, tx, band, normalization, cfg, *, device="cpu", warmups=5, repeats=20):
    if type(warmups) is not int or warmups < 1 or type(repeats) is not int or repeats < 1:
        raise ValueError("positive integer warmups/repeats required")
    model.to(device).eval()
    with full_precision(), torch.inference_mode(), torch.autocast(torch.device(device).type, enabled=False):
        prepared = device_batch(prepare_from_memory(dem, tx, band, normalization, cfg), device)
        network, _ = measure(lambda: forward_batch(model, prepared), device, warmups, repeats)

        def raw_to_cpu():
            batch = prepare_from_memory(dem, tx, band, normalization, cfg)
            return cpu_map(forward_batch(model, device_batch(batch, device)))
        pipeline, result = measure(raw_to_cpu, device, warmups, repeats)
    if result.shape != (1, 1, 256, 256) or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("invalid benchmark output")
    return {"network": network, "raw_to_cpu": pipeline, "band": band, "frequency_hz": BAND_FREQUENCIES_HZ[band],
            "batch_size": 1, "warmups": warmups, "repeats": repeats,
            "recommended_sample_count_met": warmups >= 5 and repeats >= 20}, result[0]


def runtime_info(device):
    device = torch.device(device)
    cpu_name = platform.processor() or platform.machine()
    try:
        from pathlib import Path
        cpu_name = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                        if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"device": str(device), "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else cpu_name,
            "cpu": cpu_name, "platform": platform.platform(), "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
            "threads": torch.get_num_threads(), "precision": "float32", "amp": False,
            "matmul_tf32": False, "cudnn_tf32": False, "eval": True, "inference_mode": True,
            "cuda_synchronized": device.type == "cuda",
            "network_boundary": "prepared device-resident features/baseline/frequency -> network device output",
            "raw_to_cpu_boundary": "in-memory raw DEM/Tx -> fresh geometry/normalization -> device transfers -> network -> CPU map",
            "excluded": "disk/model loading, serialization, plotting and CSV export are separately reported"}


def model_size(model, checkpoint, output):
    from pathlib import Path
    state = {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
             for key, value in model.state_dict().items()}
    start = time.perf_counter()
    publish(output, lambda stream: torch.save(state, stream))
    seconds = time.perf_counter() - start
    return {"parameters": sum(p.numel() for p in model.parameters()),
            "state_dict_bytes": Path(output).stat().st_size, "checkpoint_bytes": Path(checkpoint).stat().st_size,
            "state_dict_path": str(output), "state_dict_write_seconds": seconds,
            "checkpoint_contents": "model, optimizer, scheduler, scaler, RNG, sampler, configuration, provenance and execution state"}
