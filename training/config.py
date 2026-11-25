"""Resolve and validate experiment settings without starting training.

Precedence: common defaults < experiment profile < JSON file < explicit overrides.
Relative paths are anchored to the repository root, independent of working directory.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
import re

from data.paths import DEFAULT_DATA_ROOT
from models.presets import (EXPERIMENTS, FEATURES, FULL_FEATURES, LEGACY_NAMES,
                            FREQUENCY_FEATURES, FILM_LAYERS, PATH_FEATURES, PATH_EXPERIMENTS)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FREQUENCY_CONFIG_KEYS = ("normalization_file", "film_enabled", "film_layers", "condition_dim",
                         "geometry_enabled", "frequency_channel", "use_fspl", "amp_dtype", "path_features")
ABLATION_DEFAULTS = {"paired_sampling": False, "edge_loss_weight": 0.,
                     "delta_loss_weight": 0., "gap_neighbor_weight": 1., "decoder_refinement": False,
                     "early_stopping_patience": 0}


@dataclass(frozen=True)
class Config:
    experiment: str = "physics_unet"
    model: str = "tiny"
    head: str = "residual"
    features: tuple[str, ...] = FULL_FEATURES
    bands: tuple[str, ...] = ("415", "58")
    width: int = 16
    groups: int = 8
    epochs: int = 20
    batch_size: int = 16
    num_workers: int = 4
    seed: int = 42
    loss: str = "mae"
    nlos_alpha: float = 0.0
    lr: float = 3e-4
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    device: str = "cuda"
    amp: bool = False
    amp_dtype: str = "float16"
    data_root: str = DEFAULT_DATA_ROOT
    output_dir: str = "runs/physics_unet"
    resume: str | None = None
    target_mode: str = "raw_db"
    profile_step_m: float = 1.0
    receiver_chunk_size: int = 128
    feature_dtype: str = "float32"
    cache_dir: str | None = None
    normalization_file: str | None = None
    film_enabled: bool = False
    film_layers: tuple[str, ...] = FILM_LAYERS
    condition_dim: int = 32
    geometry_enabled: bool = True
    frequency_channel: bool = True
    use_fspl: bool = True
    path_features: tuple[str, ...] = ()
    paired_sampling: bool = False
    early_stopping_patience: int = 0
    edge_loss_weight: float = 0.
    delta_loss_weight: float = 0.
    gap_neighbor_weight: float = 1.
    decoder_refinement: bool = False

    def to_dict(self) -> dict:
        result = asdict(self)
        result["features"] = list(self.features)
        result["bands"] = list(self.bands)
        # Absent defaults preserve configuration signatures in historical checkpoints.
        for key, default in ABLATION_DEFAULTS.items():
            if result[key] == default:
                result.pop(key)
        if self.model == "frequency_unet":
            result["film_layers"] = list(self.film_layers)
            if self.path_features:
                result["path_features"] = list(self.path_features)
            else:
                result.pop("path_features")  # Preserve existing checkpoint contracts.
        else:
            for key in FREQUENCY_CONFIG_KEYS:
                result.pop(key)  # Keep legacy checkpoint config dictionaries unchanged.
        return result


def _path(value, name: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be a nonempty path")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def _integer(value, name: str, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(value, name: str, *, positive: bool = False) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")


def resolve_config(config_path=None, *, experiment=None, overrides=None) -> Config:
    values = {}
    if config_path is not None:
        with _path(config_path, "config_path").open() as handle:
            values = json.load(handle)
        if not isinstance(values, dict):
            raise ValueError("config JSON must be an object")
    overrides = dict(overrides or {})
    experiment = LEGACY_NAMES.get(experiment, experiment) if isinstance(experiment, str) else experiment
    for source in (values, overrides):
        if isinstance(source.get("experiment"), str):
            source["experiment"] = LEGACY_NAMES.get(source["experiment"], source["experiment"])
    requested = [x for x in (experiment, values.get("experiment"), overrides.get("experiment"))
                 if x is not None]
    if any(x != requested[0] for x in requested):
        raise ValueError("conflicting experiment selections")
    name = requested[0] if requested else "physics_unet"
    if not isinstance(name, str) or name not in EXPERIMENTS:
        raise ValueError(f"unknown experiment: {name!r}")
    allowed = {f.name for f in fields(Config)}
    unknown = (values.keys() | overrides.keys()) - allowed
    if unknown:
        raise ValueError(f"unknown config fields: {sorted(unknown)}")
    profile = EXPERIMENTS[name]
    frequency_defaults = {}
    if profile.model == "frequency_unet":
        frequency_defaults = {"width": 64 if name == "frequency_wide" else 32,
                              "groups": 8, "batch_size": 4, "num_workers": 0,
                              "normalization_file": "cache/frequency_train_normalization_v1.json",
                              "film_enabled": name not in ("geometry_residual", "geometry_fspl_only"),
                              "path_features": PATH_EXPERIMENTS.get(name, ()),
                              "frequency_channel": name != "geometry_fspl_only"}
    elif (values.keys() | overrides.keys()) & (set(FREQUENCY_CONFIG_KEYS) | ABLATION_DEFAULTS.keys()):
        raise ValueError("frequency controls require a frequency model profile")
    resolved = {**asdict(Config()), **asdict(profile), "experiment": name,
                "output_dir": f"runs/{name}", **frequency_defaults, **values, **overrides}
    if profile.model == "frequency_unet":
        extra = resolved["path_features"]
        if not isinstance(extra, (tuple, list)) or tuple(extra) not in ((), PATH_FEATURES[:1], PATH_FEATURES[:2], PATH_FEATURES):
            raise ValueError("path_features must be a prefix of los, clearance_m, fresnel")
        if extra and not (resolved["geometry_enabled"] and resolved["frequency_channel"]):
            raise ValueError("path features require geometry and the frequency channel")
        feature_order = (FREQUENCY_FEATURES if resolved["geometry_enabled"] else ("H", "tx", "log_frequency")) + tuple(extra)
        if "features" not in values and "features" not in overrides:
            resolved["features"] = feature_order
        head = "residual" if resolved["use_fspl"] else "direct"
        if "head" not in values and "head" not in overrides:
            resolved["head"] = head
    for key in ("features", "bands", "film_layers", "path_features"):
        sequence = resolved[key]
        if not isinstance(sequence, (list, tuple)) or any(not isinstance(x, str) for x in sequence):
            raise ValueError(f"{key} must be a list of strings")
        if len(set(sequence)) != len(sequence):
            raise ValueError(f"{key} contains duplicates")
        resolved[key] = tuple(sequence)
    for key in ("data_root", "output_dir", "resume", "cache_dir", "normalization_file"):
        if resolved[key] is not None:
            resolved[key] = str(_path(resolved[key], key))
        elif key in ("data_root", "output_dir"):
            raise ValueError(f"{key} is required")
    cfg = Config(**resolved)
    for key in ("width", "groups", "epochs", "batch_size", "receiver_chunk_size"):
        _integer(getattr(cfg, key), key, 1)
    for key in ("num_workers", "seed"):
        _integer(getattr(cfg, key), key, 0)
    for key in ("lr", "profile_step_m"):
        _number(getattr(cfg, key), key, positive=True)
    for key in ("weight_decay", "nlos_alpha"):
        _number(getattr(cfg, key), key)
    if cfg.width % cfg.groups:
        raise ValueError("width must be divisible by GroupNorm groups")
    expected_head = ("residual" if cfg.use_fspl else "direct") if profile.model == "frequency_unet" else profile.head
    if cfg.model != profile.model or cfg.head != expected_head:
        raise ValueError("model/head must match the registered experiment")
    if cfg.model == "unet" and any((cfg.width * k) % min(8, cfg.width * k)
                                  for k in (1, 2, 4, 8, 16)):
        raise ValueError("width is incompatible with the unet GroupNorm architecture")
    if cfg.model == "frequency_unet":
        for key in ("film_enabled", "geometry_enabled", "frequency_channel", "use_fspl",
                    "paired_sampling", "decoder_refinement"):
            if type(getattr(cfg, key)) is not bool:
                raise ValueError(f"{key} must be boolean")
        _integer(cfg.condition_dim, "condition_dim", 1)
        _integer(cfg.early_stopping_patience, "early_stopping_patience", 0)
        for key in ("edge_loss_weight", "delta_loss_weight", "gap_neighbor_weight"):
            _number(getattr(cfg, key), key)
        if cfg.gap_neighbor_weight < 1:
            raise ValueError("gap_neighbor_weight must be at least 1")
        if cfg.delta_loss_weight and not cfg.paired_sampling:
            raise ValueError("frequency difference supervision requires paired_sampling")
        from models.frequency_unet import LAYER_CHANNELS
        if not cfg.film_layers or set(cfg.film_layers) - LAYER_CHANNELS.keys():
            raise ValueError("unknown or empty FiLM layer selection")
        if cfg.width not in (32, 64) or cfg.groups != 8:
            raise ValueError("frequency U-Net requires width=32 or 64 and groups=8")
        if cfg.features != feature_order or cfg.normalization_file is None:
            raise ValueError("frequency input signature/frozen normalization is required")
        if name == "geometry_fspl_only" and (cfg.film_enabled or cfg.frequency_channel):
            raise ValueError("geometry_fspl_only disables all learned frequency conditions")
        if cfg.bands != ("415", "58") or cfg.loss != "mse" or cfg.target_mode != "raw_db" or cfg.nlos_alpha != 0:
            raise ValueError("frequency profiles require both bands, raw dB MSE and no NLoS reweighting")
    elif set(cfg.features) - FEATURES:
        raise ValueError("unknown or forbidden input features (GT/mask must never be inputs)")
    if cfg.model == "fspl" and cfg.features:
        raise ValueError("FSPL baseline has no network input features")
    if cfg.model not in ("fspl", "frequency_unet") and not {"height", "tx", "band"}.issubset(cfg.features):
        raise ValueError("network features must include height, tx and band")
    if cfg.model != "frequency_unet" and cfg.head == "residual" and "fspl" not in cfg.features:
        raise ValueError("residual experiment requires the fspl input")
    if not cfg.bands or set(cfg.bands) - {"415", "58"}:
        raise ValueError("bands must contain 415 and/or 58, without duplicates")
    if cfg.loss not in ("mae", "mse"):
        raise ValueError("loss must be mae or mse")
    if cfg.optimizer != "adamw" or cfg.scheduler != "cosine":
        raise ValueError("supported optimizer/scheduler are adamw/cosine")
    if cfg.target_mode not in ("raw_db", "official_clipped"):
        raise ValueError("unsupported target_mode")
    if cfg.feature_dtype not in ("float32", "float64"):
        raise ValueError("feature_dtype must be float32 or float64")
    if not isinstance(cfg.device, str) or not re.fullmatch(r"cpu|cuda(?::\d+)?", cfg.device):
        raise ValueError("device must be cpu, cuda or cuda:N")
    if type(cfg.amp) is not bool or (cfg.amp and cfg.device == "cpu"):
        raise ValueError("amp must be boolean and requires CUDA")
    if cfg.amp_dtype not in ("float16", "bfloat16"):
        raise ValueError("amp_dtype must be float16 or bfloat16")
    data = Path(cfg.data_root)
    for key in ("output_dir", "cache_dir"):
        if getattr(cfg, key) is not None:
            dest = Path(getattr(cfg, key))
            if dest.is_relative_to(data) or data.is_relative_to(dest):
                raise ValueError(f"{key} must be separate from the read-only data root")
    return cfg


def validate_runtime(cfg: Config, *, for_training: bool = False) -> None:
    """Validate runtime requests without creating directories or loading weights.

    Schema-only configuration checks do not need CUDA. Training callers must call
    this with for_training=True before any write; checkpoint content compatibility
    is checked separately by the checkpoint loader.
    """
    if cfg.device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; select cpu explicitly")
        index = int(cfg.device.partition(":")[2] or "0")
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {index} is unavailable")
        if cfg.amp and cfg.amp_dtype == "bfloat16":
            with torch.cuda.device(index):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError("selected GPU does not support BF16; use --amp-dtype float16")
    if cfg.resume is not None and not Path(cfg.resume).is_file():
        raise ValueError(f"resume checkpoint not found: {cfg.resume}")
    dest = Path(cfg.output_dir)
    if dest.exists() and not dest.is_dir():
        raise ValueError("output_dir exists and is not a directory")
    if for_training and dest.exists() and cfg.resume is None:
        raise ValueError("output_dir already exists; select a new directory or resume explicitly")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check experiment configuration without training")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS))
    for name in ("device", "data-root", "output-dir", "resume", "loss"):
        parser.add_argument(f"--{name}")
    for name in ("epochs", "batch-size", "width", "groups", "seed", "num-workers"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--bands", nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check schema only (default)")
    mode.add_argument("--dry-run", action="store_true", help="also validate device and planned run paths")
    args = vars(parser.parse_args(argv))
    path, name = args.pop("config"), args.pop("experiment")
    dry_run = args.pop("dry_run")
    args.pop("check")
    try:
        cfg = resolve_config(path, experiment=name, overrides={k: v for k, v in args.items() if v is not None})
        if dry_run and cfg.model != "frequency_unet":
            validate_runtime(cfg, for_training=True)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    model_report = {}
    if cfg.model == "frequency_unet":
        from models.network import build_model, parameter_report
        model_report = {"model": parameter_report(build_model(cfg))}
    print(json.dumps({"mode": "dry-run" if dry_run else "check", "training_started": False,
                      "config": cfg.to_dict(), **model_report}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
