"""Train a LunarRM model; use --dry-run to check settings without training."""

import argparse
import json
import os

os.environ["MKL_THREADING_LAYER"] = "GNU"
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy  # Initialize NumPy/MKL before PyTorch loads libgomp in Conda environments.
import torch
from training.config import resolve_config, validate_runtime
from training.checkpoint import read_checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--experiment")
    for key in ("data-root", "output-dir", "resume", "loss", "cache-dir", "normalization-file"):
        parser.add_argument(f"--{key}")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--device")
    device.add_argument("-gpu", "--gpu", type=int, help="visible CUDA index; equivalent to --device cuda:N")
    for key in ("epochs", "batch-size", "num-workers", "seed", "width", "groups"):
        parser.add_argument(f"--{key}", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--early-stopping-patience", type=int,
                        help="stop after this many complete validation epochs without a new minimum (0 disables)")
    parser.add_argument("--paired-sampling", action="store_true", default=None)
    parser.add_argument("--decoder-refinement", action="store_true", default=None)
    for key in ("edge-loss-weight", "delta-loss-weight", "gap-neighbor-weight"):
        parser.add_argument(f"--{key}", type=float)
    parser.add_argument("--amp", action="store_true", default=None)
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"),
                        help="enable mixed precision with this dtype (frequency models)")
    parser.add_argument("--threads", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="explicitly request training")
    mode.add_argument("--smoke", action="store_true", help="fixed B/C subset with shared 100-step/600-second budget")
    mode.add_argument("--dry-run", action="store_true", help="validate only; do not train")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--budget-file")
    parser.add_argument("--pause-after-steps", type=int, help="save and pause this invocation without resetting allocation")
    parser.add_argument("--max-skips", type=int)
    parser.add_argument("--save-every-steps", type=int,
                        help="extra checkpoint interval in consumed batches; 0 saves at epoch/end only")
    args = vars(parser.parse_args(argv))
    explicit_execute = args.pop("execute")
    smoke = args.pop("smoke")
    execution_options = {k: args.pop(k) for k in ("max_steps", "max_seconds", "budget_file", "pause_after_steps", "max_skips", "save_every_steps")}
    if args["amp_dtype"] is not None:
        args["amp"] = True
    threads = args.pop("threads")
    execute = not args.pop("dry_run")
    path, experiment = args.pop("config"), args.pop("experiment")
    gpu = args.pop("gpu")
    try:
        if gpu is not None:
            if gpu < 0:
                raise ValueError("gpu index must be nonnegative")
            args["device"] = f"cuda:{gpu}"
        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
        values = read_checkpoint(args["resume"])["config"].copy() if args["resume"] and not path else {}
        values.update({k: v for k, v in args.items() if v is not None})
        cfg = resolve_config(path, experiment=experiment, overrides=values)
        if cfg.model == "frequency_unet":
            if explicit_execute or smoke:
                from training.frequency_engine import train_frequency
                train_frequency(cfg, mode="smoke" if smoke else "execute", **execution_options)
                return
            from models.network import build_model, parameter_report
            print(json.dumps({"training_started": False, "mode": "check", "config": cfg.to_dict(),
                              "model": parameter_report(build_model(cfg))}, indent=2))
            return
        if smoke or any(v is not None for v in execution_options.values()):
            raise ValueError("budget execution controls require a frequency profile")
        validate_runtime(cfg, for_training=True)
        if cfg.batch_size % len(cfg.bands):
            raise ValueError("batch_size must be divisible by band count")
        if execute:
            from training.engine import train
            train(cfg)
        else:
            print(json.dumps({"training_started": False, "mode": "dry-run", "config": cfg.to_dict()}, indent=2))
    except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
