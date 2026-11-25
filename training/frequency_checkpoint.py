"""Version 2 frequency checkpoints, independent inference and strict resume."""
import math
import random

import numpy as np
import torch

from data.normalization import FrozenNormalization
from data.features import BAND_FREQUENCIES_HZ
from training.config import resolve_config, validate_runtime


def input_output_contract(cfg, normalization):
    return {"features": list(cfg.features), "frequency_unit": "Hz", "bands_hz": BAND_FREQUENCIES_HZ,
            "physical": normalization.to_dict()["geometry_config"], "output_unit": "dB",
            "output_scale": 1., "use_fspl": cfg.use_fspl, "normalization_id": normalization.identity}


def data_identity(dataset):
    return {"input": dataset.input_identity,
            **({"supervision": dataset.supervision_identity} if dataset.has_supervision else {})}


def capture_rng(device):
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if device.startswith("cuda") else []}


def validate_format(state):
    if (state.get("format_version") != 2 or state.get("resume_granularity") != "consumed_batch_boundary" or
            state.get("config", {}).get("model") != "frequency_unet"):
        raise ValueError("not a version 2 frequency checkpoint")
    required = {"normalization", "contract", "model", "optimizer", "scheduler", "scaler", "rng",
                "epoch", "global_step", "total_consumed", "consecutive_skips", "sampler", "budget",
                "execution", "data_identity", "code_identity", "validation", "best_metric", "history",
                "pending", "finalized"}
    if required - state.keys():
        raise ValueError("incomplete step checkpoint")
    pending = state["pending"]
    if type(state["finalized"]) is not bool or (state["finalized"] and pending is not None):
        raise ValueError("invalid finalized checkpoint state")
    if pending is not None:
        if (not isinstance(pending, dict) or set(pending) != {"kind", "reason", "evaluated", "write_best", "select_best"}
                or pending["kind"] not in ("epoch", "final")
                or any(type(pending[k]) is not bool for k in ("evaluated", "write_best", "select_best"))
                or (pending["write_best"] and (not pending["evaluated"] or not pending["select_best"]))
                or (pending["evaluated"] and state["validation"] is None)
                or (pending["select_best"] and state["execution"]["mode"] != "execute")):
            raise ValueError("invalid pending finalization state")
    cfg = resolve_config(overrides=state["config"])
    norm = FrozenNormalization(state["normalization"])
    if state["contract"] != input_output_contract(cfg, norm):
        raise ValueError("checkpoint physical/feature/normalization contract mismatch")
    return norm


def validate_inference(state, cfg, dataset):
    norm = validate_format(state)
    keys = ("model", "head", "features", "bands", "width", "groups", "film_enabled", "film_layers",
            "condition_dim", "geometry_enabled", "frequency_channel", "use_fspl", "feature_dtype")
    current = cfg.to_dict()
    if state["config"].get("decoder_refinement", False) != cfg.decoder_refinement:
        raise ValueError("checkpoint decoder refinement configuration mismatch")
    if any(state["config"].get(k) != current[k] for k in keys):
        raise ValueError("checkpoint inference configuration mismatch")
    if dataset.normalization.identity != norm.identity:
        raise ValueError("checkpoint normalization mismatch")
    dataset.validate_inputs()
    known = state["data_identity"].get(dataset.split)
    if known is not None and known["input"] != dataset.input_identity:
        raise ValueError("checkpoint input data identity mismatch")
    if (known is not None and dataset.has_supervision and
            known.get("supervision") != dataset.supervision_identity):
        raise ValueError("checkpoint supervision data identity mismatch")


def validate_resume(state, cfg, train_set, val_set, execution, sampler, code):
    validate_inference(state, cfg, train_set)
    validate_inference(state, cfg, val_set)
    ignored = {"resume", "normalization_file", "cache_dir", "num_workers"}
    current = cfg.to_dict()
    if (set(current) != set(state["config"]) or
            any(state["config"][k] != v for k, v in current.items() if k not in ignored)):
        raise ValueError("resume config/output/schedule mismatch")
    if state["execution"] != execution:
        raise ValueError("resume execution/budget mismatch")
    if state["data_identity"] != {"train": data_identity(train_set), "val": data_identity(val_set)}:
        raise ValueError("resume supervision/input identity mismatch")
    if state["code_identity"]["source_sha256"] != code["source_sha256"]:
        raise ValueError("resume implementation source changed")
    if state.get("torch_version") != str(torch.__version__) or state.get("threads") != torch.get_num_threads():
        raise ValueError("resume torch version/thread count mismatch")
    sampler.load_state_dict(state["sampler"])
    if cfg.early_stopping_patience:
        stale = state.get("epochs_without_improvement")
        if type(stale) is not int or not 0 <= stale <= sampler.epoch:
            raise ValueError("invalid early stopping counter")
    epoch, step, consumed = state["epoch"], state["global_step"], state["total_consumed"]
    if (any(type(x) is not int or x < 0 for x in (epoch, step, consumed, state["consecutive_skips"])) or
            epoch != sampler.epoch or epoch > cfg.epochs or
            consumed != epoch * len(sampler.base) + sampler.cursor or
            step > consumed or state["budget"]["steps"] != step or state["budget"]["consumed"] != consumed):
        raise ValueError("checkpoint consumed/update/epoch counters disagree")
    sch = state["scheduler"]
    expected_lr = cfg.lr*(1 + math.cos(math.pi*epoch/cfg.epochs))/2
    if (sch.get("T_max") != cfg.epochs or sch.get("last_epoch") != epoch or
            sch.get("base_lrs") != [cfg.lr] or sch.get("eta_min") != 0 or
            sch.get("_step_count") != epoch+1 or len(sch.get("_last_lr", [])) != 1 or
            not math.isclose(sch["_last_lr"][0], expected_lr, rel_tol=1e-12, abs_tol=1e-15)):
        raise ValueError("checkpoint scheduler reset or schedule mismatch")
    groups = state["optimizer"].get("param_groups", [])
    if (len(groups) != 1 or groups[0].get("lr") != sch["_last_lr"][0] or
            groups[0].get("weight_decay") != cfg.weight_decay or groups[0].get("betas") != (0.9, .999)):
        raise ValueError("checkpoint optimizer/scheduler mismatch")
    opt = state["optimizer"].get("state", {})
    if step and (set(opt) != set(groups[0]["params"]) or any(float(x.get("step", -1)) != step for x in opt.values())):
        raise ValueError("optimizer update states missing/reset")
    if not step and opt:
        raise ValueError("optimizer has updates but global step is zero")
    if bool(state["scaler"]) != (cfg.amp and cfg.amp_dtype == "float16"):
        raise ValueError("AMP state mismatch")


def load_inference(checkpoint, *, data_root=None, split="val", device="cpu", supervised=False, cfg=None, cache_dir=None):
    """Replay embedded statistics; only supervised loading checks label identities."""
    from training.checkpoint import read_checkpoint
    from data.loader import dataset_from_config
    from models.network import build_model
    state = read_checkpoint(checkpoint)
    norm = validate_format(state)
    if cfg is None:
        values = {**state["config"], "device": device, "resume": None, "amp": False}
        if data_root is not None:
            values["data_root"] = str(data_root)
        if cache_dir is not None:
            values["cache_dir"] = str(cache_dir)
        cfg = resolve_config(overrides=values)
    validate_runtime(cfg)
    dataset = dataset_from_config(cfg, split, input_only=not supervised, normalization=norm)
    validate_inference(state, cfg, dataset)
    model = build_model(cfg)
    model.load_state_dict(state["model"], strict=True)
    return model.to(cfg.device).eval(), dataset, state
