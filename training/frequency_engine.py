"""Shared B/C execution loop with durable budgets and consumed-batch resumes."""
from pathlib import Path
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.loader import dataset_from_config
from data.normalization import FrozenNormalization
from data.sampling import ConsumedBatchSampler
from models.network import build_model, forward_batch
from training.budget import BudgetLedger, SMOKE_LEDGER, atomic_json
from training.checkpoint import atomic_save, read_checkpoint, restore_rng
from training.config import resolve_config, validate_runtime
from training.evaluation import evaluate_model
from training.frequency_checkpoint import (capture_rng, data_identity, input_output_contract,
                                           validate_resume)
from training.losses import frequency_training_loss
from training.metrics import selection_score
from training.provenance import code_identity


def fixed_rows(dataset):
    """First published single/multi identity, no label-based selection."""
    selected = [next((i for i, row in enumerate(dataset.rows) if row["group"] == group), None)
                for group in ("single", "multi")]
    selected = [i for i in selected if i is not None]
    if len(selected) < 2:  # Small synthetic datasets may contain only one group.
        selected = sorted(set(selected + list(range(min(2, len(dataset.rows))))))
    return selected


def _live_inputs(dataset):
    dataset.validate_inputs()
    # Label-free inference never uses supervision identities.
    store = dataset.raw_dataset.store
    from data.storage import file_identity
    for name, previous in dataset.supervision_identity["files"].items():
        current = file_identity(store.root / name)
        if any(current.get(k) != previous[k] for k in current):
            raise ValueError(f"supervision identity changed: {name}")


def train_frequency(cfg, *, mode, max_steps=None, max_seconds=None, budget_file=None,
                    pause_after_steps=None, max_skips=None, save_every_steps=None):
    """Explicit execution only. pause_after_steps is an invocation boundary,
    not a new allocation. Smoke always uses the repository's one B/C ledger.

    Formal training saves at epoch/end boundaries and optional batch intervals;
    interruption replays from the latest checkpoint. Smoke retains per-batch commits.
    """
    setup_start = time.monotonic()
    cfg = resolve_config(overrides=cfg.to_dict())
    if cfg.model != "frequency_unet" or mode not in ("smoke", "execute"):
        raise ValueError("explicit frequency smoke/execute required")
    validate_runtime(cfg, for_training=True)
    if cfg.batch_size % 2:
        raise ValueError("frequency training needs balanced dual-band batches")
    if pause_after_steps is not None and (type(pause_after_steps) is not int or pause_after_steps < 1):
        raise ValueError("pause_after_steps must be positive")
    state = read_checkpoint(cfg.resume) if cfg.resume else None
    saved_execution = state["execution"] if state and state["format_version"] == 2 else {}
    norm = FrozenNormalization(state["normalization"]) if state and state["format_version"] == 2 else None
    if norm is not None and Path(cfg.normalization_file).exists():
        if FrozenNormalization.from_file(cfg.normalization_file).identity != norm.identity:
            raise ValueError("resume normalization artifact changed")
    train_set = dataset_from_config(cfg, "train", augment=True, normalization=norm)
    val_set = dataset_from_config(cfg, "val", normalization=train_set.normalization)
    _live_inputs(train_set)
    _live_inputs(val_set)
    rows = fixed_rows(train_set) if mode == "smoke" else list(range(len(train_set.rows)))
    val_rows = fixed_rows(val_set) if mode == "smoke" else None
    sampler = ConsumedBatchSampler(len(train_set.rows), rows, cfg.batch_size, cfg.seed,
                                   paired=cfg.paired_sampling)
    max_steps = (saved_execution.get("max_steps", 50 if mode == "smoke" else cfg.epochs*len(sampler))
                 if max_steps is None else max_steps)
    max_seconds = (saved_execution.get("max_seconds", 300 if mode == "smoke" else 86400.)
                   if max_seconds is None else max_seconds)
    max_skips = saved_execution.get("max_skips", 10) if max_skips is None else max_skips
    save_every_steps = (saved_execution.get("save_every_steps", 1 if mode == "smoke" else 0)
                        if save_every_steps is None else save_every_steps)
    if type(save_every_steps) is not int or save_every_steps < 0:
        raise ValueError("save_every_steps must be a nonnegative integer")
    if mode == "smoke" and save_every_steps != 1:
        raise ValueError("smoke requires save_every_steps=1")
    if type(max_skips) is not int or max_skips < 1:
        raise ValueError("max_skips must be positive")
    output = Path(cfg.output_dir)
    if mode == "smoke":
        ledger_path = SMOKE_LEDGER.resolve()
        if budget_file is not None and Path(budget_file).resolve() != ledger_path:
            raise ValueError(f"smoke budget-file must be the shared ledger: {ledger_path}")
    else:
        ledger_path = Path(budget_file or (state["budget"]["ledger_path"] if state else
                                         str(output) + ".budget.json")).resolve()
    if ledger_path.is_relative_to(Path(cfg.data_root)) or Path(cfg.data_root).is_relative_to(ledger_path):
        raise ValueError("budget ledger must be outside read-only data")
    if ledger_path == output or ledger_path.is_relative_to(output):
        raise ValueError("budget ledger must survive the run directory, keep it outside output_dir")
    execution = {"mode": mode, "max_steps": max_steps, "max_seconds": max_seconds, "max_skips": max_skips,
                 "train_rows": rows, "val_rows": val_rows, "frequency_unit": "Hz",
                 "save_every_steps": save_every_steps}
    code = code_identity()
    if state:
        validate_resume(state, cfg, train_set, val_set, execution, sampler, code)
        if Path(cfg.resume).resolve() != output / "last.pt" or not output.is_dir():
            raise ValueError("resume must use the existing run's last.pt; relocation cannot reset budget")
    # Model/optimizer compatibility is checked before allocating a run or ledger.
    model = build_model(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scale_enabled = cfg.amp and cfg.amp_dtype == "float16"
    scaler = (torch.amp.GradScaler("cuda", enabled=scale_enabled) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=scale_enabled))
    step, consumed, consecutive = 0, 0, 0
    history, best_metric, validation = [], None, None
    best_validation, epochs_without_improvement = None, 0
    pending, finalized = None, False
    if state:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, consumed, consecutive = state["global_step"], state["total_consumed"], state["consecutive_skips"]
        history, best_metric, validation = state["history"], state["best_metric"], state["validation"]
        best_validation = state.get("best_validation")
        if cfg.early_stopping_patience:
            epochs_without_improvement = state["epochs_without_improvement"]
        pending, finalized = state["pending"], state["finalized"]
        restore_rng(state["rng"])
    else:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed % 2**32)
        torch.random.default_generator.manual_seed(cfg.seed)
        if cfg.device.startswith("cuda"):
            torch.cuda.manual_seed_all(cfg.seed)
    invocation_steps = 0
    setup_seconds = time.monotonic() - setup_start
    overhead = {"setup_seconds": setup_seconds, "checkpoint_seconds": 0., "validation_seconds": 0.}
    with BudgetLedger(ledger_path, mode, checkpointed=mode == "execute") as ledger:
        ledger.attach(cfg.experiment, output, max_steps, max_seconds,
                      resume=state["budget"] if state else None, checkpoint=cfg.resume)
        previous_training_seconds = ledger.record["seconds"]
        latest = state
        if not state:
            ledger.begin()  # Reserve allocation before the first run-directory write.
            output.mkdir(parents=True, exist_ok=False)
            atomic_json({"config": cfg.to_dict(), "execution": execution,
                         "code_identity": code,
                         "model": {"parameters": sum(p.numel() for p in model.parameters()), "model": cfg.model},
                         "train_sample_ids": [train_set.rows[i]["sample_id"] for i in rows],
                         "val_sample_ids": [val_set.rows[i]["sample_id"] for i in val_rows] if val_rows else "all",
                         "normalization_id": train_set.normalization.identity}, output / "run.json")

        def snapshot(reason):
            return {"format_version": 2, "resume_granularity": "consumed_batch_boundary",
                    "config": cfg.to_dict(), "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "rng": capture_rng(cfg.device), "epoch": sampler.epoch, "global_step": step,
                    "total_consumed": consumed, "consecutive_skips": consecutive,
                    "sampler": sampler.state_dict(), "budget": ledger.snapshot(), "execution": execution,
                    "normalization": train_set.normalization.to_dict(),
                    "contract": input_output_contract(cfg, train_set.normalization),
                    "data_identity": {"train": data_identity(train_set), "val": data_identity(val_set)},
                    "code_identity": code, "validation": validation, "best_metric": best_metric,
                    "best_validation": best_validation, "epochs_without_improvement": epochs_without_improvement,
                    "stop_reason": reason, "pending": pending, "finalized": finalized,
                    "history": history, "torch_version": str(torch.__version__),
                    "threads": torch.get_num_threads(), "invocation_overhead": overhead.copy()}

        def save(reason):
            nonlocal latest
            start = time.monotonic()
            result = snapshot(reason)
            atomic_save(result, output / "last.pt")
            ledger.commit(output / "last.pt")
            overhead["checkpoint_seconds"] += time.monotonic()-start
            latest = result
            return result

        def control_save(reason):
            ledger.begin()
            return save(reason)

        def evaluate():
            start = time.monotonic()
            indices = ([band*len(val_set.rows)+row for band in range(2) for row in val_rows]
                       if val_rows is not None else None)
            result = evaluate_model(model, val_set, batch_size=cfg.batch_size, device=cfg.device,
                                    num_workers=cfg.num_workers, indices=indices)
            overhead["validation_seconds"] += time.monotonic()-start
            return result

        def stopped():
            # A full cursor without an epoch increment is a terminal empty epoch.
            if consecutive >= max_skips or not len(sampler):
                return "no_progress"
            if cfg.early_stopping_patience and epochs_without_improvement >= cfg.early_stopping_patience:
                return "early_stopping"
            return ledger.stop_reason() or ("epochs" if sampler.epoch >= cfg.epochs else None)

        def write_report(result):
            invocation_wall = time.monotonic()-setup_start
            accounted = sum(v for k, v in overhead.items() if k != "other_seconds")
            overhead["other_seconds"] = max(0., invocation_wall - accounted -
                                            (ledger.record["seconds"] - previous_training_seconds))
            atomic_json({"stop_reason": result["stop_reason"], "global_step": step,
                         "completed_epochs": result["epoch"],
                         "total_consumed": consumed, "budget": result["budget"],
                         "validation": result["validation"], "best_validation": result.get("best_validation"),
                         "overhead": overhead,
                         "invocation_wall_seconds_before_report_write": invocation_wall}, output / "result.json")

        def finish_pending():
            nonlocal pending, finalized, validation, best_metric
            nonlocal best_validation, epochs_without_improvement
            if not pending:
                return
            reason = pending["reason"] or "epoch_boundary"
            if not pending["evaluated"]:
                validation = evaluate()
                pending = {**pending, "evaluated": True}
                if pending["select_best"] and validation["scope"] == "full":
                    score = selection_score(validation, require_official=True)
                    if best_metric is None or score < best_metric:
                        best_metric = score
                        best_validation = {"checkpoint": "best.pt", "epoch": sampler.epoch,
                                           "equal_band_rmse_db": score,
                                           "rmse_415mhz": validation["bands"]["415"]["rmse_db"],
                                           "rmse_5775mhz": validation["bands"]["58"]["rmse_db"]}
                        epochs_without_improvement = 0
                        pending["write_best"] = True
                    elif cfg.early_stopping_patience:
                        epochs_without_improvement += 1
                        if (epochs_without_improvement >= cfg.early_stopping_patience
                                and pending["reason"] in (None, "paused")):
                            reason = "early_stopping"
                            pending.update(kind="final", reason=reason)
                # Persist the decision BEFORE publishing best. Recovery repeats the
                # same write with the same weights, without forgetting the minimum.
                control_save(reason)
            from training.curves import record_validation
            recent = [r["loss_db2"] for r in history if r["epoch"] ==
                      (sampler.epoch - 1 if sampler.cursor == 0 else sampler.epoch)
                      and r["loss_db2"] is not None]
            record_validation(output, epoch=sampler.epoch + sampler.cursor/max(1, len(sampler.base)),
                              consumed=consumed, learning_rate=optimizer.param_groups[0]["lr"],
                              train_mse=sum(recent)/len(recent) if recent else None, validation=validation)
            print(f"Val epoch {sampler.epoch}: mean RMSE={validation['equal_band_rmse_db']} dB; "
                  f"415 MHz={validation['bands']['415']['rmse_db']}; "
                  f"5775 MHz={validation['bands']['58']['rmse_db']}", flush=True)
            if pending["write_best"]:
                atomic_save(snapshot("official_best"), output / "best.pt")
            finalized = pending["kind"] == "final"
            pending = None
            control_save(reason)
            if finalized:
                write_report(latest)  # May be repeated from the finalized checkpoint.

        if not state and mode == "execute":
            save("initial")  # A first-epoch interruption can restart from initialization.
        was_pending_final = pending is not None and pending["kind"] == "final"
        finish_pending()
        if finalized:
            write_report(latest)
            if was_pending_final or stopped():
                return latest

        loader = DataLoader(train_set, batch_sampler=sampler, num_workers=cfg.num_workers,
                            generator=torch.Generator(), pin_memory=cfg.device.startswith("cuda"),
                            **({"multiprocessing_context": "spawn", "timeout": 120,
                                "persistent_workers": True, "prefetch_factor": 2}
                               if cfg.num_workers else {}))
        reason = None
        while reason is None:
            reason = stopped() or ("paused" if pause_after_steps is not None and
                                   invocation_steps >= pause_after_steps else None)
            if reason:
                break
            finalized = False
            train_set.set_epoch(sampler.epoch)
            loader.generator.manual_seed(cfg.seed + sampler.epoch)
            iterator = None
            with tqdm(total=len(sampler.base), initial=sampler.cursor,
                      desc=f"Train {sampler.epoch + 1}/{cfg.epochs}", unit="batch",
                      mininterval=5.0 if os.environ.get("LUNAR_PROGRESS") == "1" else 0.1,
                      dynamic_ncols=True, disable=False if os.environ.get("LUNAR_PROGRESS") == "1" else None) as progress:
                while len(sampler):
                    reason = (ledger.stop_reason() or ("no_progress" if consecutive >= max_skips else None) or
                              ("paused" if pause_after_steps is not None and invocation_steps >= pause_after_steps else None))
                    if reason:
                        break
                    ledger.begin()
                    start = time.monotonic()
                    if iterator is None:
                        iterator = iter(loader)  # Include worker startup/prefetch in training time.
                    batch = next(iterator)
                    model.train()
                    learning_rate = optimizer.param_groups[0]["lr"]
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda" if cfg.device.startswith("cuda") else "cpu",
                                        dtype=getattr(torch, cfg.amp_dtype), enabled=cfg.amp):
                        prediction = forward_batch(model, batch, device=cfg.device)
                    details = frequency_training_loss(prediction, batch, cfg)
                    loss = details["loss"]
                    updated = False
                    skip_reason = details["skip_reason"]
                    if loss is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        if not scaler.is_enabled() and any(
                                p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                            raise FloatingPointError("nonfinite parameter gradient; unsafe run stopped")
                        scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        # GradScaler skips the optimizer and backs off on overflow.
                        # A skipped batch still commits its scale, consumption and time.
                        updated = scaler.get_scale() >= scale
                        if not updated:
                            skip_reason = "amp_overflow"
                    if updated:
                        step += 1
                        invocation_steps += 1
                        consecutive = 0
                    else:
                        consecutive += 1
                    if cfg.device.startswith("cuda"):
                        torch.cuda.synchronize(cfg.device)
                    elapsed = time.monotonic() - start
                    sampler.mark_consumed()
                    consumed += 1
                    ledger.consume(elapsed, updated)
                    history.append({"global_step": step, "epoch": sampler.epoch, "cursor": sampler.cursor,
                                    "samples": list(zip(batch["band"], batch["sample_id"])),
                                    "augmentation": batch["augmentation_code"].tolist(),
                                    "loss_db2": float(loss.detach()) if loss is not None else None,
                                    **{k: float(v) for k, v in details.get("components", {}).items()},
                                    "optimizer_updated": updated,
                                    "skip_reason": skip_reason, "training_seconds": elapsed})
                    epoch_complete = not len(sampler)
                    if epoch_complete:
                        if any(item.get("optimizer_updated", item["loss_db2"] is not None)
                               for item in history[-len(sampler.base):]):
                            scheduler.step()
                            sampler.next_epoch()
                        else:
                            # An entirely skipped epoch cannot advance the LR schedule.
                            reason = "no_progress"
                    reason = reason or stopped() or ("paused" if pause_after_steps is not None and
                                                      invocation_steps >= pause_after_steps else None)
                    if reason or (epoch_complete and mode == "execute"):
                        pending = {"kind": "final" if reason else "epoch", "reason": reason,
                                   "evaluated": False, "write_best": False,
                                   "select_best": epoch_complete and sampler.cursor == 0 and mode == "execute"}
                    if pending or epoch_complete or (save_every_steps and consumed % save_every_steps == 0):
                        save(reason or "batch_boundary")
                    loss_value = history[-1]["loss_db2"]
                    progress.set_postfix(
                        loss=f"{loss_value:.5f}" if loss_value is not None else "empty mask",
                        lr=f"{learning_rate:.2g}",
                        **({"skip": skip_reason} if skip_reason else {}),
                        refresh=False,
                    )
                    progress.update(1)
                    if pending:
                        progress.close()  # Finish the train line before validation starts.
                    finish_pending()
                    if epoch_complete or reason:
                        break
            del iterator
        del loader
        _live_inputs(train_set)
        _live_inputs(val_set)
        if not finalized:
            pending = {"kind": "final", "reason": reason, "evaluated": False,
                       "write_best": False, "select_best": False}
            control_save(reason)
            finish_pending()
        print(f"{cfg.experiment}: {reason}; steps={step}, consumed={consumed}, "
              f"training_seconds={ledger.record['seconds']:.3f}", flush=True)
        return latest
