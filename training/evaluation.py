"""Complete validation or explicitly labelled fixed per-band subsets."""

from contextlib import nullcontext
import os

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from training.metrics import BandMetrics
from models.network import forward_batch
from training.validation_population import classify_coverage, dataset_source_identity
from training.prediction import full_precision


def evaluation_indices(dataset, max_per_band=None):
    if max_per_band is not None and (type(max_per_band) is not int or max_per_band < 1):
        raise ValueError("max_per_band must be a positive integer")
    rows = len(dataset.rows)
    count = rows if max_per_band is None else min(rows, max_per_band)
    return [b * rows + i for b in range(len(dataset.bands)) for i in range(count)]


def evaluate_model(model, dataset, *, batch_size=16, device="cpu", num_workers=0, max_per_band=None,
                   grouped=False, coverage_edges=(0.5, 0.9), progress_desc="Val", indices=None):
    if not getattr(dataset, "has_supervision", True):
        raise ValueError("evaluation requires supervision; input-only data supports prediction only")
    if dataset.split != "val" or dataset.augment:
        raise ValueError("evaluation requires unaugmented fixed val data")
    if type(batch_size) is not int or batch_size < 1 or type(num_workers) is not int or num_workers < 0:
        raise ValueError("invalid evaluation batch size/worker count")
    strict_population = getattr(model, "model_kind", None) == "frequency_unet" or hasattr(dataset, "normalization")
    if strict_population and hasattr(dataset, "validate_inputs"):
        dataset.validate_inputs()
    explicit_indices = indices is not None
    if explicit_indices:
        if max_per_band is not None:
            raise ValueError("choose explicit evaluation indices or max_per_band, not both")
        indices = list(indices)
        if not indices or any(type(i) is not int or not 0 <= i < len(dataset) for i in indices):
            raise ValueError("evaluation indices must be nonempty in-range integers")
    else:
        indices = evaluation_indices(dataset, max_per_band)
    limited = explicit_indices or max_per_band is not None
    expected = [(dataset.bands[i // len(dataset.rows)], dataset.rows[i % len(dataset.rows)]["sample_id"])
                for i in indices]
    if len(set(expected)) != len(expected):
        raise ValueError("duplicate evaluation identity")
    source = dataset_source_identity(dataset) if strict_population else None
    if strict_population:
        classify_coverage(expected, source, limited=limited)
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False,
                        drop_last=False, num_workers=num_workers,
                        pin_memory=str(device).startswith("cuda"),
                        **({"generator": torch.Generator().manual_seed(0)} if strict_population else {}),
                        **({"multiprocessing_context": "spawn", "timeout": 120,
                            "prefetch_factor": 2} if num_workers else {}))
    was_training = model.training
    model.to(device).eval()
    metrics, seen = BandMetrics(), []
    from training.reporting import GroupedMetrics
    diagnostic = GroupedMetrics(coverage_edges) if grouped else None
    precision = full_precision() if strict_population else nullcontext()
    autocast = (torch.autocast(torch.device(device).type, enabled=False)
                if strict_population else nullcontext())
    try:
        with precision, autocast, torch.inference_mode(), tqdm(loader, desc=progress_desc, unit="batch",
                                          mininterval=5.0 if os.environ.get("LUNAR_PROGRESS") == "1" else 0.1,
                                          dynamic_ncols=True, disable=False if os.environ.get("LUNAR_PROGRESS") == "1" else None) as progress:
            for batch in progress:
                pred = forward_batch(model, batch, device=device)
                metrics.update(pred.cpu(), batch["target_db"], batch["valid_mask"], batch["band"])
                if diagnostic is not None:
                    if "geometric_los" not in batch:
                        raise ValueError("grouped evaluation requires geometric_los; set need_los=True")
                    diagnostic.update(pred.cpu(), batch["target_db"], batch["valid_mask"], batch["band"],
                                      batch["geometric_los"], batch["group"], batch["terrain_id"])
                seen.extend(zip(batch["band"], batch["sample_id"]))
    finally:
        model.train(was_training)
    if seen != expected:
        raise ValueError("missing, duplicate or unexpected validation identities")
    if strict_population and hasattr(dataset, "validate_inputs"):
        dataset.validate_inputs()
    coverage = (classify_coverage(seen, source, limited=limited) if strict_population
                else {"scope": "subset" if limited else "full"})
    return {**metrics.report(), **coverage,
            "items_seen": len(seen), "items_expected": len(expected),
            "full_dataset_items": len(dataset), "max_per_band": max_per_band,
            **({"requested_indices": indices} if explicit_indices else {}),
            **({"diagnostics": diagnostic.report()} if diagnostic is not None else {})}


def prepare_evaluation(cfg, checkpoint=None, *, need_los=False):
    from training.checkpoint import read_checkpoint, validate_inference
    from training.config import validate_runtime
    from data.loader import dataset_from_config
    from models.network import build_model
    validate_runtime(cfg)
    if cfg.model != "fspl" and checkpoint is None:
        raise ValueError("learned models require a checkpoint for evaluation")
    if cfg.model == "frequency_unet":
        if need_los:
            raise ValueError("frequency grouped LOS evaluation is not supported")
        from training.frequency_checkpoint import load_inference
        model, dataset, _ = load_inference(checkpoint, cfg=cfg, supervised=True)
        return model, dataset
    dataset = dataset_from_config(cfg, "val", need_los=need_los)
    model = build_model(cfg)
    if checkpoint is not None:
        state = read_checkpoint(checkpoint)
        validate_inference(state, cfg, dataset)
        model.load_state_dict(state["model"], strict=True)
    return model, dataset


def evaluate_checkpoint(cfg, checkpoint=None, *, batch_size=None, max_per_band=None,
                        grouped=False, coverage_edges=(0.5, 0.9)):
    from training.provenance import code_identity
    from data.storage import file_identity
    model, dataset = prepare_evaluation(cfg, checkpoint, need_los=grouped)
    metrics = evaluate_model(model, dataset, batch_size=cfg.batch_size if batch_size is None else batch_size,
                             device=cfg.device, num_workers=cfg.num_workers, max_per_band=max_per_band,
                             grouped=grouped, coverage_edges=coverage_edges)
    from training.frequency_checkpoint import data_identity
    identity = data_identity(dataset) if cfg.model == "frequency_unet" else dataset.identity
    return {"metrics": metrics, "config": cfg.to_dict(), "data_identity": {"val": identity},
            "code_identity": code_identity(), "checkpoint": file_identity(checkpoint, content_hash=True) if checkpoint else None,
            "target": "raw_db", "training_started": False}
