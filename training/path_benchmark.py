"""Time uncached path inputs and batch-one inference before training ablations."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from data.features import BAND_FREQUENCIES_HZ, profile_features
from data.loader import LunarInputDataset
from data.normalization import FrozenNormalization
from data.paths import DEFAULT_DATA_ROOT
from data.torch_profiles import profile_features_torch
from models.network import build_model
from training.benchmark import benchmark_case, measure, runtime_info
from training.config import resolve_config
from training.prediction import destination, full_precision, sha256
from training.provenance import code_identity


EXPERIMENTS = ("baseline", "add_los", "add_clearance", "add_fresnel", "wider_unet")


def difference(reference, actual):
    """Report sign changes separately: tiny errors can flip a binary LoS input."""
    result = {}
    for key in ("clearance_m", "fresnel"):
        delta = np.abs(reference[key].astype(np.float64)-actual[key].astype(np.float64))
        result[key] = {"max_abs": float(delta.max()), "mean_abs": float(delta.mean())}
    changed = reference["los"] != actual["los"]
    result["los_changed_pixels"] = int(changed.sum())
    result["los_changed_fraction"] = float(changed.mean())
    result["los_changed_reference_max_abs_clearance_m"] = (
        float(np.abs(reference["clearance_m"][changed]).max()) if changed.any() else 0.)
    return result


def write_report(output, report):
    output.mkdir(parents=True)
    (output/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    columns = ("sample_id", "band", "experiment", "profile_backend", "weights", "path_scales",
               "network_median_ms", "pipeline_median_ms", "pipeline_p95_ms", "pipeline_max_ms")
    with (output/"per_map.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: row[k] for k in columns} for row in report["cases"])
    lines = ["# 路径特征与端到端推理耗时", "",
             "单张 256×256 地图，从内存中的 DEM、Tx、频率开始，重新计算所有样本相关特征，",
             "包括归一化、CPU/GPU 传输、模型前向、输出拷回 CPU。每次调用均不读取特征缓存。",
             "磁盘读取、模型加载和一次性 CUDA 初始化在计时范围外。该边界用于本地可行性评估。", "",
             f"设备：{report['runtime']['hardware']}；网络 FP32、关闭 TF32；路径 {report['profile_dtype']}。",
             "新增结构使用 seed=42 的未训练权重。训练路径统计未准备时，仅在本工具中使用单位缩放，",
             "并完整执行缩放运算；这些输出不用于 RMSE 评价，也不会保存为训练归一化文件。", "",
             "表中 P95 汇总所选地图的重复调用；少量样本的结果不能证明全部测试地图满足时限。", "",
             "| 版本 | 路径计算 | 总耗时中位数/ms | 总耗时 P95/ms | 最大值/ms |",
             "|---|---|---:|---:|---:|"]
    summaries = []
    for name in report["experiments"]:
        for backend in ("numpy", "torch"):
            cases = [c for c in report["cases"] if c["experiment"] == name and c["profile_backend"] == backend]
            if not cases:
                continue
            values = np.array([v for c in cases for v in c["timing"]["raw_to_cpu"]["milliseconds"]])
            row = (name, backend, float(np.median(values)), float(np.percentile(values, 95)), float(values.max()))
            summaries.append(row)
            lines.append(f"| {name} | {backend} | {row[2]:.3f} | {row[3]:.3f} | {row[4]:.3f} |")
    changes = sum(p["difference"]["los_changed_pixels"] for p in report["profiles"])
    clearance = max(p["difference"]["clearance_m"]["max_abs"] for p in report["profiles"])
    fresnel = max(p["difference"]["fresnel"]["max_abs"] for p in report["profiles"])
    lines += ["", f"CPU/GPU 路径核对：LoS 不同像素合计 {changes}；最大净空误差 {clearance:.9g} m；",
              f"最大参考菲涅耳比误差 {fresnel:.9g}。核对使用 1 GHz 参考图，实际频段的换算纳入端到端计时。", "",
              "`metrics.json` 保存每次计时、硬件、输入身份、数值差异和代码摘要；",
              "`per_map.csv` 按样本列出耗时；`latency.png` 展示总耗时对比。", ""]
    (output/"README.md").write_text("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, max(3, len(summaries)*.45)))
    labels = [f"{r[0]} / {r[1]}" for r in summaries]
    ax.barh(labels, [r[2] for r in summaries], color=["#d28b45" if r[1] == "numpy" else "#3586b5" for r in summaries])
    ax.scatter([r[3] for r in summaries], labels, marker="|", color="black", label="P95")
    ax.axvline(500, color="red", linestyle="--", label="500 ms")
    ax.set_xlabel("Uncached input to CPU output (ms), batch size 1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/"latency.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--normalization-file", default="cache/frequency_train_normalization_v1.json")
    parser.add_argument("--checkpoint", help="optional trained baseline checkpoint; new variants remain untrained")
    parser.add_argument("--samples-file", default="experiments/diagnostic_samples.json")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS[:4]))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile-dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--cpu-repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if min(args.chunk_size, args.warmups, args.repeats, args.cpu_repeats, args.threads) < 1:
        parser.error("chunk size, threads and repetition counts must be positive")
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        parser.error("a visible CUDA device is required for CPU/GPU comparison")
    torch.cuda.set_device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    output = destination(args.output_dir, args.data_root)
    dataset = LunarInputDataset(args.data_root, "val", bands=("415",))
    normalization = FrozenNormalization.from_file(args.normalization_file)
    normalization.validate_dataset(dataset)
    selected = json.loads(Path(args.samples_file).read_text())
    rows = {r["sample_id"]: r for r in dataset.rows}
    if (not selected or any(s.get("sample_id") not in rows or s.get("band") not in BAND_FREQUENCIES_HZ for s in selected)
            or len({(s["sample_id"], s["band"]) for s in selected}) != len(selected)):
        parser.error("samples must select distinct sample/band pairs from val")
    models, configs, weights = {}, {}, {}
    for name in args.experiments:
        cfg = resolve_config(f"experiments/{name}/config.json", overrides={"device": args.device})
        model = build_model(cfg).to(args.device).eval()
        weights[name] = "untrained_seed42"
        if name == "baseline" and args.checkpoint:
            from training.frequency_checkpoint import load_inference
            model, trained_dataset, state = load_inference(args.checkpoint, data_root=args.data_root, device=args.device)
            cfg = resolve_config(overrides={**state["config"], "device": args.device, "amp": False})
            if cfg.path_features or cfg.experiment != "frequency_film":
                parser.error("--checkpoint must be the seven-channel frequency_film baseline")
            base = normalization.to_dict()
            base.pop("path_statistics", None)
            if trained_dataset.normalization.to_dict() != base:
                parser.error("baseline checkpoint normalization differs")
            weights[name] = "trained_baseline"
        models[name], configs[name] = model, cfg
    report = {"kind": "uncached_path_latency_feasibility", "runtime": runtime_info(args.device),
              "profile_dtype": args.profile_dtype, "chunk_size": args.chunk_size, "seed": 42,
              "experiments": args.experiments, "normalization_id": normalization.identity,
              "data_identity": dataset.input_identity, "samples": selected, "source": code_identity(),
              "checkpoint_sha256": sha256(args.checkpoint) if args.checkpoint else None,
              "profiles": [], "cases": [], "batch_size": 1, "sample_feature_cache": False,
              "warmups": args.warmups, "repeats": args.repeats, "cpu_repeats": args.cpu_repeats,
              "training_started": False, "accuracy_evaluated": False}
    geometry = {k: dataset.geometry_config[k] for k in ("spacing_m", "tx_agl_m", "rx_agl_m")}
    with full_precision(), torch.inference_mode():
        for selected_item in tqdm(selected, desc="Uncached latency", unit="map"):
            row = rows[selected_item["sample_id"]]
            dem = np.array(dataset.store.array("hm")[int(row["hm_row"])], dtype=np.float32)
            tx = int(row["tx_row"]), int(row["tx_col"])
            cpu_time, reference = measure(lambda: profile_features(dem, tx, 1e9, **geometry),
                                          "cpu", 1, args.cpu_repeats)
            def gpu_profile():
                tensor = torch.as_tensor(dem, dtype=getattr(torch, args.profile_dtype), device=args.device)
                return profile_features_torch(tensor, tx, 1e9, chunk_size=args.chunk_size, **geometry)
            gpu_time, actual = measure(gpu_profile, args.device, args.warmups, args.repeats)
            actual = {k: v.cpu().numpy() for k, v in actual.items()}
            report["profiles"].append({**selected_item, "tx": list(tx), "cpu": cpu_time,
                                       "gpu_input_transfer_and_profiles": gpu_time,
                                       "difference": difference(reference, actual)})
            for name in args.experiments:
                cfg = configs[name]
                unscaled = bool(cfg.path_features and "path_statistics" not in normalization.to_dict())
                for backend in (("numpy", "torch") if cfg.path_features else ("numpy",)):
                    options = {"profile_backend": backend, "profile_device": args.device,
                               "profile_dtype": args.profile_dtype, "profile_chunk_size": args.chunk_size,
                               "timing_only_unit_scales": unscaled}
                    torch.cuda.reset_peak_memory_stats(args.device)
                    timing, _ = benchmark_case(models[name], dem, tx, selected_item["band"], normalization, cfg,
                        device=args.device, warmups=args.warmups if backend == "torch" else 1,
                        repeats=args.repeats if backend == "torch" or not cfg.path_features else args.cpu_repeats,
                        prepare_options=options)
                    pipeline = timing["raw_to_cpu"]
                    report["cases"].append({**selected_item, "experiment": name, "profile_backend": backend,
                        "weights": weights[name], "path_scales": "timing_only_unit" if unscaled else "frozen_train",
                        "network_median_ms": timing["network"]["median_ms"], "pipeline_median_ms": pipeline["median_ms"],
                        "pipeline_p95_ms": pipeline["p95_ms"], "pipeline_max_ms": max(pipeline["milliseconds"]),
                        "process_peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
                        "config": cfg.to_dict(), "timing": timing})
                    tqdm.write(f"{row['sample_id']} {selected_item['band']} {name}/{backend}: "
                               f"median={pipeline['median_ms']:.2f} ms, P95={pipeline['p95_ms']:.2f} ms")
    dataset.store.validate_input_identity()
    write_report(output, report)
    print(f"Report: {output/'README.md'}")


if __name__ == "__main__":
    main()
