"""Compare completed error-analysis reports with explicit fairness checks."""
import argparse
import csv
import json
import math
from pathlib import Path


CONTROL_KEYS = ("epochs", "batch_size", "lr", "weight_decay", "seed", "loss", "optimizer", "scheduler", "amp", "amp_dtype")


def training_context(state, checkpoint):
    """Keep actual training population and completion separate from selected epoch."""
    result_file = Path(checkpoint).parent / "result.json"
    result = json.loads(result_file.read_text()) if result_file.exists() else {}
    batches = math.ceil(len(state["execution"]["train_rows"])/(state["config"]["batch_size"]//2))
    return {"training_data_identity": state["data_identity"]["train"],
            "base_normalization_statistics": state["normalization"]["statistics"],
            "training_rows": state["execution"]["train_rows"],
            "completed_training_epochs": result["total_consumed"]/batches if "total_consumed" in result else None,
            "training_stop_reason": result.get("stop_reason"),
            "optimizer_steps": result.get("global_step"),
            "skipped_batches": result["total_consumed"]-result["global_step"] if "total_consumed" in result else None}


def compare_reports(paths, output):
    reports = [json.loads((Path(p) / "metrics.json").read_text()) for p in paths]
    if not reports:
        raise ValueError("at least one completed report is required")
    if any(r.get("scope") != "full" for r in reports):
        raise ValueError("comparison requires full validation reports")
    ref = reports[0]
    rows = []
    for path, report in zip(paths, reports):
        if report["data_identity"] != ref["data_identity"]:
            raise ValueError("validation data identities differ; metrics cannot be paired")
        for key in ("training_data_identity", "training_rows", "base_normalization_statistics"):
            if key in ref and key in report and ref[key] != report[key]:
                raise ValueError(f"training population/normalization differs: {key}")
        changed = [key for key in CONTROL_KEYS if report["config"].get(key) != ref["config"].get(key)]
        completed = report.get("completed_training_epochs")
        if completed is None or completed < report["config"]["epochs"]:
            changed.append("training_incomplete_or_unrecorded")
        if report.get("skipped_batches"):
            changed.append("skipped_optimizer_updates")
        row = {"experiment": report["config"]["experiment"], "channels": len(report["config"]["features"]),
               "width": report["config"]["width"], "parameters": report["model"]["parameters"],
               "checkpoint_epoch": report["best_epoch"], "mean_rmse_db": report["equal_band_rmse_db"],
               "completed_training_epochs": completed, "training_stop_reason": report.get("training_stop_reason"),
               "delta_rmse_db": report["equal_band_rmse_db"]-ref["equal_band_rmse_db"],
               "changed_training_controls": ",".join(changed), "report": str(Path(path).resolve()),
               "training_commit": report["training_code_identity"].get("commit")}
        for band, label in (("415", "415"), ("58", "5775")):
            row[f"{label}_rmse_db"] = report["bands"][band]["total"]["rmse_db"]
            row[f"{label}_boundary_rmse_db"] = report["bands"][band]["groups"]["near_target_boundary"][1]["rmse_db"]
            row[f"{label}_narrow_clearance_rmse_db"] = report["bands"][band]["groups"]["fresnel_sampled"][1]["rmse_db"]
        rows.append(row)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 消融对比", "", "首项作为参考；ΔRMSE 为当前结果减参考结果，负值表示改善。", "",
             "| 实验 | 通道 | width | 参数量 | 最佳 epoch | 平均 RMSE | ΔRMSE | 训练设置差异 |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['experiment']} | {r['channels']} | {r['width']} | {r['parameters']} | {r['checkpoint_epoch']} | {r['mean_rmse_db']:.6f} | {r['delta_rmse_db']:+.6f} | {r['changed_training_controls'] or '一致'} |")
    lines += ["", "[详细指标 CSV](comparison.csv)", "", "还需结合训练曲线确认收敛程度，检查各次运行的代码差异。参数量、特征和宽度按实验设计变化。"]
    (output / "README.md").write_text("\n".join(lines)+"\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", required=True, help="evaluation directories, reference first")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    compare_reports(args.reports, args.output_dir)
    print(Path(args.output_dir) / "README.md")


if __name__ == "__main__":
    main()
