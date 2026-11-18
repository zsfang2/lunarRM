"""Small, readable per-validation logs without opening a large checkpoint."""
import csv
from pathlib import Path
import os


def record_validation(output, *, epoch, consumed, learning_rate, train_mse, validation):
    path = Path(output) / "metrics.csv"
    row = {"epoch": epoch, "consumed_batches": consumed, "lr_next_epoch": learning_rate,
           "train_batch_mean_mse_db2": train_mse, "scope": validation["scope"],
           "mean_rmse_db": validation["equal_band_rmse_db"]}
    for band, label in (("415", "415"), ("58", "5775")):
        for metric in ("rmse_db", "mae_db"):
            row[f"{label}_{metric}"] = validation["bands"][band][metric]
    # Upsert by consumed cursor so pending-finalization recovery is idempotent.
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    rows = [r for r in rows if int(r["consumed_batches"]) != consumed] + [row]
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: int(r["consumed_batches"])))
    os.replace(temporary, path)


def plot_curve(run_dir, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = Path(run_dir) / "metrics.csv"
    if not path.exists():
        return
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for key, label in (("mean_rmse_db", "Mean"), ("415_rmse_db", "415 MHz"), ("5775_rmse_db", "5775 MHz")):
        points = [(float(r["epoch"]), float(r[key])) for r in rows if r[key]]
        if points:
            x, y = zip(*points)
            axes[0].plot(x, y, label=label)
    points = [(float(r["epoch"]), float(r["train_batch_mean_mse_db2"])) for r in rows if r["train_batch_mean_mse_db2"]]
    if points:
        x, y = zip(*points)
        axes[1].plot(x, y)
    axes[0].set(xlabel="Epoch", ylabel="Validation RMSE (dB)")
    axes[1].set(xlabel="Epoch", ylabel="Mean training batch MSE (dB²)")
    axes[0].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(output, dpi=150)
    plt.close(fig)
