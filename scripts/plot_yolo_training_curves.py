import argparse
import csv
import os
from pathlib import Path
import tempfile


def load_results(path: Path) -> dict[str, list[float]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No training rows found in {path}")
    return {
        key: [float(row[key]) for row in rows]
        for key in rows[0]
    }


def save_figure(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = load_results(args.results_csv)
    output_dir = args.output_dir or args.results_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = results["epoch"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, loss_name, title in zip(
        axes,
        ("box_loss", "cls_loss", "dfl_loss"),
        ("Box Loss", "Classification Loss", "Distribution Focal Loss"),
    ):
        ax.plot(epochs, results[f"train/{loss_name}"], label="Train", linewidth=2)
        ax.plot(epochs, results[f"val/{loss_name}"], label="Validation", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.25)
        ax.legend()
    save_figure(fig, output_dir / "loss_curves.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, results["metrics/precision(B)"], label="Precision", linewidth=2)
    axes[0].plot(epochs, results["metrics/recall(B)"], label="Recall", linewidth=2)
    axes[0].set_title("Validation Precision and Recall")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1)
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, results["metrics/mAP50(B)"], label="mAP@50", linewidth=2)
    axes[1].plot(epochs, results["metrics/mAP50-95(B)"], label="mAP@50-95", linewidth=2)
    axes[1].set_title("Validation Mean Average Precision")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    save_figure(fig, output_dir / "validation_metrics.png")
    plt.close(fig)

    best_index = max(range(len(epochs)), key=lambda index: results["metrics/mAP50-95(B)"][index])
    print(
        "Best epoch: "
        f"{int(epochs[best_index])} | "
        f"precision={results['metrics/precision(B)'][best_index]:.4f} | "
        f"recall={results['metrics/recall(B)'][best_index]:.4f} | "
        f"mAP50={results['metrics/mAP50(B)'][best_index]:.4f} | "
        f"mAP50-95={results['metrics/mAP50-95(B)'][best_index]:.4f}"
    )


if __name__ == "__main__":
    main()
