"""Plot Model L (Nepali) training/validation loss curves from the CSV logged
throughout training (train/train.py's CsvLogger) -- turns raw log rows into
the "training logs and loss curves" figure the report needs, without needing
an external dashboard (W&B etc. are explicitly not graded per the assignment).

Usage:
    python nepali/eval/plot_loss_curve.py \
        --log-path nepali/train/logs/train_log.csv \
        --out report/phase2/nepali/loss_curve.png
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_log(log_path: str) -> dict:
    """Returns {'train': (steps, losses), 'val': (steps, losses)}."""
    rows = {"train": ([], []), "val": ([], [])}
    with open(log_path, newline="") as f:
        for row in csv.DictReader(f):
            split = row["split"]
            if split not in rows:
                continue
            rows[split][0].append(int(row["step"]))
            rows[split][1].append(float(row["loss"]))
    return rows


def plot_loss_curve(rows: dict, out_path: str, title: str = "Model L (Nepali) pretraining loss") -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(*rows["train"], label="train loss", alpha=0.5, linewidth=0.8)
    ax.plot(*rows["val"], label="val loss", linewidth=1.5, marker="o", markersize=3)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss (nats)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="Model L (Nepali) pretraining loss")
    args = parser.parse_args()

    rows = load_log(args.log_path)
    print(f"{len(rows['train'][0])} train rows, {len(rows['val'][0])} val rows")
    plot_loss_curve(rows, args.out, title=args.title)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
