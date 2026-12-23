#!/usr/bin/env python3
"""Plot train vs val loss curves from a train_log.json.

Usage:
  python plot_train_log.py checkpoints_mamba2_cv/<run>/fold0/train_log.json
  python plot_train_log.py path/to/train_log.json --out curves.png --linear --show
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

# (split, metric key, label, color, linestyle)
LINES = [
    ("train", "pixel_loss", "train pixel", "tab:blue", "-"),
    ("train", "ttc_loss", "train TTC", "tab:orange", "-"),
    ("train", "latent_loss", "train latent", "tab:green", "-"),
    ("val", "pixel_loss", "val pixel", "tab:blue", "--"),
    ("val", "ttc_loss", "val TTC", "tab:orange", "--"),
    ("val", "latent_loss", "val latent", "tab:green", "--"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot train/val loss curves from a train_log.json")
    parser.add_argument("log", type=Path, help="Path to train_log.json")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output image (default: train_curves.png next to the log)",
    )
    parser.add_argument(
        "--linear",
        action="store_true",
        help="Linear y axis (default is log, since TTC is ~10x larger than pixel/latent)",
    )
    parser.add_argument("--show", action="store_true", help="Also open an interactive window")
    return parser.parse_args()


def series(epochs: list[dict], split: str, key: str) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for entry in epochs:
        value = (entry.get(split) or {}).get(key)
        if value is not None:
            xs.append(entry["epoch"])
            ys.append(value)
    return xs, ys


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    with args.log.open() as f:
        log = json.load(f)
    epochs = log.get("epochs", [])
    if not epochs:
        raise SystemExit(f"No epochs found in {args.log}")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for split, key, label, color, style in LINES:
        xs, ys = series(epochs, split, key)
        if xs:
            ax.plot(xs, ys, linestyle=style, color=color, marker="o", markersize=3, label=label)

    best = [e["epoch"] for e in epochs if e.get("best_val_pixel_ttc")]
    if best:
        ax.axvline(best[-1], color="gray", linestyle=":", linewidth=1, label=f"best (epoch {best[-1]})")

    if not args.linear:
        ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MAE")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9)

    run = args.log.parent
    ax.set_title(f"{run.parent.name}/{run.name}" if run.name.startswith("fold") else run.name, fontsize=10)
    fig.tight_layout()

    out = args.out or args.log.with_name("train_curves.png")
    fig.savefig(out, dpi=120)
    print(f"saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
