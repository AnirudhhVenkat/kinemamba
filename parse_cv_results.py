#!/usr/bin/env python3
"""Summarize k-fold CV results written by cross_validate.py.

cross_validate.py runs train_kinemamba.py once per fold with
--checkpoint-dir <checkpoint_dir> --run-name <run_prefix>/fold<k>, so the layout is:

  <checkpoint_dir>/<run_prefix>/fold<k>/
      train_log.json   {"args": {...}, "epochs": [{"epoch": i, "train": {...},
                        "val": {"pixel_loss", "ttc_loss", "pixel_ttc_loss", ...}, ...}]}
      best.pt

Each <run_prefix> is one configuration. For every fold we pick one epoch (by default
the one saved as best.pt, i.e. lowest val pixel_ttc_loss), then report mean +/- std
across folds of the validation pixel loss and TTC loss.

Usage:
  python parse_cv_results.py                          # checkpoints_mamba2_cv, best epoch
  python parse_cv_results.py --select last            # final epoch of each fold
  python parse_cv_results.py --per-fold

The summary table is always written to <checkpoint_dir>/cv_summary.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV_NAME = "cv_summary.csv"
FOLD_DIR_RE = re.compile(r"^fold(\d+)$")

# (column name, key inside each epoch's "val" dict)
METRICS = (
    ("val_pixel", "pixel_loss"),
    ("val_ttc", "ttc_loss"),
    ("val_pixel_ttc", "pixel_ttc_loss"),
)


def find_configs(checkpoint_dir: Path) -> dict[str, dict[int, Path]]:
    """Map run_prefix -> {fold index -> train_log.json}."""
    configs: dict[str, dict[int, Path]] = {}
    for log_path in sorted(checkpoint_dir.rglob("train_log.json")):
        m = FOLD_DIR_RE.match(log_path.parent.name)
        if not m:
            continue
        run_prefix = log_path.parent.parent.relative_to(checkpoint_dir).as_posix()
        configs.setdefault(run_prefix, {})[int(m.group(1))] = log_path
    return configs


def load_val_epochs(log_path: Path) -> tuple[dict, list[dict]]:
    with log_path.open() as f:
        payload = json.load(f)
    epochs = [e for e in payload.get("epochs", []) if "val" in e]
    return payload.get("args", {}), epochs


def select_epoch(epochs: list[dict], how: str) -> dict:
    if how == "last":
        return epochs[-1]
    # Same criterion as best.pt in train_kinemamba.py (strict <, so earliest tie wins).
    return min(epochs, key=lambda e: e["val"]["pixel_ttc_loss"])


def mean_std(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def describe_args(train_args: dict) -> str:
    """Short summary of the hyperparameters that usually differ between configs."""
    keys = ("pixel_mask_gain", "loss_a", "loss_b", "loss_c", "batch_size", "d_state", "n_layers", "expand", "lr")
    return " ".join(f"{k}={train_args[k]}" for k in keys if k in train_args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints_mamba2_cv")
    parser.add_argument(
        "--select",
        choices=("best", "last"),
        default="best",
        help="Per-fold epoch: 'best' = min val pixel_ttc_loss (best.pt), 'last' = final logged epoch",
    )
    parser.add_argument("--per-fold", action="store_true", help="Also print each fold's selected metrics")
    args = parser.parse_args()

    configs = find_configs(args.checkpoint_dir)
    if not configs:
        raise SystemExit(f"No <run>/fold<k>/train_log.json files found under {args.checkpoint_dir}")

    rows = []
    for run_prefix, fold_logs in sorted(configs.items()):
        picked: dict[int, dict] = {}
        train_args: dict = {}
        warnings = []
        for k, log_path in sorted(fold_logs.items()):
            fold_args, epochs = load_val_epochs(log_path)
            train_args = train_args or fold_args
            if not epochs:
                warnings.append(f"fold{k} has no validated epochs")
                continue
            n_epochs = fold_args.get("epochs")
            if n_epochs is not None and epochs[-1]["epoch"] < n_epochs:
                warnings.append(f"fold{k} stopped at epoch {epochs[-1]['epoch']}/{n_epochs}")
            picked[k] = select_epoch(epochs, args.select)

        for w in warnings:
            print(f"[warn] {run_prefix}: {w}")
        if not picked:
            continue

        row = {"run": run_prefix}
        for col, key in METRICS:
            mean, std = mean_std([e["val"][key] for e in picked.values()])
            row[col] = f"{mean:.4f} ± {std:.4f}"
        row["args"] = describe_args(train_args)
        rows.append(row)

        if args.per_fold:
            print(f"\n{run_prefix}  ({row['args']})")
            for k, e in picked.items():
                v = e["val"]
                print(
                    f"  fold{k}  epoch {e['epoch']:>3}  val_pixel={v['pixel_loss']:.4f}  "
                    f"val_ttc={v['ttc_loss']:.4f}  val_pixel_ttc={v['pixel_ttc_loss']:.4f}"
                )

    if not rows:
        raise SystemExit("No folds with validated epochs; nothing to write.")

    print(f"\nCV summary (per-fold epoch = {args.select}; mean ± sample std across folds)\n")
    run_w = max(len("run"), *(len(r["run"]) for r in rows))
    header = f"{'run':<{run_w}}  {'val_pixel':>15}  {'val_ttc':>15}  {'val_pixel_ttc':>15}  args"
    print(header)
    print("-" * len(header))
    for row in rows:
        cells = "  ".join(row[c].rjust(15) for c, _ in METRICS)
        print(f"{row['run']:<{run_w}}  {cells}  {row['args']}")
    csv_path = args.checkpoint_dir / CSV_NAME
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {csv_path}")


if __name__ == "__main__":
    main()
