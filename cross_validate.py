#!/usr/bin/env python3
"""Run k-fold CV by calling train_kinemamba.py once per fold.

Typical usage:
  python src/make_cv_folds.py --n-folds 5 --seed 0
  python cross_validate.py --epochs 5 --pixel-mask-gain 0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Mirrors train_kinemamba.py's parse_args(). Each fold is handed --data-dir, --fold-file,
# --checkpoint-dir and --run-name by this script, and its own --fold-index, so those are
# not listed here. --resume and --log-path are omitted because a single path can't be
# shared by every fold. Keep this list in sync when adding flags to train_kinemamba.py.
#
# Defaults are documented in the help text but not set: only the flags you actually pass
# are forwarded (and used in the run name); train_kinemamba.py applies its own defaults.
TRAIN_FLAGS: list[tuple[str, dict]] = [
    ("--encoder-checkpoint", dict(type=Path, help="Optional warm-start for encoder CNN weights (default: None)")),
    ("--out-h", dict(type=int, help="(default: 48)")),
    ("--out-w", dict(type=int, help="(default: 320)")),
    ("--interp-mode", dict(choices=["bilinear", "bicubic", "nearest", "area"], help="(default: bicubic)")),
    ("--batch-size", dict(type=int, help="Episodes per batch (default: 2)")),
    ("--epochs", dict(type=int, help="(default: 20)")),
    ("--lr", dict(type=float, help="(default: 1e-4)")),
    ("--grad-clip", dict(type=float, help="(default: 1.0)")),
    ("--mamba-dim", dict(type=int, help="Mamba hidden dim (default: 1024)")),
    ("--loss-a", dict(type=float, help="Coefficient on latent loss (default: 1.0)")),
    ("--loss-b", dict(type=float, help="Coefficient on pixel loss (default: 1.0)")),
    ("--loss-c", dict(type=float, help="Coefficient on TTC loss (default: 1.0)")),
    ("--pixel-mask-gain", dict(type=float, help="Pixel loss weight 1 + gain*vehicle_mask; 0 disables (default: 20.0)")),
    ("--mask-w-blue", dict(type=float, help="Mask weight for traffic (default: 1.0)")),
    ("--mask-w-green", dict(type=float, help="Mask weight for ego (default: 0.6)")),
    ("--mask-sigma-global-ratio", dict(type=float, help="(default: 0.20)")),
    ("--mask-sigma-ego-scale", dict(type=float, help="(default: 0.50)")),
    ("--mask-sigma-min-px", dict(type=float, help="(default: 2.0)")),
    ("--ttc-hidden-dim", dict(type=int, help="Hidden dim for TTCPredictor MLP (default: 256)")),
    ("--weight-decay", dict(type=float, help="(default: 0.01)")),
    ("--num-workers", dict(type=int, help="(default: 4)")),
    ("--max-episodes", dict(type=int, help="(default: None)")),
    ("--max-steps", dict(type=int, help="(default: None)")),
    ("--n-layers", dict(type=int, help="(default: 4)")),
    ("--d-state", dict(type=int, help="(default: 128)")),
    ("--expand", dict(type=int, help="(default: 2)")),
    ("--headdim", dict(type=int, help="(default: 64)")),
    ("--num-actions", dict(type=int, help="Discrete action count (default: 5)")),
    ("--action-embed-dim", dict(type=int, help="Action embedding dim (default: 32)")),
    ("--device", dict(help="(default: cuda if available, else cpu)")),
    ("--val-every", dict(type=int, help="(default: 1)")),
    ("--log-every", dict(type=int, help="(default: 10)")),
    ("--depths", dict(type=int, nargs="+", help="(default: 2 2 2 2)")),
    ("--channels", dict(type=int, nargs="+", help="(default: 128 192 256 256)")),
    ("--attn-depths", dict(type=int, nargs="+", help="(default: 0 0 0 0)")),
    ("--decoder-skips", dict(action="store_true", help="(default: off)")),
]

# Defaults from train_kinemamba.py for the flags that always appear in the run name.
NAME_DEFAULTS = {"loss_a": 1.0, "loss_b": 1.0, "loss_c": 1.0, "pixel_mask_gain": 20.0}


def _dest(flag: str) -> str:
    return flag.lstrip("-").replace("-", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="K-fold CV wrapper around train_kinemamba.py")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset_episodes")
    parser.add_argument(
        "--fold-file",
        type=Path,
        default=None,
        help="Folds JSON (default: <data-dir>/cv_folds.json)",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="*",
        default=None,
        help="Fold indices to run (default: all folds in the JSON)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT / "checkpoints_mamba2_cv",
        help="Parent dir; each fold writes under <run-name>/fold{k}/",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Prefix for fold run dirs (default: built from the training flags you pass)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print train commands without running them",
    )

    train_group = parser.add_argument_group(
        "training flags",
        "Forwarded to train_kinemamba.py only when given; otherwise its defaults apply.",
    )
    for flag, kwargs in TRAIN_FLAGS:
        train_group.add_argument(flag, default=argparse.SUPPRESS, **kwargs)

    args = parser.parse_args()
    # Only explicitly passed training flags are present (default=SUPPRESS), in TRAIN_FLAGS order.
    args.train_flags = [(flag, getattr(args, _dest(flag))) for flag, _ in TRAIN_FLAGS if hasattr(args, _dest(flag))]
    return args


def _format_param(value: float) -> str:
    text = f"{value:g}" if float(value).is_integer() else f"{value:.4g}"
    return text.replace(".", "p").replace("-", "m")


def _format_value(value) -> str:
    if isinstance(value, list):
        return "-".join(_format_value(v) for v in value)
    if isinstance(value, (int, float)):
        return _format_param(value)
    return "".join(ch if ch.isalnum() else "-" for ch in str(value)).strip("-")


def train_flags_to_argv(train_flags: list[tuple[str, object]]) -> list[str]:
    argv: list[str] = []
    for flag, value in train_flags:
        argv.append(flag)
        if isinstance(value, bool):
            continue
        if isinstance(value, list):
            argv.extend(str(v) for v in value)
        else:
            argv.append(str(value))
    return argv


def default_run_prefix(train_flags: list[tuple[str, object]]) -> str:
    """a{a}_b{b}_c{c}[_m{gain}] plus every other training flag you passed.

    e.g. --pixel-mask-gain 40 --batch-size 1 --d-state 512 --n-layers 9
      -> a1_b1_c1_m40_batchsize1_nlayers9_dstate512
    """
    values = {_dest(flag): value for flag, value in train_flags}
    get = lambda key: float(values.get(key, NAME_DEFAULTS[key]))  # noqa: E731

    name = f"a{_format_param(get('loss_a'))}_b{_format_param(get('loss_b'))}_c{_format_param(get('loss_c'))}"
    if get("pixel_mask_gain") > 0.0:
        name += f"_m{_format_param(get('pixel_mask_gain'))}"

    for flag, value in train_flags:
        if _dest(flag) in NAME_DEFAULTS:
            continue
        if isinstance(value, bool):
            name += f"_{flag.lstrip('-').replace('-', '')}"
            continue
        name += f"_{flag.lstrip('-').replace('-', '')}{_format_value(value)}"
    return name


def main() -> None:
    args = parse_args()
    fold_file = args.fold_file or (args.data_dir / "cv_folds.json")
    if not fold_file.is_file():
        raise FileNotFoundError(
            f"Missing {fold_file}. Run: python src/make_cv_folds.py --data-dir {args.data_dir}"
        )

    with fold_file.open() as f:
        payload = json.load(f)
    n_folds = int(payload["n_folds"])
    fold_indices = args.folds if args.folds is not None else list(range(n_folds))
    run_prefix = args.run_name or default_run_prefix(args.train_flags)
    train_argv = train_flags_to_argv(args.train_flags)

    print(f"fold_file={fold_file}  folds={fold_indices}  checkpoint_dir={args.checkpoint_dir}")
    print(f"forwarded train args: {train_argv}")

    for k in fold_indices:
        run_name = f"{run_prefix}/fold{k}"
        cmd = [
            sys.executable,
            str(ROOT / "train_kinemamba.py"),
            "--data-dir",
            str(args.data_dir),
            "--fold-file",
            str(fold_file),
            "--fold-index",
            str(k),
            "--checkpoint-dir",
            str(args.checkpoint_dir),
            "--run-name",
            run_name,
            *train_argv,
        ]
        print(f"\n=== fold {k}/{n_folds - 1} -> {run_name} ===")
        print(" ".join(cmd))
        if args.dry_run:
            continue
        subprocess.run(cmd, check=True)

    print("\nCV complete." if not args.dry_run else "\nDry run complete.")


if __name__ == "__main__":
    main()
