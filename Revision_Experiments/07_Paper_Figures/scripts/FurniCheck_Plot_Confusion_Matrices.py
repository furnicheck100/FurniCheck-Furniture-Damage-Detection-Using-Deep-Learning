"""Reproduce Figure 3 from the archived FurniCheck test predictions.

Usage:
    python FurniCheck_Plot_Confusion_Matrices.py --root "D:\\FurniCheck_Revision_Experiments_Final"

No training or inference. No confusion-matrix counts are hard-coded.
The script uses the original 222 test images, and seed 42 where applicable.
Requires: numpy, pandas, matplotlib.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


def read_predictions(root):
    """Read the three saved prediction tables; ensure identical test IDs/labels."""
    old = pd.read_csv(
        root / "05_Additional_60_Image_Test" / "results"
        / "historical_test_predictions.csv"
    )
    full = pd.read_csv(
        root / "03_MobileNetV3_Full_FineTuning" / "results" / "02_test"
        / "test_predictions.csv"
    )
    small = pd.read_csv(
        root / "04_DINOv2_Small" / "results" / "02_test"
        / "test_predictions.csv"
    )
    tables = []
    for frame in (old, full, small):
        if len(frame) != 222 or frame["image_id"].nunique() != 222:
            raise ValueError("Expected 222 unique reserved-test images in each CSV.")
        frame = frame.set_index("image_id").sort_index()
        if set(frame["label"]) != {0, 1}:
            raise ValueError("Expected binary labels 0=Good, 1=Damaged.")
        tables.append(frame)
    old, full, small = tables
    for frame in (full, small):
        if not old.index.equals(frame.index) or not np.array_equal(
            old["label"].to_numpy(), frame["label"].to_numpy()
        ):
            raise ValueError("Prediction CSVs disagree on test-image identities or labels.")
    return old, full, small


def binary_predictions(values, threshold):
    values = pd.to_numeric(values, errors="raise").to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite prediction values.")
    return (values >= threshold).astype(int)


def confusion_counts(y_true, y_pred, n_predicted):
    """Rows are actual labels; columns are predicted labels."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if len(y_true) != len(y_pred) or len(y_true) != 222:
        raise ValueError("Unexpected prediction length.")
    if not np.isin(y_true, [0, 1]).all() or not np.isin(
        y_pred, np.arange(n_predicted)
    ).all():
        raise ValueError("Unexpected class ID.")
    cm = np.zeros((2, n_predicted), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def build_matrices(old, full, small):
    names = [
        "M0: DINOv2-Base",
        "M1: DINOv2 + CLIP",
        "M2: Adaptive fusion",
        "M3: Frozen, no KD",
        "M4: Frozen, KD",
        "M5: M4 + referral",
        "M6: Full, no KD",
        "M7: Full, KD",
        "M8: DINOv2-Small",
    ]
    matrices = [
        confusion_counts(old["label"], binary_predictions(old[f"prob_M{i}"], .5), 2)
        for i in range(5)
    ]
    # M5 is an existing decision policy, not a separately trained classifier.
    mapping = {
        "Good": 0,
        "Damaged": 1,
        "Uncertain - Manual Review Required": 2,
    }
    referral = old["decision_M5"].map(mapping)
    if referral.isna().any():
        raise ValueError("Unexpected M5 decision in the saved CSV.")
    matrices.append(confusion_counts(old["label"], referral, 3))
    # A logit threshold of zero is equivalent to sigmoid probability >= 0.50.
    for col in ("Full_noKD_seed42_logit", "Full_KD_seed42_logit"):
        matrices.append(
            confusion_counts(full["label"], binary_predictions(full[col], 0.0), 2)
        )
    matrices.append(
        confusion_counts(small["label"], binary_predictions(small["small_logit"], 0.0), 2)
    )
    # All panels must share the same actual-class totals.
    expected = np.bincount(old["label"].to_numpy(), minlength=2)
    for name, cm in zip(names, matrices):
        if not np.array_equal(cm.sum(axis=1), expected):
            raise ValueError(f"Class totals mismatch in {name}.")
        print(name)
        print(cm)
    return names, matrices


def plot_matrices(names, matrices, output_dir):
    # Conventional Matplotlib confusion-matrix style, with a single count
    # scale for all nine panels to allow direct comparison.
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(10.0, 7.9), facecolor="white")
    gs = fig.add_gridspec(
        3, 4, width_ratios=[1, 1, 1, .06],
        left=.12, right=.94, bottom=.12, top=.94,
        wspace=.35, hspace=.52
    )
    max_count = max(int(cm.sum(axis=1).max()) for cm in matrices)
    norm = Normalize(vmin=0, vmax=max_count)
    for i, (name, cm) in enumerate(zip(names, matrices)):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        im = ax.imshow(cm, cmap="Blues", norm=norm, interpolation="nearest",
                       aspect="auto")
        ax.set_title(name, pad=9, fontweight="normal")
        xlabels = ["Good", "Damaged"] + (["Review"] if cm.shape[1] == 3 else [])
        ax.set_xticks(np.arange(cm.shape[1]), labels=xlabels)
        ax.set_yticks([0, 1], labels=["Good", "Damaged"] if i % 3 == 0 else ["", ""])
        ax.tick_params(length=0, pad=4)
        for row, col in np.ndindex(cm.shape):
            value = cm[row, col]
            # Choose text contrast based on the actual plotted color.
            red, green, blue, _ = im.cmap(im.norm(value))
            lightness = .2126 * red + .7152 * green + .0722 * blue
            ax.text(col, row, f"{value:d}", ha="center", va="center",
                    fontsize=15, color="white" if lightness < .48 else "#111111")
        # Fine white lines clarify the discrete count cells.
        ax.set_xticks(np.arange(-.5, cm.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-.5, cm.shape[0], 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_subplot(gs[:, 3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Number of images", fontsize=10)
    cb.set_ticks([0, 25, 50, 75, 100])
    cb.outline.set_visible(False)
    fig.supxlabel("Predicted label", y=.045, fontsize=12)
    fig.supylabel("Actual label", x=.024, fontsize=12)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "Figure_03_Confusion_Matrices_Matplotlib"
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved: {stem}.png")
    print(f"Saved: {stem}.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path(r"D:\FurniCheck_Revision_Experiments_Final"),
                        help="Extracted revision experiments folder.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Destination folder (default: root/Figures).")
    args = parser.parse_args()
    old, full, small = read_predictions(args.root)
    names, matrices = build_matrices(old, full, small)
    plot_matrices(names, matrices, args.output or args.root / "Figures")


if __name__ == "__main__":
    main()
