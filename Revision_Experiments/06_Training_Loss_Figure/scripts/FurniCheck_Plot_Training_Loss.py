"""Reproduce the four learning-curve panels from saved FurniCheck logs.

No training, inference, smoothing, extrapolation, or hard-coded loss values.
Requires numpy, pandas, matplotlib.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
import numpy as np

SEEDS = [42, 43, 44]
COLORS = {"M3": "#6B668B", "M4": "#A84962", "M6": "#6B668B", "M7": "#A84962"}

def aggregate_common_epochs(frame, run_keys, columns, model, expected_runs):
    """Use only the common complete epoch range; sample SD (ddof=1)."""
    if frame[run_keys + ["epoch"]].duplicated().any():
        raise ValueError(f"{model}: duplicate run/epoch records.")
    run_count = len(frame[run_keys].drop_duplicates())
    if run_count != expected_runs:
        raise ValueError(f"{model}: expected {expected_runs} runs, got {run_count}.")
    per_run = frame.groupby(run_keys)["epoch"].apply(lambda x: set(x.astype(int)))
    common = set.intersection(*per_run.tolist())
    common_max = 0
    while common_max + 1 in common:
        common_max += 1
    if not common_max:
        raise ValueError(f"{model}: no common epochs.")
    selected = frame[frame["epoch"].between(1, common_max)].copy()
    records = []
    for source, metric in columns.items():
        if not np.isfinite(selected[source].astype(float)).all():
            raise ValueError(f"{model}: invalid values in {source}.")
        summary = selected.groupby("epoch")[source].agg(["mean", "std", "count"])
        if not (summary["count"] == expected_runs).all():
            raise ValueError(f"{model}: incomplete runs.")
        for epoch, row in summary.iterrows():
            records.append({
                "model": model, "epoch": int(epoch), "metric": metric,
                "mean": row["mean"], "sample_sd": row["std"],
                "n_runs": int(row["count"])
            })
    print(f"{model}: {run_count} runs, common epochs 1–{common_max}")
    return pd.DataFrame(records)

def collect(root):
    path = root / "06_Training_Loss_Figure" / "results" / "student_loss_history.csv"
    frozen = pd.read_csv(path)
    data = []
    for model in ("M3", "M4"):
        subset = frozen[frozen["method"].eq(model) & frozen["seed"].isin(SEEDS)].copy()
        if model == "M4":
            subset = subset[subset["T"].eq(1) & np.isclose(subset["alpha"], 0.3)]
        data.append(aggregate_common_epochs(
            subset, ["seed", "fold"], {"train_bce": "Training BCE", "val_loss": "Validation BCE"},
            model, expected_runs=15))
    histories = root / "03_MobileNetV3_Full_FineTuning" / "results" / "01_training" / "histories"
    for model, kind in (("M6", "noKD"), ("M7", "KD")):
        runs = []
        for seed in SEEDS:
            frame = pd.read_csv(histories / f"early_Full_{kind}_seed{seed}.csv")
            frame["seed"] = seed
            runs.append(frame)
        # Logs contain validation BCE and training objective, not the same
        # hard-label training BCE. Do not label the objective as BCE.
        data.append(aggregate_common_epochs(
            pd.concat(runs, ignore_index=True), ["seed"], {"val_bce": "Validation BCE"},
            model, expected_runs=3))
    return pd.concat(data, ignore_index=True)

def plot(data, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42
    })
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.8), sharey=True, facecolor="white")
    fig.subplots_adjust(left=.11, right=.97, bottom=.105, top=.84, wspace=.19, hspace=.40)
    names = [
        ("M3", "Frozen, no KD (15 runs)"),
        ("M4", "Frozen, KD (15 runs)"),
        ("M6", "Full fine-tuning, no KD (3 runs)"),
        ("M7", "Full fine-tuning, KD (3 runs)")
    ]
    # Same axis scale throughout; no interpolation or data fabrication.
    lower = max(0, np.floor((data["mean"] - data["sample_sd"]).min() * 20) / 20)
    upper = np.ceil((data["mean"] + data["sample_sd"]).max() * 20) / 20
    for ax, (model, label) in zip(axes.flat, names):
        sub = data[data.model.eq(model)]
        color = COLORS[model]
        for metric, linestyle, marker in [("Training BCE", "-", "o"), ("Validation BCE", "--", "s")]:
            stat = sub[sub.metric.eq(metric)]
            if stat.empty:
                continue
            x = stat["epoch"].to_numpy(float)
            y = stat["mean"].to_numpy(float)
            sd = stat["sample_sd"].to_numpy(float)
            ax.fill_between(x, y-sd, y+sd, color=color, alpha=.14, linewidth=0)
            ax.plot(x, y, linestyle=linestyle, marker=marker, markersize=3.9,
                    color=color, linewidth=1.8, markerfacecolor="white", markeredgewidth=.9)
        ax.set_title(f"{model}: {label}", pad=9)
        max_ep = int(sub.epoch.max())
        ticks = list(range(1, max_ep+1, 2))
        if ticks[-1] != max_ep:
            ticks.append(max_ep)
        ax.set_xticks(ticks)
        ax.set_xlim(.7, max_ep+.3)
        ax.set_ylim(lower, upper)
        ax.grid(axis="y", color="#D9D9D9", linewidth=.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("BCE loss")
    fig.legend(handles=[
        Line2D([0],[0],color="#353535",linestyle="-",marker="o",markerfacecolor="white",label="Training BCE"),
        Line2D([0],[0],color="#353535",linestyle="--",marker="s",markerfacecolor="white",label="Validation BCE"),
        Patch(facecolor="#999999",alpha=.20,label="Mean ± 1 sample SD")
    ], loc="upper center", bbox_to_anchor=(.54,.97), ncol=3, frameon=False, fontsize=11)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / "Figure_04_Training_Loss_Matplotlib"
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    data.to_csv(output / "Figure_04_Training_Loss_Mean_SD.csv", index=False)
    print("Saved:", stem.with_suffix(".png"))
    print("Saved:", stem.with_suffix(".pdf"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(r"D:\FurniCheck_Revision_Experiments_Final"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    plot(collect(args.root), args.output or args.root / "Figures")
