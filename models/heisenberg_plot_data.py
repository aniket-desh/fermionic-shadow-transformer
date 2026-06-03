"""Plot 2D Heisenberg correlation functions and RMSE, matching paper Fig. 3 style.

Generates:
  (b) Side-by-side true vs predicted correlation matrices
  (c) RMSE strip plot across Hamiltonians

Supports multiple prediction sources: shadow tomography (always available from
data), and optionally model / kernel predictions if evaluation has been run.
"""

import argparse
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from constants import DATA_DIR
from src.data.utils import ints_to_bits_and_recipes
from src.properties.correlation import compute_correlation_matrix_from_shadow

# ── Style ────────────────────────────────────────────────────────────────────
font_family = "Times"
fs_title = 20
fs_label = 18
fs_small = 14

sns.set_style("ticks")
mpl.rcParams["font.family"] = font_family
mpl.rcParams["mathtext.fontset"] = "stix"
fig_height = 6


# ── (b) Correlation heatmap ─────────────────────────────────────────────────


def _make_subplot_correlation(
    ax, data, tick_locs, tick_marks, show_y, label, cmap="RdBu"
):
    im = ax.imshow(data, cmap=plt.get_cmap(cmap), vmin=-1, vmax=1)
    ax.xaxis.tick_top()
    ax.yaxis.tick_left()
    ax.xaxis.set_ticks(tick_locs, tick_marks, fontsize=fs_small)
    if show_y:
        ax.yaxis.set_ticks(tick_locs, tick_marks, fontsize=fs_small)
    else:
        ax.yaxis.set_ticks([], [])
    ax.set_xlabel(label, fontsize=fs_label, labelpad=10)
    for _, s in ax.spines.items():
        s.set_color("white")
    return im


def plot_correlation(
    cm_true,
    cm_pred,
    rows,
    cols,
    pred_label="Shadow Prediction",
    figsize=None,
    save_as=None,
    cmap="RdBu",
    tick_multiples=1,
):
    if figsize is None:
        figsize = (fig_height * 2 + 1, fig_height)
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    n = rows * cols
    tick_locs = np.arange(tick_multiples - 1, n, tick_multiples)
    tick_marks = tick_locs + 1

    im = _make_subplot_correlation(
        axes[0], cm_true, tick_locs, tick_marks, True, "True Correlation Function", cmap
    )
    _make_subplot_correlation(
        axes[1], cm_pred, tick_locs, tick_marks, False, pred_label, cmap
    )

    plt.subplots_adjust(wspace=0.05, hspace=0.02)

    bar = fig.colorbar(im, pad=0.01, shrink=0.85, ax=axes.ravel().tolist())
    bar.set_label(r"$C_{ij}$", fontsize=fs_label, rotation=0, labelpad=20)
    bar.ax.tick_params(labelsize=fs_small)
    for _, s in bar.ax.spines.items():
        s.set_color("white")

    if save_as is not None:
        os.makedirs(os.path.dirname(save_as), exist_ok=True)
        plt.savefig(save_as, bbox_inches="tight", pad_inches=0.1, dpi=200)
        print(f"saved {save_as}")
        plt.close(fig)
    return fig


# ── (c) RMSE strip plot ─────────────────────────────────────────────────────


def compute_rmse_distribution(data_dir, rows, cols, pred_correlations, model_name):
    """Compute per-site-pair RMSE across Hamiltonians and return a DataFrame."""
    n = rows * cols
    ids = sorted(pred_correlations.keys())
    errors = np.zeros((n, n))

    for hid in ids:
        cmat_true = np.load(os.path.join(data_dir, f"correlation_matrix_id{hid}.npy"))
        cmat_pred = pred_correlations[hid]
        errors += (cmat_pred - cmat_true) ** 2

    rmses = np.sqrt(errors / len(ids))
    np.fill_diagonal(rmses, np.nan)
    rmses_flat = rmses.reshape(-1)

    return pd.DataFrame(
        {
            "rmse": rmses_flat,
            "system_size": f"{rows}x{cols}",
            "Model": model_name,
        }
    )


def make_stripplot(df, figsize=(4, 6), save_as=None):
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    xmax = df.rmse.max()

    sns.stripplot(
        x="rmse",
        y="system_size",
        hue="Model",
        data=df,
        alpha=0.5,
        size=2,
        dodge=True,
        ax=ax,
    )
    ax.set_ylabel(None)
    ax.set_xlabel("RMSE", fontsize=fs_label)
    ax.set_xlim(-0.01, xmax + 0.05)
    ax.tick_params(labelsize=fs_small)

    for _, s in ax.spines.items():
        s.set_linewidth(1)
        s.set_color("black")

    ax.legend(
        fontsize=fs_small,
        handletextpad=0.1,
        labelspacing=0.1,
        framealpha=0.0,
        handlelength=0.9,
        fancybox=False,
        columnspacing=1,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.1),
    )

    if save_as is not None:
        os.makedirs(os.path.dirname(save_as), exist_ok=True)
        plt.savefig(save_as, bbox_inches="tight", pad_inches=0.01, dpi=200)
        print(f"saved {save_as}")
        plt.close(fig)
    return fig


# ── Helpers ──────────────────────────────────────────────────────────────────


def shadow_predicted_correlations(data_dir, ids, k=1):
    """Compute correlation matrices from saved shadow data."""
    preds = {}
    for hid in ids:
        samples = np.load(os.path.join(data_dir, f"data_id{hid}.npy"))
        bits, recipes = ints_to_bits_and_recipes(samples)
        preds[hid] = compute_correlation_matrix_from_shadow(bits, recipes, k=k)
    return preds


def load_precomputed_correlations(props_dir, ids, pattern):
    """Load pre-computed predicted correlation matrices (model or kernel)."""
    preds = {}
    for hid in ids:
        fp = os.path.join(props_dir, pattern.format(idx=hid))
        if os.path.exists(fp):
            preds[hid] = np.load(fp)
    return preds


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Plot Heisenberg correlation heatmaps and RMSE (paper Fig. 3 style)"
    )
    parser.add_argument("--rows", default=2, type=int)
    parser.add_argument("--cols", default=2, type=int)
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument(
        "--hid", default=0, type=int, help="Hamiltonian ID for correlation heatmap (b)"
    )
    parser.add_argument(
        "--tick-multiples", default=1, type=int, help="Tick spacing on correlation axes"
    )
    parser.add_argument(
        "--model-props-dir",
        default=None,
        type=str,
        help="Directory with model predicted correlations "
        "(correlations_model_id{idx}.npy)",
    )
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    data_dir = os.path.join(
        DATA_DIR, "2d_heisenberg", f"{args.rows}x{args.cols}", args.split
    )
    plots_dir = os.path.join(data_dir, "plots")

    with open(os.path.join(data_dir, "args.json")) as f:
        gen_args = json.load(f)

    nh = gen_args[f"nh_{args.split}"]
    ids = list(range(nh))

    # ── Compute / load predicted correlations ────────────────────────────
    print("computing shadow correlations...")
    shadow_preds = shadow_predicted_correlations(data_dir, ids)

    model_preds = None
    if args.model_props_dir and os.path.isdir(args.model_props_dir):
        model_preds = load_precomputed_correlations(
            args.model_props_dir, ids, "correlations_model_id{idx}.npy"
        )
        if not model_preds:
            model_preds = None

    # ── (b) Correlation heatmap for one Hamiltonian ──────────────────────
    cm_true = np.load(os.path.join(data_dir, f"correlation_matrix_id{args.hid}.npy"))

    # shadow plot
    save_b = (
        os.path.join(plots_dir, f"correlation_shadow_id{args.hid}.pdf")
        if args.save
        else None
    )
    plot_correlation(
        cm_true,
        shadow_preds[args.hid],
        args.rows,
        args.cols,
        pred_label="Shadow Prediction",
        save_as=save_b,
        tick_multiples=args.tick_multiples,
    )

    # model plot (if available)
    if model_preds and args.hid in model_preds:
        save_bm = (
            os.path.join(plots_dir, f"correlation_model_id{args.hid}.pdf")
            if args.save
            else None
        )
        plot_correlation(
            cm_true,
            model_preds[args.hid],
            args.rows,
            args.cols,
            pred_label="Transformer Prediction",
            save_as=save_bm,
            tick_multiples=args.tick_multiples,
        )

    # ── (c) RMSE strip plot ──────────────────────────────────────────────
    dfs = []
    dfs.append(
        compute_rmse_distribution(
            data_dir, args.rows, args.cols, shadow_preds, "Shadow"
        )
    )

    if model_preds:
        dfs.append(
            compute_rmse_distribution(
                data_dir, args.rows, args.cols, model_preds, "Transformer (Ours)"
            )
        )

    df = pd.concat(dfs, ignore_index=True).dropna()

    save_c = os.path.join(plots_dir, "correlation_rmse.pdf") if args.save else None
    make_stripplot(df, save_as=save_c)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
