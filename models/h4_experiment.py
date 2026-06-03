"""
Hydrogen Chain: Conditional Generative Model Experiment

Trains a conditional transformer to learn ground state Pauli shadow
distributions of linear hydrogen chains (H4, H6, H8, ...), conditioned
on bond length R with a direct shadow baseline for comparison.
"""

import os
import sys
import json

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh
from tqdm import tqdm

# project imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from constants import WARMUP_COSINE_SCHEDULER
from src.data.sample_shadow import sample_shadow
from src.data.utils import ints_to_bits_and_recipes
from src.models.mlp import MLP
from src.models.transformer.conditional_transformer import init_conditional_transformer

# bypass __init__.py files that pull in torch_geometric via BaseTrainer / CouplingGraphsDataset
import types as _types

for _mod_path in ["src.training", "src.data.loading"]:
    if _mod_path not in sys.modules:
        _pkg = _types.ModuleType(_mod_path)
        _pkg.__path__ = [os.path.join(os.path.dirname(__file__), *_mod_path.split("."))]
        _pkg.__package__ = _mod_path
        sys.modules[_mod_path] = _pkg
from src.training.rydberg_trainers import RydbergConditionalTransformerTrainer
from src.properties.correlation import (
    compute_correlation_matrix_from_shadow,
    compute_correlation_matrix_from_statevector,
)

# fix np.int removal in numpy ≥ 1.24 (used in rydberg_trainers)
if not hasattr(np, "int"):
    np.int = int

import argparse


def parse_args():
    p = argparse.ArgumentParser(
        description="Hydrogen chain conditional transformer experiment"
    )
    # data
    p.add_argument("--r_start", type=float, default=0.5)
    p.add_argument("--r_end", type=float, default=2.5)
    p.add_argument("--r_step", type=float, default=0.05)
    p.add_argument("--n_test", type=int, default=20)
    p.add_argument("--shots", type=int, default=5000)
    # model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--d_ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    # training
    p.add_argument("--iterations", type=int, default=25000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--final_lr", type=float, default=1e-7)
    p.add_argument("--warmup_frac", type=float, default=0.05)
    # eval
    p.add_argument("--eval_samples", type=int, default=10000)
    # sweep
    p.add_argument(
        "--chain_lengths",
        type=int,
        nargs="+",
        default=[6, 8, 10],
        help="hydrogen chain lengths to sweep, e.g. 6 8 10",
    )
    # infra
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "tpu"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--tag", type=str, default="default", help="experiment tag for results subdir"
    )
    return p.parse_args()


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# data generation


def generate_chain_data(n_atoms, R_values, shots=1000):
    """Generate ground-state Pauli shadow data for a linear H chain at each bond length R."""
    import pennylane as qml

    symbols = ["H"] * n_atoms
    active_electrons = n_atoms
    active_orbitals = n_atoms
    datasets = {}
    ground_states = {}

    for R in tqdm(R_values, desc=f"Generating H{n_atoms} data"):
        coordinates = np.array([[i * R, 0.0, 0.0] for i in range(n_atoms)]).flatten()

        H, n_qubits = qml.qchem.molecular_hamiltonian(
            symbols,
            coordinates,
            charge=0,
            mult=1,
            basis="sto-3g",
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
        )

        H_sparse = H.sparse_matrix()
        eigvals, eigvecs = eigsh(H_sparse, k=1, which="SA")
        gs = eigvecs[:, 0].real
        gs = gs / np.linalg.norm(gs)

        data = sample_shadow(gs, wires=n_qubits, shots=shots)
        datasets[(R,)] = data
        ground_states[R] = gs

    return datasets, ground_states, n_qubits


# model setup and training


def train_model(train_dataset, n_qubits, args):
    """Initialize and train the conditional transformer."""
    device = torch.device(args.device if args.device != "tpu" else "cpu")
    rng = np.random.default_rng(args.seed)

    encoder = MLP(
        input_size=1, output_size=args.d_model, n_layers=1, hidden_size=args.d_model
    )
    model = init_conditional_transformer(
        n_outcomes=6,
        encoder=encoder,
        n_layers=args.n_layers,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_heads=args.n_heads,
        dropout=args.dropout,
        version=0,
        use_prompt=False,
    )

    trainer = RydbergConditionalTransformerTrainer(
        model=model,
        train_dataset=train_dataset,
        iterations=args.iterations,
        lr=args.lr,
        final_lr=args.final_lr,
        lr_scheduler=WARMUP_COSINE_SCHEDULER,
        warmup_frac=args.warmup_frac,
        weight_decay=0.0,
        batch_size=args.batch_size,
        rng=rng,
        smoothing=0.0,
        eval_every=1000,
        epoch_mode=False,
        transfomer_version=0,
        device=device,
    )

    trained_model = trainer.train()
    return trained_model


# evaluation


def evaluate(model, test_R_values, ground_states, n_qubits, num_samples=5000):
    """Evaluate model + direct shadow baseline against exact correlations."""
    results = {}

    for R in tqdm(test_R_values, desc="Evaluating"):
        # true correlation matrix
        true_corr = compute_correlation_matrix_from_statevector(
            ground_states[R], wires=n_qubits, device_name="default.qubit"
        )

        # generative model prediction
        cond_var = torch.tensor([[R]], dtype=torch.float32)
        samples = model.sample(
            cond_var,
            num_samples=num_samples,
            num_qubits=n_qubits,
            batch_size=1000,
            print_progress=False,
        )

        bits, recipes = ints_to_bits_and_recipes(samples)
        model_corr = compute_correlation_matrix_from_shadow(bits, recipes, k=1)
        model_rmse = np.sqrt(np.mean((model_corr - true_corr) ** 2))

        # --- direct shadow baseline (same measurement budget) ---
        direct_data = sample_shadow(ground_states[R], wires=n_qubits, shots=num_samples)
        direct_bits, direct_recipes = ints_to_bits_and_recipes(direct_data)
        direct_corr = compute_correlation_matrix_from_shadow(
            direct_bits, direct_recipes, k=1
        )
        direct_rmse = np.sqrt(np.mean((direct_corr - true_corr) ** 2))

        results[R] = dict(
            model_corr=model_corr,
            direct_corr=direct_corr,
            true=true_corr,
            model_rmse=model_rmse,
            direct_rmse=direct_rmse,
        )
        print(
            f"  R={R:.2f} Å  Model RMSE={model_rmse:.4f}  Direct RMSE={direct_rmse:.4f}"
        )

    return results


# plotting


def plot_results(results, test_R_values, n_qubits, save_dir):
    """Generate correlation heatmaps and RMSE plot for one chain length."""

    # --- Heatmap comparison for up to 3 test R values ---
    show_R = test_R_values[:3]
    n_cols = len(show_R)
    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=(4 * n_cols + 1.5, 8.5),
        gridspec_kw={"hspace": 0.35, "wspace": 0.25, "right": 0.88},
    )
    if n_cols == 1:
        axes = axes.reshape(2, 1)

    vmin = min(results[R]["true"].min() for R in show_R)
    vmax = max(results[R]["true"].max() for R in show_R)

    for col, R in enumerate(show_R):
        im = axes[0, col].imshow(
            results[R]["true"], vmin=vmin, vmax=vmax, cmap="RdBu_r"
        )
        axes[0, col].set_title(f"True   R = {R:.2f} Å", fontsize=11, pad=8)
        axes[0, col].set_xticks(range(n_qubits))
        axes[0, col].set_yticks(range(n_qubits))

        axes[1, col].imshow(
            results[R]["model_corr"], vmin=vmin, vmax=vmax, cmap="RdBu_r"
        )
        axes[1, col].set_title(
            f"Model   R = {R:.2f} Å\nRMSE = {results[R]['model_rmse']:.3f}",
            fontsize=11,
            pad=8,
        )
        axes[1, col].set_xticks(range(n_qubits))
        axes[1, col].set_yticks(range(n_qubits))

    cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Correlation")
    fig.savefig(os.path.join(save_dir, "correlation_heatmaps.png"), dpi=150)
    print("Saved correlation_heatmaps.png")
    plt.close(fig)

    # --- RMSE vs R scatter (model + direct) ---
    Rs = sorted(results.keys())
    model_rmses = [results[R]["model_rmse"] for R in Rs]
    direct_rmses = [results[R]["direct_rmse"] for R in Rs]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(Rs, model_rmses, s=60, zorder=3, label="Generative Model", marker="o")
    ax.scatter(Rs, direct_rmses, s=60, zorder=3, label="Direct Shadow", marker="^")
    ax.set_xlabel("Bond length R (Å)")
    ax.set_ylabel("Correlation RMSE")
    ax.set_title(f"H{n_qubits // 2} — Correlation RMSE vs Bond Length")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "rmse_vs_R.png"), dpi=150)
    print("Saved rmse_vs_R.png")
    plt.close(fig)


def plot_system_size_comparison(sweep_results, save_dir):
    """Plot RMSE vs system size (Wang Fig 3c style)."""
    n_qubits_list = sorted(sweep_results.keys())
    model_means = []
    direct_means = []

    for nq in n_qubits_list:
        res = sweep_results[nq]
        model_means.append(np.mean([v["model_rmse"] for v in res.values()]))
        direct_means.append(np.mean([v["direct_rmse"] for v in res.values()]))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        n_qubits_list,
        model_means,
        "o-",
        color="tab:blue",
        label="Generative Model",
        markersize=8,
    )
    ax.plot(
        n_qubits_list,
        direct_means,
        "^--",
        color="tab:orange",
        label="Direct Shadow",
        markersize=8,
    )
    ax.set_xlabel("Number of qubits")
    ax.set_ylabel("Mean correlation RMSE")
    ax.set_title("Correlation RMSE vs System Size")
    ax.set_xticks(n_qubits_list)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "rmse_vs_system_size.png"), dpi=150)
    print("Saved rmse_vs_system_size.png")
    plt.close(fig)


if __name__ == "__main__":
    args = parse_args()

    BASE_SAVE_DIR = os.path.join(SCRIPT_DIR, "results", "h4_experiment", args.tag)
    os.makedirs(BASE_SAVE_DIR, exist_ok=True)

    # Save args
    with open(os.path.join(BASE_SAVE_DIR, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"Config: {vars(args)}")

    # Bond lengths (shared across all chain lengths)
    all_R = np.round(
        np.arange(args.r_start, args.r_end + args.r_step / 2, args.r_step), 2
    )
    rng = np.random.default_rng(args.seed)
    n_test = min(args.n_test, len(all_R) // 5)
    test_idx = rng.choice(len(all_R), size=n_test, replace=False)
    test_mask = np.zeros(len(all_R), dtype=bool)
    test_mask[test_idx] = True

    train_R = all_R[~test_mask]
    test_R = all_R[test_mask]
    print(f"Train R ({len(train_R)}): {train_R}")
    print(f"Test  R ({len(test_R)}): {test_R}")

    # Collect results across chain lengths for system-size plot
    sweep_results = {}  # n_qubits → eval results dict

    for n_atoms in args.chain_lengths:
        n_qubits = 2 * n_atoms
        chain_label = f"H{n_atoms}"
        chain_dir = os.path.join(BASE_SAVE_DIR, chain_label)
        os.makedirs(chain_dir, exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"  {chain_label}  ({n_qubits} qubits)")
        print(f"{'=' * 60}")

        # 1. Generate data
        print("\n=== Data Generation ===")
        all_datasets, ground_states, n_qubits = generate_chain_data(
            n_atoms, all_R, shots=args.shots
        )
        print(f"Qubits: {n_qubits}")

        train_dataset = {k: v for k, v in all_datasets.items() if k[0] in train_R}

        # 2-3. Train
        print("\n=== Training ===")
        model = train_model(train_dataset, n_qubits, args)

        # Save checkpoint
        ckpt_path = os.path.join(chain_dir, "checkpoint.pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved checkpoint to {ckpt_path}")

        # 4. Evaluate
        print("\n=== Evaluation ===")
        results = evaluate(
            model, list(test_R), ground_states, n_qubits, num_samples=args.eval_samples
        )
        sweep_results[n_qubits] = results

        # 5. Per-chain plots
        print("\n=== Plotting ===")
        plot_results(results, list(test_R), n_qubits, chain_dir)

    # 6. System-size comparison plot (only if multiple chain lengths)
    if len(args.chain_lengths) > 1:
        print("\n=== System-Size Comparison ===")
        plot_system_size_comparison(sweep_results, BASE_SAVE_DIR)

    print(f"\nAll outputs saved to {BASE_SAVE_DIR}")
