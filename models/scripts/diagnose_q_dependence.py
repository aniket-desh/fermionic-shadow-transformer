"""
Diagnostic script: does the generative model actually learn Q-dependence?

Three tests:
  1. Q-sensitivity: does the output distribution change with different Q's?
  2. Gradient magnitude: is ∂L/∂Q_flat comparable to ∂L/∂xt?
  3. Shadow estimator: do synthetic Majorana expectations correlate with direct?

Usage (from models/):
    python scripts/diagnose_q_dependence.py \
        --config fermionic_pipeline/configs/h2.yaml \
        --checkpoint results/fermionic_pipeline/h2-k1-500sh/H2/checkpoint.pt \
        --R 1.5 --t 10.0
"""

import os
import sys
import argparse

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import yaml
except ImportError:
    # PyYAML may be installed as pyyaml
    import pip._vendor.tomli as yaml  # fallback won't work; install pyyaml
    raise ImportError("Please install pyyaml: pip install pyyaml")
from fermionic_pipeline.models.film_transformer import init_film_transformer
from fermionic_pipeline.data.generate_shadows import (
    build_hydrogen_chain_hamiltonian,
    prepare_initial_state,
    time_evolve,
    sample_fermionic_shadows_statevector,
)
from fermionic_pipeline.inference.sample import sample_permutation_matrices
from fermionic_pipeline.inference.spectral_analysis import (
    estimate_majorana_expectations_batch,
)
from fermionic_pipeline.data.dataset import (
    fermionic_collate_fn,
    FermionicShadowDataset,
)


def load_model(config_path, checkpoint_path, device="cpu"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    mc = cfg["model"]
    dc = cfg["data"]
    n_atoms = dc["n_atoms"]

    H_probe, n_qubits = build_hydrogen_chain_hamiltonian(n_atoms, dc["r_start"])

    model = init_film_transformer(
        n_qubits=n_qubits,
        param_dim=1,
        d_model=mc["d_model"],
        n_layers=mc["n_layers"],
        n_heads=mc["n_heads"],
        d_ff=mc["d_ff"],
        dropout=mc["dropout"],
        hidden_dim=mc["hidden_dim"],
        inject_every_layer=mc["inject_every_layer"],
    )
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model = model.to(device)
    model.eval()
    return model, cfg, n_qubits


# ── Test 1: Q-sensitivity ─────────────────────────────────────────────

def test_q_sensitivity(model, x, t, n_qubits, n_samples=2000, n_Q=10, rng=None):
    """Check if model output distribution varies with Q.

    If the model ignores Q, all distributions will be identical
    and total variation distances will be ~0.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    n_modes = 2 * n_qubits
    xt = np.array([[x, t]], dtype=np.float32)

    distributions = []
    for q_idx in range(n_Q):
        perms, Q_flat = sample_permutation_matrices(n_modes, n_samples, rng=rng)
        # Use a SINGLE Q for all samples (test one Q at a time)
        single_perm, single_Q = sample_permutation_matrices(n_modes, 1, rng=rng)
        Q_batch = torch.tensor(np.tile(single_Q, (n_samples, 1)), dtype=torch.float32)
        xt_batch = torch.tensor(np.tile(xt, (n_samples, 1)), dtype=torch.float32)

        samples = model.sample_batch(n_samples, Q_batch, xt_batch, n_qubits)

        # Empirical distribution over bitstrings
        unique, counts = np.unique(samples, axis=0, return_counts=True)
        dist = {tuple(u): c / len(samples) for u, c in zip(unique, counts)}
        distributions.append(dist)
        print(f"  Q_{q_idx}: {len(unique)} unique bitstrings out of {len(samples)}", flush=True)

    # Also test Q=identity
    Q_id = np.eye(n_modes, dtype=np.float32).flatten()
    Q_batch = torch.tensor(np.tile(Q_id, (n_samples, 1)), dtype=torch.float32)
    xt_batch = torch.tensor(np.tile(xt, (n_samples, 1)), dtype=torch.float32)
    samples_id = model.sample_batch(n_samples, Q_batch, xt_batch, n_qubits)
    unique_id, counts_id = np.unique(samples_id, axis=0, return_counts=True)
    dist_id = {tuple(u): c / len(samples_id) for u, c in zip(unique_id, counts_id)}
    distributions.append(dist_id)
    print(f"  Q_id: {len(unique_id)} unique bitstrings out of {len(samples_id)}", flush=True)

    # Total variation distances between all pairs
    all_keys = set()
    for d in distributions:
        all_keys.update(d.keys())

    tvds = []
    labels = []
    for i in range(len(distributions)):
        for j in range(i + 1, len(distributions)):
            tvd = 0.5 * sum(
                abs(distributions[i].get(k, 0) - distributions[j].get(k, 0))
                for k in all_keys
            )
            tvds.append(tvd)
            labels.append((i, j))

    print(f"\n  TVD stats: mean={np.mean(tvds):.4f}, std={np.std(tvds):.4f}, "
          f"min={np.min(tvds):.4f}, max={np.max(tvds):.4f}")

    if np.mean(tvds) < 0.01:
        print("  DIAGNOSIS: model appears to IGNORE Q (distributions nearly identical)")
    elif np.mean(tvds) < 0.1:
        print("  DIAGNOSIS: model is WEAKLY sensitive to Q")
    else:
        print("  DIAGNOSIS: model is SENSITIVE to Q (distributions differ)")

    return tvds


# ── Test 2: Gradient magnitude ────────────────────────────────────────

def test_gradient_magnitude(model, config_path, checkpoint_path, n_batches=10):
    """Compare gradient magnitudes of loss w.r.t. Q_flat vs xt.

    If ∂L/∂Q_flat << ∂L/∂xt, the Q conditioning pathway is dying.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    dc = cfg["data"]

    # Load a small amount of training data
    data_dir = os.path.dirname(checkpoint_path)
    data_path = os.path.join(data_dir, "shadow_data.h5")
    if not os.path.exists(data_path):
        print("  SKIP: no shadow_data.h5 found for gradient test")
        return None

    dataset = FermionicShadowDataset.from_hdf5(data_path, split="train")
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=256,
        shuffle=True,
        collate_fn=fermionic_collate_fn,
        drop_last=True,
    )

    from src.models.transformer.loss import LabelSmoothing
    from fermionic_pipeline.data.dataset import PAD_TOKEN, TOKEN_SHIFT, N_OUTCOMES

    vocab_size = N_OUTCOMES + TOKEN_SHIFT
    criterion = LabelSmoothing(
        size=vocab_size, padding_idx=PAD_TOKEN, smoothing=cfg["training"]["smoothing"]
    )

    model.train()
    q_grads = []
    xt_grads = []

    for i, batch in enumerate(loader):
        if i >= n_batches:
            break

        Q_flat, tgt, tgt_y, tgt_mask, xt = batch
        Q_flat.requires_grad_(True)
        xt.requires_grad_(True)

        out = model.forward(tgt, tgt_mask, Q_flat, xt)
        log_probs = model.generator(out)

        ntokens = (tgt_y != PAD_TOKEN).sum().item()
        loss = criterion(
            log_probs.contiguous().view(-1, log_probs.size(-1)),
            tgt_y.contiguous().view(-1),
        ) / ntokens

        loss.backward()

        q_grad_norm = Q_flat.grad.norm().item()
        xt_grad_norm = xt.grad.norm().item()
        q_grads.append(q_grad_norm)
        xt_grads.append(xt_grad_norm)

        model.zero_grad()

    model.eval()

    mean_q = np.mean(q_grads)
    mean_xt = np.mean(xt_grads)
    ratio = mean_q / mean_xt if mean_xt > 0 else float("inf")

    print(f"  ‖∂L/∂Q_flat‖: mean={mean_q:.6f}")
    print(f"  ‖∂L/∂xt‖:     mean={mean_xt:.6f}")
    print(f"  ratio Q/xt:    {ratio:.4f}")

    if ratio < 0.01:
        print("  DIAGNOSIS: Q gradients are DYING — conditioning pathway is not learning")
    elif ratio < 0.1:
        print("  DIAGNOSIS: Q gradients are WEAK relative to xt")
    else:
        print("  DIAGNOSIS: Q gradients are COMPARABLE to xt — pathway is active")

    return {"q_grads": q_grads, "xt_grads": xt_grads, "ratio": ratio}


# ── Test 3: Shadow estimator correlation ──────────────────────────────

def test_shadow_estimator(model, x, t, n_qubits, n_atoms, n_shadows=500, rng=None):
    """Compare Majorana expectations from direct vs synthetic shadows
    using the SAME Q matrices.

    If the model has learned Q-dependence, the expectations should
    correlate. If not, they'll be uncorrelated.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n_modes = 2 * n_qubits

    # Get the true statevector at (x, t)
    H_sparse, nq = build_hydrogen_chain_hamiltonian(n_atoms, x)
    psi_0, _ = prepare_initial_state(H_sparse, nq, n_electrons=n_atoms)
    states = time_evolve(H_sparse, psi_0, [t])
    psi_t = states[t]

    # Sample Q matrices (shared between direct and synthetic)
    perms, Q_flat = sample_permutation_matrices(n_modes, n_shadows, rng=rng)

    # Direct shadows: apply each Q to psi_t and Born-sample
    direct_outcomes = []
    direct_rng = np.random.default_rng(123)
    for i in range(n_shadows):
        Q = Q_flat[i].reshape(n_modes, n_modes)
        from fermionic_pipeline.data.generate_shadows import _apply_matchgate
        psi_rotated = _apply_matchgate(Q, psi_t, n_qubits)
        probs = np.abs(psi_rotated) ** 2
        probs = probs / probs.sum()
        idx = direct_rng.choice(len(probs), p=probs)
        bitstring = [(idx >> (n_qubits - 1 - j)) & 1 for j in range(n_qubits)]
        direct_outcomes.append([perms[i].tolist(), bitstring])

    # Synthetic shadows: model generates b given the same Q's
    Q_flat_tensor = torch.tensor(Q_flat, dtype=torch.float32)
    xt = np.zeros((n_shadows, 2), dtype=np.float32)
    xt[:, 0] = x
    xt[:, 1] = t
    xt_tensor = torch.tensor(xt, dtype=torch.float32)

    synth_bitstrings = model.sample(
        Q_flat_tensor, xt_tensor, n_qubits,
        batch_size=500, print_progress=False
    )
    synth_outcomes = []
    for i in range(len(synth_bitstrings)):
        synth_outcomes.append([perms[i].tolist(), synth_bitstrings[i].tolist()])

    # Estimate Majorana expectations from both
    direct_exp = estimate_majorana_expectations_batch(direct_outcomes, k=1)
    synth_exp = estimate_majorana_expectations_batch(synth_outcomes, k=1)

    # Compare
    common_keys = sorted(set(direct_exp.keys()) & set(synth_exp.keys()))
    d_vals = np.array([direct_exp[k] for k in common_keys])
    s_vals = np.array([synth_exp[k] for k in common_keys])

    correlation = np.corrcoef(d_vals, s_vals)[0, 1] if len(d_vals) > 1 else 0.0
    rmse = np.sqrt(np.mean((d_vals - s_vals) ** 2))
    max_diff = np.max(np.abs(d_vals - s_vals))

    print(f"  {len(common_keys)} Majorana operators compared")
    print(f"  direct  range: [{d_vals.min():.4f}, {d_vals.max():.4f}]")
    print(f"  synth   range: [{s_vals.min():.4f}, {s_vals.max():.4f}]")
    print(f"  correlation:   {correlation:.4f}")
    print(f"  RMSE:          {rmse:.4f}")
    print(f"  max |diff|:    {max_diff:.4f}")

    if abs(correlation) < 0.1:
        print("  DIAGNOSIS: NO correlation — model has not learned Q-dependence")
    elif abs(correlation) < 0.5:
        print("  DIAGNOSIS: WEAK correlation — model partially learns Q")
    else:
        print("  DIAGNOSIS: STRONG correlation — model captures Q-dependence")

    return {
        "correlation": correlation,
        "rmse": rmse,
        "direct_vals": d_vals,
        "synth_vals": s_vals,
        "keys": common_keys,
    }


def main():
    parser = argparse.ArgumentParser(description="Diagnose Q-dependence in generative model")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--R", type=float, default=1.5)
    parser.add_argument("--t", type=float, default=10.0)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    print("=" * 60)
    print("Q-DEPENDENCE DIAGNOSTIC")
    print("=" * 60)

    model, cfg, n_qubits = load_model(args.config, args.checkpoint, args.device)
    n_atoms = cfg["data"]["n_atoms"]
    n_modes = 2 * n_qubits
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params:,} params | n_qubits={n_qubits} | n_modes={n_modes}")
    print(f"test point: R={args.R}, t={args.t}")
    print()

    # Test 1
    print("─" * 60)
    print("TEST 1: Q-sensitivity (does output distribution change with Q?)")
    print("─" * 60)
    tvds = test_q_sensitivity(model, args.R, args.t, n_qubits, n_samples=2000, n_Q=10)
    print()

    # Test 2
    print("─" * 60)
    print("TEST 2: Gradient magnitude (is ∂L/∂Q_flat comparable to ∂L/∂xt?)")
    print("─" * 60)
    grad_result = test_gradient_magnitude(model, args.config, args.checkpoint)
    print()

    # Test 3
    print("─" * 60)
    print("TEST 3: Shadow estimator correlation (same Q, direct vs synthetic)")
    print("─" * 60)
    shadow_result = test_shadow_estimator(
        model, args.R, args.t, n_qubits, n_atoms, n_shadows=500
    )
    print()

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    if tvds is not None:
        print(f"  Q-sensitivity TVD:      {np.mean(tvds):.4f}")
    if grad_result is not None:
        print(f"  gradient ratio Q/xt:    {grad_result['ratio']:.4f}")
    if shadow_result is not None:
        print(f"  estimator correlation:  {shadow_result['correlation']:.4f}")


if __name__ == "__main__":
    main()
