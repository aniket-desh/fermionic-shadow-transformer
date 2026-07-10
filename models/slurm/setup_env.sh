#!/bin/bash
# One-time Python environment for the generative-shadow pipeline on Trillium.
# Run on a LOGIN node, after deploy.sh has synced the code:
#     cd $SCRATCH/generative-quantum-states && bash models/slurm/setup_env.sh
#
# The virtualenv lives in $HOME/envs/gqs (small, backed up, and what every stage
# script activates). Do NOT put it on $SCRATCH — that's purged.
set -euo pipefail

module load StdEnv/2023 python/3.11 cuda/12.2 scipy-stack/2024a

ENV="$HOME/envs/gqs"
[ -d "$ENV" ] || python -m venv "$ENV"
source "$ENV/bin/activate"
pip install --upgrade pip

# scipy-stack (module) already provides numpy / scipy / matplotlib. Add the ML +
# quantum-sim stack: torch + PyTorch-Geometric (the GCN-transformer) and PennyLane
# (matchgate-shadow simulation, the `default.qubit` device stage 1 uses).
#
# On Alliance/Compute-Canada clusters prefer the local wheelhouse when possible:
#     pip install --no-index torch torch_geometric pennylane
pip install torch torch_geometric pennylane tqdm

# Honour a pinned requirements.txt if the repo ships one.
[ -f requirements.txt ] && pip install -r requirements.txt || true

echo
echo "=== env ready: $ENV ==="
echo "  stage scripts do:  source $ENV/bin/activate"
