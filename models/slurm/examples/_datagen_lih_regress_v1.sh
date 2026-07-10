#!/bin/bash
set -euo pipefail
module load StdEnv/2023 python/3.11 cuda/12.2
source "$HOME/envs/gqs/bin/activate"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
cd "$SCRATCH/generative-quantum-states"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -m fermionic_pipeline.data.regression_dataset \
  --output results/fermionic_pipeline/regression/lih_regress_v1/regression_targets.h5 --molecule lih \
  --r_start 1.0 --r_end 3.2 --r_step 0.01 \
  --t_max 1200 --n_times 4801 --n_q 500 --n_workers 16
python3 -m fermionic_pipeline.data.compute_omega_op --data_path results/fermionic_pipeline/regression/lih_regress_v1/regression_targets.h5
