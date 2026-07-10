#!/bin/bash
set -euo pipefail
module load StdEnv/2023 python/3.11 cuda/12.2
source "$HOME/envs/gqs/bin/activate"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
cd "$SCRATCH/generative-quantum-states"
export PYTHONUNBUFFERED=1
python3 -m fermionic_pipeline.eval.regressor_eval \
  --data_path results/fermionic_pipeline/regression/h4_regress_v13/regression_targets.h5 \
  --checkpoint results/fermionic_pipeline/regression/h4_regress_v13_v11_s42_model/regressor.pt \
  --save_dir results/fermionic_pipeline/regression/h4_regress_v13_v11_s42_model/eval \
  --device cuda --ljung_box_p 0.06
python3 -m fermionic_pipeline.eval.plot_regression \
  --data_path results/fermionic_pipeline/regression/h4_regress_v13/regression_targets.h5 \
  --checkpoint results/fermionic_pipeline/regression/h4_regress_v13_v11_s42_model/regressor.pt \
  --save_dir results/fermionic_pipeline/regression/h4_regress_v13_v11_s42_model/plots \
  --device cuda --ljung_box_p 0.06
python3 -m fermionic_pipeline.eval.composition_diagnostic \
  --data_path results/fermionic_pipeline/regression/h4_regress_v13/regression_targets.h5 \
  --checkpoint results/fermionic_pipeline/regression/h4_regress_v13_v11_s42_model/regressor.pt \
  --save_dir results/fermionic_pipeline/regression/h4_regress_v13_v11_s42_model/eval \
  --device cuda
