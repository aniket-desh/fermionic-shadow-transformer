#!/bin/bash
set -euo pipefail
module load StdEnv/2023 python/3.11 cuda/12.2
source "$HOME/envs/gqs/bin/activate"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
cd "$SCRATCH/generative-quantum-states"
export PYTHONUNBUFFERED=1

echo "=== stage 1/3: in-box regressor_eval + composition (non-oracle ceiling) ==="
python3 -m fermionic_pipeline.eval.regressor_eval \
  --data_path results/fermionic_pipeline/regression/h4_regress_v13/regression_targets.h5 \
  --checkpoint results/fermionic_pipeline/regression/h4_regress_v18_v18_orb_s42_model/regressor.pt \
  --save_dir results/fermionic_pipeline/regression/h4_regress_v18_v18_orb_s42_model/eval_nonoracle \
  --device cuda --ljung_box_p 0.06 \
  --omega_op_source train-interp
python3 -m fermionic_pipeline.eval.composition_diagnostic \
  --data_path results/fermionic_pipeline/regression/h4_regress_v13/regression_targets.h5 \
  --checkpoint results/fermionic_pipeline/regression/h4_regress_v18_v18_orb_s42_model/regressor.pt \
  --save_dir results/fermionic_pipeline/regression/h4_regress_v18_v18_orb_s42_model/eval_nonoracle \
  --device cuda \
  --omega_op_source train-interp

echo "=== stage 2/3: extrapolation heatmap (non-oracle ceiling) ==="
python3 -m fermionic_pipeline.eval.extrapolation_heatmap \
  --data_path results/fermionic_pipeline/regression/h4_regress_extrap/regression_targets.h5 \
  --checkpoint results/fermionic_pipeline/regression/h4_regress_v18_v18_orb_s42_model/regressor.pt \
  --save_dir results/fermionic_pipeline/regression/h4_regress_extrap/plots_nonoracle \
  --train_r_range 0.5 3.0 --train_t_range 0 300 \
  --train_data_path results/fermionic_pipeline/regression/h4_regress_v13/regression_targets.h5 \
  --device cuda \
  --omega_op_source train-interp

echo "=== stage 3/3: dipole sweep (non-oracle ceiling) ==="
python3 -m scripts.bo.dipole_bo \
  --save_dir results/fermionic_pipeline/regression/h4_regress_v13/bo_nonoracle \
  --omega_op_source train-interp

echo "=== oracle vs non-oracle summary ==="
python3 - << 'PYEOF'
import json, statistics, os
def agg(path):
    d = json.load(open(path))
    rs = [g["pearson_mean"] for g in d["results"]]
    hits = sum(
        1 for g in d["results"]
        if g["model_peaks"] and g["exact_peaks"]
        and abs(g["model_peaks"][0] - g["exact_peaks"][0]) < 0.1
    )
    return statistics.mean(rs), hits, len(rs)
new = "results/fermionic_pipeline/regression/h4_regress_v18_v18_orb_s42_model/eval_nonoracle/regressor_eval.json"
old = "results/fermionic_pipeline/regression/h4_regress_v18_v18_orb_s42_model/eval/regressor_eval.json"
m_new, h_new, n = agg(new)
print(f"non-oracle: mean pearson {m_new:.4f}   top-1 peak {h_new}/{n}")
if os.path.exists(old):
    m_old, h_old, n_old = agg(old)
    print(f"oracle:     mean pearson {m_old:.4f}   top-1 peak {h_old}/{n_old}")
    print(f"delta:      {m_new - m_old:+.4f}")
else:
    print(f"(oracle json not found at {old}; compare locally)")
PYEOF
