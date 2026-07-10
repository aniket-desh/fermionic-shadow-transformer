#!/bin/bash
# Submit the datagen -> train chain (stages 1-2) with a Slurm dependency, then print
# the stage 3-5 commands (they need RESULTS_DIR from stage 2).
#     bash models/slurm/run_all.sh [ROWS] [COLS]
# Run on Trillium from $SCRATCH/generative-quantum-states.
set -euo pipefail

ROWS="${1:-4}"; COLS="${2:-4}"
cd "$SCRATCH/generative-quantum-states"

jid1=$(ROWS=$ROWS COLS=$COLS sbatch --parsable models/slurm/01_generate_data.sh)
echo "01 datagen -> job $jid1"
jid2=$(ROWS=$ROWS COLS=$COLS sbatch --parsable --dependency=afterok:$jid1 \
        models/slurm/02_train_transformer.sh)
echo "02 train   -> job $jid2  (starts after $jid1 succeeds)"

cat <<EOF

Stages 3-5 need RESULTS_DIR = the stage-2 output dir (printed by stage 2, under results/).
Once training is done:
  RESULTS_DIR=<dir> sbatch models/slurm/03_sample_transformer.sh
  RESULTS_DIR=<dir> sbatch models/slurm/04_evaluate.sh
  ROWS=$ROWS COLS=$COLS  sbatch models/slurm/05_plot.sh

Monitor:  squeue --me        Logs:  \$SCRATCH/generative-quantum-states/logs/
EOF
