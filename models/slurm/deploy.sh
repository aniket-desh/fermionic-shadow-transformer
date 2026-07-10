#!/bin/bash
# Sync this repo to $SCRATCH on Trillium. Run on your MAC, from the repo root:
#     bash models/slurm/deploy.sh          # sync only
#     bash models/slurm/deploy.sh --run    # sync, then submit run_all.sh over ssh
#     ROWS=3 COLS=3 bash models/slurm/deploy.sh --run
#
# $SCRATCH is the only filesystem writable from compute nodes, so the code has to
# live there to run. $SCRATCH is resolved on the REMOTE (note the escaped \$SCRATCH).
set -euo pipefail

REMOTE="aniketrd@trillium-gpu.scinet.utoronto.ca"
DEST="generative-quantum-states"          # dir name under $SCRATCH

rsync -avz \
  --exclude '.git' --exclude '__pycache__' --exclude '*.pyc' \
  --exclude 'results' --exclude 'logs' --exclude '*.h5' --exclude '*.pt' \
  ./ "$REMOTE:\$SCRATCH/$DEST/"
echo "synced -> $REMOTE:\$SCRATCH/$DEST/"

if [ "${1:-}" = "--run" ]; then
  ssh "$REMOTE" "cd \$SCRATCH/$DEST && bash models/slurm/run_all.sh ${ROWS:-4} ${COLS:-4}"
fi
