# Example Trillium scripts (reference patterns)

Real, working `sbatch` scripts from the **sister project**
[`fermionic-shadow-regressor`](https://github.com/aniket-desh/fermionic-shadow-regressor)
(the direct-regression method). Same Trillium cluster, same `--account=rrg-aspuru`, same
`StdEnv/2023 … + $HOME/envs/… + $SCRATCH` idioms as this repo's stage scripts — included
as **reference patterns**. Their `python` lines call the *regression* pipeline
(`fermionic_pipeline.*`); copy the Slurm structure, swap in FST's stages
(`heisenberg_*.py`, `h4_experiment.py`).

| File | Pattern it demonstrates |
|---|---|
| `regression_extrap.sh` | **The one to study.** A parameterized, **chained** orchestrator: flag parsing (`--data` / `--eval` / `--all` / `--exclude`), building `#SBATCH` headers in **heredocs**, and submitting stages with `--dependency`. This is the mature version of `../run_all.sh`. |
| `_datagen_lih_regress_v1.sh` | a clean, single-purpose **datagen** job (one molecule, one config). |
| `_eval_h4_regress_v13_v11_s42.sh` | a single-purpose **eval** job (checkpoint → metrics), showing the `#SBATCH` + module + venv + `$SCRATCH` header used everywhere. |
| `_audit_omega_op.sh` | a standalone **diagnostic/audit** job (not part of the main chain) — a template for one-off analysis jobs. |

What to copy from them:
- the `#SBATCH` header block (`--partition=compute_full_node`, `--gpus-per-node`,
  `--account=rrg-aspuru`, `--time`, `%x_%j` logs);
- `module load StdEnv/2023 python/3.11 cuda/12.2 scipy-stack/2024a` + `source $HOME/envs/…/bin/activate`;
- `cd "$SCRATCH/…"` (compute nodes only write to `$SCRATCH`);
- the heredoc + `--dependency` chaining idiom in `regression_extrap.sh`.

See [`../AGENT_BRIEFING.md`](../AGENT_BRIEFING.md) for the full FST workflow.
