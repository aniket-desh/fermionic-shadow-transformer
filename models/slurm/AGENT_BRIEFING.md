# Trillium workflow — agent briefing

How to run this project's experiments on **Trillium** (SciNet / the Digital Research
Alliance of Canada GPU cluster). Written to be followed by a human *or* an agent: every
command is copy-paste, and §10 is an agent operating guide.

This is the **operational HPC** companion to the science-focused
[`/BRIEFING.md`](../../BRIEFING.md) (theory + code map) and the quick-start in
[`README.md`](README.md). It documents the workflow against the scripts that actually
exist in this folder and fills the gaps the quick-start referenced.

> **Compute profile.** Two kinds of stages: **GPU** (transformer training + sampling —
> torch + PyTorch-Geometric on 4× GPU) and **CPU** (shadow data generation, evaluation,
> plotting — PennyLane / numpy / scipy). The pipeline chains them.

---

## 0. TL;DR

```bash
# on your Mac (repo root)
bash models/slurm/deploy.sh                 # rsync code -> $SCRATCH on Trillium
# on Trillium (ssh in first)
cd $SCRATCH/generative-quantum-states
bash models/slurm/setup_env.sh              # one-time: venv + deps
bash models/slurm/run_all.sh 4 4            # submit datagen -> train (chained)
squeue --me                                 # watch
# on your Mac, when done
bash models/slurm/fetch_results.sh          # pull results back
```

---

## 1. Trillium in one screen

- **Login:** `ssh aniketrd@trillium-gpu.scinet.utoronto.ca` (SSH key uploaded via
  [CCDB](https://ccdb.alliancecan.ca) → My Account → SSH Keys). Login nodes are for
  editing, submitting, and small tests — **not** heavy compute.
- **GPU node** (`--partition=compute_full_node`): 4× GPUs + up to 192 CPU cores. The
  cluster guideline is **1 GPU per 4 CPUs**; a whole node is 4 GPUs.
- **Allocation / account:** `#SBATCH --account=rrg-aspuru` (the group RAP). If a job is
  rejected with an account error, list yours with
  `sacctmgr show associations user=aniketrd` and set the right `--account`.
- **Scheduler:** Slurm — `sbatch`, `squeue`, `scancel`, `sacct`.

---

## 2. Filesystems (the one rule that bites)

- **`$HOME`** — code, the Python **virtualenv** (`$HOME/envs/gqs`), dotfiles. Backed up,
  small. **Not writable from compute nodes.**
- **`$SCRATCH`** — **the only filesystem writable from compute nodes.** All jobs run here
  (`$SCRATCH/generative-quantum-states`), all outputs (`results/`, `logs/`) land here.
  Large and fast, but **purged** — pull anything you want to keep back to your Mac.

So: **venv in `$HOME`, run everything from `$SCRATCH`, fetch results to your laptop.**

---

## 3. First-time setup (once)

1. **SSH key** → upload to CCDB (above). Access can take up to a day to propagate
   (`"User not known to scheduler"` = not propagated yet).
2. **Deploy the code** (from your Mac, repo root):
   ```bash
   bash models/slurm/deploy.sh
   ```
   rsyncs the repo to `$SCRATCH/generative-quantum-states/` (the only writable FS on
   compute nodes).
3. **Build the environment** (on Trillium, after deploy):
   ```bash
   cd $SCRATCH/generative-quantum-states
   bash models/slurm/setup_env.sh          # module load + python -m venv $HOME/envs/gqs + pip install
   ```
   Compute nodes have no outbound internet on some clusters — build the env on a **login
   node**.

Every job script then does, internally:
```bash
module load StdEnv/2023 python/3.11 cuda/12.2 scipy-stack/2024a
source "$HOME/envs/gqs/bin/activate"
cd "$SCRATCH/generative-quantum-states"
```

---

## 4. The pipeline (5 chained Slurm jobs)

| # | Script | What it does | Resources |
|---|--------|--------------|-----------|
| 1 | `01_generate_data.sh` | coupling graphs + exact diag + matchgate-shadow sampling | CPU, 2 h |
| 2 | `02_train_transformer.sh` | GCN encoder + autoregressive transformer training | **1 GPU** + 4 CPU, 6 h |
| 3 | `03_sample_transformer.sh` | generate ~20k shadow samples from the trained model | **1 GPU** + 4 CPU, 2 h |
| 4 | `04_evaluate.sh` | correlation matrices + entanglement entropy via shadows | CPU, 1 h |
| 5 | `05_plot.sh` | correlation heatmaps + RMSE (paper Fig. 3 style) | CPU, 15 min |

- **Config is by env var:** e.g. `ROWS=3 COLS=3 sbatch models/slurm/01_generate_data.sh`;
  `TRAIN_SAMPLES`, `ITERATIONS`, `TF_ARCH`, `GCN_ARCH`, `SEED` on stage 2; `SNAPSHOTS` on 3.
- **Stages 1→2 chain automatically** (via `run_all.sh`, using `--dependency`).
- **Stages 3–5 need `RESULTS_DIR`** = the stage-2 output directory (printed when training
  finishes), e.g. `RESULTS_DIR=results/heisenberg/4x4/... sbatch models/slurm/03_sample_transformer.sh`.

**Second track — hydrogen chains.** `models/h4_experiment.py` trains a conditional
transformer on **Pauli**-shadow distributions of linear H-chains (H4/H6/H8) conditioned on
bond length `R`, with a direct-shadow baseline. Run it as its own GPU job (same header as
stage 2, point the `python` line at `h4_experiment.py`).

---

## 5. Submit & chain

```bash
# datagen -> train, chained (ROWS COLS):
bash models/slurm/run_all.sh 4 4

# manual chaining is just:
jid=$(sbatch --parsable models/slurm/01_generate_data.sh)
sbatch --dependency=afterok:$jid models/slurm/02_train_transformer.sh

# a single stage with overrides:
ROWS=3 COLS=3 sbatch models/slurm/01_generate_data.sh
```
For a fuller parameterized + chained orchestrator (flag parsing, heredoc `#SBATCH`
headers, `--dependency`), see [`examples/regression_extrap.sh`](examples/regression_extrap.sh).

---

## 6. Monitor

```bash
squeue --me                                             # or: squeue -u aniketrd
tail -f $SCRATCH/generative-quantum-states/logs/*_<jobid>.out
bash models/slurm/tail_jobs.sh <jobid> [<jobid> ...]    # cat .out+.err for a set of jobs
```

## 7. Fetch results (on your Mac)

```bash
bash models/slurm/fetch_results.sh                # all tags, skips big *.h5
bash models/slurm/fetch_results.sh --which v17    # just one run's dirs+logs
bash models/slurm/fetch_results.sh --include-h5   # include datasets
```

## 8. Stop / clean up

```bash
squeue -u aniketrd          # what's running
scancel -u aniketrd         # cancel ALL your jobs   (or scancel <jobid>)
```
Closing the SSH session does **not** cancel jobs — `scancel` first if you want them stopped.

---

## 9. Helper scripts in this folder

| Script | Runs on | Purpose |
|---|---|---|
| `deploy.sh` | Mac | rsync repo → `$SCRATCH/generative-quantum-states/` (`--run` to also submit) |
| `setup_env.sh` | Trillium (login) | `module load` + `python -m venv $HOME/envs/gqs` + `pip install` |
| `run_all.sh ROWS COLS` | Trillium | submit stage 1 → 2 chained; print the 3–5 command with `RESULTS_DIR` |
| `01_…05_….sh` | Trillium (sbatch) | the pipeline stages |
| `fetch_results.sh` | Mac | rsync results/logs back |
| `tail_jobs.sh` | Trillium | dump `.out`+`.err` for a list of job ids |
| [`examples/`](examples/) | — | reference `sbatch` patterns from the sister regression project (a chained orchestrator, datagen/eval/audit jobs) — copy the structure, swap in FST's stages |

---

## 10. Agent operating guide

- **Never run heavy compute on a login node.** Everything real goes through `sbatch`.
- **Submit:** `sbatch script.sh` → `Submitted batch job <jobid>` (`--parsable` for just the id).
- **Poll:** `squeue --me`; done when it leaves the queue. Poll ~30–60 s, don't hard-spin.
- **Outcome:** `sacct -j <jobid> --format=JobID,JobName,State,Elapsed,ExitCode`
  (`COMPLETED`+`0:0` = success; `FAILED`/`TIMEOUT`/`OUT_OF_MEMORY` say what to fix).
- **Logs:** `$SCRATCH/generative-quantum-states/logs/<name>_<jobid>.{out,err}` (jobs write
  `%x_%j.out`; check the script's `--output`).
- **Chaining:** stage 3 can't start until stage 2's `RESULTS_DIR` exists — either use
  `--dependency=afterok:<jid>` or wait for stage 2 to complete, read the printed
  `RESULTS_DIR`, then submit 3–5 with it set.
- **Only `$SCRATCH` is writable on compute nodes** — a job that writes to `$HOME` fails.
- **Fetch before it's purged:** pull results to the Mac (`fetch_results.sh`) after a run.
- **Common failures:** account not propagated (wait); wrong `RESULTS_DIR` (stages 3–5);
  wrote to `$HOME` from a compute node; env not built (`setup_env.sh`).

---

## 11. Notes / gotchas

- The pipeline scripts live in `models/slurm/` and call `heisenberg_*.py` — confirm your
  `$SCRATCH/generative-quantum-states` layout matches what `deploy.sh` sends (see that
  script's header; adjust the `cd`/`WORKDIR` in the stage scripts if your checkout keeps
  the `.py` files under `models/`).
- `--account=rrg-aspuru` **is** set in the stage scripts (an earlier README note said it
  was removed — that's stale).
- GPU jobs request 1 GPU + 4 CPU; CPU-only stages request a full node.
- Env: `StdEnv/2023 python/3.11 cuda/12.2 scipy-stack/2024a` + the venv at `$HOME/envs/gqs`.
