# Agent Briefing — Conditional Autoregressive Transformer (Generative Shadow Model)

**Audience:** an AI coding agent (Claude Code) that will work on the *generative
shadow* method in this repository. Read this top-to-bottom before touching code.
It covers (1) the theory & physics, (2) the code map, (3) the Slurm / Trillium
cluster workflow in full detail, (4) transferable lessons from the sister
"regression" project, and (5) how we keep the research log.

> **One-sentence framing.** We are trying to make a *conditional autoregressive
> transformer* generate classical-shadow measurement bitstrings whose temporal
> correlations are faithful enough to recover molecular energy gaps via spectral
> analysis. As of this writing the model minimizes per-token cross-entropy well
> (~0.45 nats) but the synthetic shadows it generates produce **flat spectra with
> no peaks** — that is the central open problem, and it is the reason this method
> is being revived to "catch up" to the direct-regression method that already
> works.

---

## 1. Theory & physics

### 1.1 The scientific goal: fermionic shadow spectroscopy
We want the energy-gap spectrum of small molecules (H₂, H₄) along their
dissociation curve (bond length `R ∈ [0.5, 3.0] Å`). The gaps `E_j − E_0` are the
physical observable (they correspond to electronic excitations / absorption
lines). The pipeline that extracts them:

1. **Prepare** an initial state (Hartree–Fock + symmetry-breaking excitations —
   the symmetry breaking matters; a too-symmetric initial state limits the
   spectral content to a single frequency).
2. **Time-evolve** under the molecular Hamiltonian `H(R)`:
   `|ψ(t)⟩ = e^{−iH(R)t}|ψ₀⟩`, sampled over `t ∈ [0, t_max]` (hundreds of a.u.,
   ~500–1500 time points).
3. **Measure via classical shadows.** Apply a random *matchgate* `U_Q` (a signed
   permutation in the Majorana picture), then computational-basis Z measurements,
   yielding a bitstring `b ∈ {0,1}^n`. Averaging an estimator over many random
   `Q` gives Majorana expectation values `⟨Γ_μ⟩(R, t)`, collected into a signal
   matrix `D(R,t) ∈ ℝ^{K × n_T}` (K observables × n_T times). For H₂, `K=6`; for
   H₄, `K=120` (degree-2 Majorana monomials).
4. **Spectral analysis (Chan et al., arXiv:2312.06992).** Standardize each row of
   `D`, pre-screen rows with a Ljung–Box autocorrelation test (keep rows with
   real temporal signal), form covariance `C = DᵀD`, take its top eigenvectors,
   FFT them → power spectrum `I(E)`. Peaks of `I(E)` sit at the energy gaps.

**Direct shadows** (exact Born-rule sampling) run through this pipeline and
recover gaps cleanly (H₂: peak match to <0.005 Eₕ at most geometries). The
generative model's job is to *replace* the expensive quantum measurements with
learned samples.

### 1.2 What the transformer generates and how it's conditioned
The model is an **autoregressive** distribution over the measurement bitstring,
factorized left-to-right over qubits:

```
p_θ(b | Q, R, t) = ∏_i  p_θ(b_i | b_<i, Q, R, t)
```

- **Tokens** are the per-qubit outcomes `b_i ∈ {0,1}`; a measurement is a length-n
  token sequence wrapped with special `<start>/<end>/<pad>` tokens (two
  tokenization schemes exist, V0 and V1 — see `transformer/utils.py`; the shift
  constants exist so special tokens don't collide with measurement tokens).
- **Conditioning** is the research crux:
  - `R, t` (system parameter + time) enter as global embeddings.
  - `Q` (the random measurement basis) is the **novel** conditioning variable.

### 1.3 The novel contribution vs prior work
Reference: **Wang et al., "Predicting Properties of Quantum Systems with
Conditional Generative Models", arXiv:2211.16943.** Wang conditions on system
parameters `x` only — `p_θ(a | x)` — and the random measurement basis is implicit.
**Our contribution is explicit `Q`-conditioning:** `p_θ(b | Q, x, t)`. The model
must learn how the random matchgate `Q` *transforms* the Born-rule probabilities.
This is strictly harder (the permutation group is large) but is what lets a single
trained model emit shadows for arbitrary measurement settings.

Two conditioning architectures were tried (see the research log):
- **FiLM:** pool `Q` into one vector, broadcast it to all positions via
  scale/shift on the token embeddings. Diagnostics showed the model *does* react
  to `Q` (TVD ≈ 0.19) but with a *distorted, partly inverted* mapping
  (correlation ≈ −0.33). Hypothesis: broadcasting a pooled `Q` destroys the
  position-specific structure (row `i` of `Q` picks which Majorana mode qubit `i`
  measures).
- **Cross-attention:** embed each row of `Q` separately → `(B, 2n, d_model)`, and
  let the token sequence attend to those `Q` embeddings at every decoder layer.
  **Result: no improvement over FiLM** — which is informative: the bottleneck is
  *not* the breadth of the `Q`-conditioning architecture.

The graph-conditioned variant (`gctransformer`, conditions on a coupling graph
via a GCN encoder) is the lineage from Wang's 2D-Heisenberg setting; it is the
most complete training/sampling path in the code and a good reference
implementation even though the molecular work uses global `(R,t)` conditioning.

### 1.4 The known failure mode (read this twice)
The transformer reaches ~0.445 cross-entropy and still produces **flat spectra**.
Diagnosis from the log: cross-entropy is dominated by the *time-averaged*
distribution `p̄(b|Q,R)`, which carries ~80–90% of the probability mass. The
*oscillatory* component — the part driven by the gap frequencies `ω = E_k − E_l`
that spectroscopy needs — is only ~10–20% of the modulation and ≈0.01–0.02 nats
of the loss. So **CE optimization is almost blind to exactly the signal we care
about.** Per-token accuracy and temporal coherence are near-orthogonal
objectives. This is the problem to solve. (It rhymes with the regression
project's biggest bug — see §4.1.)

---

## 2. Code map

Everything is under `models/` (the package root for `from src...` imports; run
Python with `models/` as the working directory). Key locations for THIS method:

| Path | Role |
|---|---|
| `src/models/transformer_core/` | **Single source of truth** for shared transformer blocks (attention, FFN, embeddings, `DecoderLayer`, `Decoder`, `Generator`, `LabelSmoothing`, masking utils). Used by all variants below. |
| `src/models/transformer/transformer.py` | Unconditional autoregressive transformer (baseline). |
| `src/models/transformer/conditional_transformer.py` | Conditional variant (encoder-injected conditioning). Tokenization constants (V0/V1) live in `transformer/utils.py`. |
| `src/models/gctransformer/` | **Graph-conditioned transformer (live generative-shadow model).** `gctransformer.py` is the model; `generate_samples.py` does batched sampling; `sample_structure.py` defines tokens; `loss.py` has the active `KLDivLoss`. |
| `src/models/graph_encoder/` | GCN encoders (`gcn_proj_encoder`, `gcn_encoder`, `gcn_autoencoder`) that turn a coupling graph into the conditioning vector. **Needs `torch_geometric`.** |
| `src/data/loading/` | `DatasetGCTransformer` (loads measurements + coupling graphs, tokenizes), batch generators (`dataloading.py`). Needs `torch_geometric`. |
| `src/data/` | `sample_shadow.py`, `utils.py` — shadow sampling + quantum-chemistry helpers (pyscf/pennylane). |
| `src/properties/` | `correlation.py`, `entropy.py` — property estimators used in evaluation. |
| `src/training/` | `gctransformer_trainer.py` (the trainer), `base_trainer.py`, `utils.py` (LR schedulers, `AverageMeter`, `Logger`). `rydberg_trainers.py` for the Rydberg setting. |
| `constants.py` | `TF_ARCHS` / `GCN_ARCHS` architecture presets, token counts, scheduler names. |
| `heisenberg_train_transformer.py` | **CLI entry point — training.** |
| `heisenberg_sample_transformer.py` | **CLI entry point — sampling from a checkpoint.** |
| `heisenberg_generate_data.py` / `heisenberg_evaluate_properties.py` / `heisenberg_kernel_comparison.py` / `heisenberg_plot_data.py` | datagen / eval / kernel baseline / plotting. |
| `scripts/diagnose_q_dependence.py` | Q-dependence diagnostics (TVD / correlation tests). |
| `slurm/01_*.sh … 05_*.sh` | the cluster pipeline (see §3). |

**Refactor note (important for editing):** the per-model `modules.py`,
`layers.py`, `models.py`, and the shared parts of `utils.py`/`loss.py` in both
`transformer/` and `gctransformer/` are now **thin re-export shims** that import
from `transformer_core`. Edit the building blocks in `transformer_core/` only;
the shims keep legacy import paths (`from src.models.transformer.modules import
MultiHeadAttention`) working. Model-specific code stays put: `KLDivLoss`
(gctransformer), tokenization constants (transformer), `PositionalEncoding2D`
(now in core, used by the 2D-lattice path).

### 2.1 Entry-point usage
```bash
# train (run from models/)
python heisenberg_train_transformer.py \
    --train-size 4x4 --train-samples 1000 --iterations 100 \
    --tf-arch transformer_l4_d128_h4 --gcn-arch gcn_proj_3_16 --seed 0

# sample from the resulting checkpoint
python heisenberg_sample_transformer.py \
    --results-dir <results/.../run_dir> --snapshots 20000 --seed 42
```
Checkpoints land at `<results_dir>/checkpoints/checkpoint_final.pth.tar`; samples
at `<results_dir>/samples/{train,test}/model/...npy`.

---

## 3. Slurm / Trillium workflow — in detail

All heavy compute runs on **Trillium** (SciNet, `trillium-gpu.scinet.utoronto.ca`).
Treat your laptop as the orchestration + analysis box; the cluster does datagen,
training, sampling, eval.

### 3.1 Cluster facts (memorize these)
- **Host:** `aniketrd@trillium-gpu.scinet.utoronto.ca`.
- **Working dir on cluster:** `$SCRATCH/generative-quantum-states` — compute nodes
  can only write to `$SCRATCH`. Every job `cd`s here before running.
- **Account / allocation:** `--account=rrg-aspuru`.
- **Partition:** `--partition=compute_full_node` (you get whole nodes).
- **GPUs:** `--gpus-per-node=4` (full-node jobs grab all 4; code should be happy
  with 1–4 visible GPUs).
- **Python env:** a venv at `$HOME/envs/gqs` ("gqs" = generative quantum states).
  Activate with `source "$HOME/envs/gqs/bin/activate"`.
- **Module stack:** `module load StdEnv/2023 python/3.11 cuda/12.2 scipy-stack/2024a`
  (datagen/eval/plot jobs that don't need CUDA can drop `cuda/12.2`).
- **Env hygiene that prevents "wrong site-packages" bugs:** export
  `PYTHONNOUSERSITE=1` and `unset PYTHONPATH` after activating, so the job uses
  the venv's packages and not stray user-site ones. Also `export
  PYTHONUNBUFFERED=1` so logs stream live into the `.out` file.
- **Mail:** `--mail-type=END,FAIL --mail-user=aniketrd`.

### 3.2 The transformer pipeline (5 stages)
Each stage is its own sbatch script in `slurm/`, parameterized by environment
variables with sane defaults (`VAR=${VAR:-default}`):

| Stage | Script | Time | Key vars | Calls |
|---|---|---|---|---|
| 1. datagen | `01_generate_data.sh` | 2h | `ROWS,COLS,NH_TRAIN,NH_TEST,SHOTS,SEED` | `heisenberg_generate_data.py` |
| 2. train | `02_train_transformer.sh` | 6h | `ROWS,COLS,TRAIN_SAMPLES,ITERATIONS,TF_ARCH,GCN_ARCH,SEED` | `heisenberg_train_transformer.py` |
| 3. sample | `03_sample_transformer.sh` | 2h | `RESULTS_DIR(!),SNAPSHOTS,SEED` | `heisenberg_sample_transformer.py` |
| 4. evaluate | `04_evaluate.sh` | 1h | `RESULTS_DIR(!),SNAPSHOTS,K` | `heisenberg_evaluate_properties.py` |
| 5. plot | `05_plot.sh` | 15m | `ROWS,COLS,SPLIT,MODEL_PROPS_DIR` | `heisenberg_plot_data.py` |

Submit by overriding vars inline:
```bash
ROWS=4 COLS=4 TRAIN_SAMPLES=1000 ITERATIONS=100 sbatch slurm/02_train_transformer.sh
RESULTS_DIR=results/.../run sbatch slurm/03_sample_transformer.sh
```
`RESULTS_DIR` is required for stages 3–4 (`${RESULTS_DIR:?...}` aborts if unset).
Output/error files are named `%x_%j.out` / `%x_%j.err` (jobname_jobid).

### 3.3 Matured conventions worth adopting (from the sister regression project)
The 5 scripts above are simple one-shots. The regression project evolved sturdier
patterns you should reuse when you build new sweeps:
- **Generated per-run scripts.** A driver (`regression_vNN.sh`) writes a
  `slurm/_train_<tag>.sh` / `slurm/_eval_<tag>.sh` per variant and `sbatch`es
  them. The `_`-prefixed generated scripts are **gitignored** (`slurm/_*.sh`);
  the driver is tracked. Don't commit generated scripts.
- **Job chaining.** Submit with `--parsable` to capture the job id, then make eval
  depend on train: `--dependency=afterok:$TRAIN_JOB`. One command submits the
  whole train→eval chain.
- **Steering off bad nodes.** Some GPU nodes are flaky and have crashed evals with
  "No CUDA GPUs are available" — known offenders: **`trig0019`, `trig0034`**.
  Add `--exclude trig0019,trig0034` when a node misbehaves. (The checkpoint
  loader also defensively falls back to CPU if CUDA is unavailable mid-job.)
- **Composable stages.** Drivers take `--train` / `--eval` / `--all` flags so you
  can re-run just the eval on existing checkpoints.
- **Decision rules in the header.** Every driver opens with a comment block:
  *why this run exists, the exact hypothesis, and the numeric decision rule*
  ("if metric X recovers above Y → ship; if it flatlines → it's broken, debug Z").
  Write these; future-you and other agents rely on them.

### 3.4 Getting results back + monitoring
- **Fetch results to the laptop:** `slurm/fetch_results.sh` rsyncs results + logs
  from Trillium. It **excludes `*.h5`** by default (datasets are big and regen-able
  on the cluster); pass `--include-h5` to override. Restrict to one run with
  `--which <token>` (literal substring match, e.g. `--which v17`), add `--logs` to
  also pull logs. Examples:
  ```bash
  bash slurm/fetch_results.sh                 # everything except .h5
  bash slurm/fetch_results.sh --which 4x4 --logs
  ```
- **Watch jobs:** `slurm/tail_jobs.sh` tails running job logs; `squeue -u $USER`,
  `sacct`, and reading `logs/<job>.out` are the staples. `PYTHONUNBUFFERED=1`
  makes the `.out` stream live.
- **Checkpoints / datasets stay on the cluster.** They're gitignored locally
  (`/results/`, `*.h5`). Fetch only the small artifacts (eval JSON, plots,
  history) for analysis.

### 3.5 Quirks / gotchas checklist
- Compute nodes can't write outside `$SCRATCH` — always `cd "$SCRATCH/generative-quantum-states"`.
- Forgetting `unset PYTHONPATH` / `PYTHONNOUSERSITE=1` → mysterious wrong-package
  imports. Always include them.
- `torch_geometric` is required for the GCN encoder and graph dataloaders; a
  local box without it can still import the pure-transformer modules but not the
  graph path. Don't "fix" an import error by deleting code — check whether it's
  just a missing optional dep.
- Datasets are regenerated, not version-controlled — if a result looks off,
  confirm which dataset tag it used.

---

## 4. Transferable lessons from the regression project

The sister project (direct observable regression) is *further along* and already
recovers spectra. Its hard-won lessons — some method-agnostic, some by analogy:

### 4.1 Optimize/monitor the metric that is the actual deliverable — not a proxy
This is the **single most important lesson**, and it is *exactly* this method's
open problem. In regression, training logged a **cross-observable** correlation
(~0.95, healthy) while the scientific target was **per-observable temporal**
Pearson (~0.32, broken). The healthy proxy hid a total collapse for weeks. For
the transformer: **cross-entropy is the proxy; spectral-peak recovery / temporal
coherence is the deliverable.** Do not trust CE. Build a standalone eval that runs
the *full* shadow→FFT→peak pipeline on generated samples and reports peak match,
and watch *that*. Consider adding an auxiliary training loss aligned to temporal
correlation (the regression project added an explicit temporal-correlation loss
once it realized CE-style losses were blind to it).

### 4.2 A train-vs-eval gap is a red flag, not a curiosity
When validation looks great but a standalone eval is bad, suspect (a) a
metric mismatch (you're measuring different things) or (b) an eval-path bug
(standardization/inputs applied differently than in training). Reconcile them
before believing either number.

### 4.3 Stratify by physical regime; pool seeds
Never report a single aggregate. The regression aggregate (0.32) hid that short-R
was 0.02 and long-R was 0.58. Report **per-regime** (here: lattice size / coupling
strength / bond length bin) and **seed-pooled over ≥2 seeds**, and report the seed
spread. A seed-fragile result is not a result.

### 4.4 Build diagnostics that *decompose* the failure
A single scalar can't tell you *why* something failed. The regression project's
`composition_diagnostic` split each prediction into amplitude-envelope vs
phase/frequency error and immediately localized the failure to specific heads.
Build the analog here: decompose generated-shadow quality into time-averaged
distribution fidelity vs oscillatory/temporal fidelity (the log already identifies
that split as the crux).

### 4.5 Watch for loss explosions; clip when unsure
Removing gradient clipping on the assumption "this architecture is inherently
stable" backfired in regression (`train_mse → 1e5`, corrupting the delicate
heads). If training shows blow-ups, add `clip_grad_norm_`. Cheap insurance.

### 4.6 Honest baselines
A baseline must genuinely train (not flatline to ~0 correlation) to be credible to
reviewers — "works but worse" is a result; "zero" reads as a broken pipeline. Keep
the comparison clean: change one variable at a time.

### 4.7 Commit load-bearing source, even mid-exploration
The regression architecture sat **uncommitted for weeks**; when an older run
needed its exact source, it was unrecoverable. Commit the model/trainer/data code
on a branch as you go (scaffolding/throwaway scripts can stay uncommitted, but
*source the science depends on* must be in git).

### 4.8 The bar to clear
The direct-regression method already recovers H₂ peaks to <0.005 Eₕ and gets
strong per-bin temporal Pearson at R ≥ 1.5 Å. **That is the benchmark this
generative method must catch up to.** Frame experiments around closing that gap.

---

## 5. How to keep the research log

We keep a single chronological journal (in the sister repo it's
`research-logs/architecture-log.md`; create the equivalent here). It is the
project's memory — write it for an agent (or human) who picks up cold. Match this
format exactly.

### 5.1 Format
- **Entry header:** `M/DD — terse title` (month/day, no year, em-dash, 4–8 words).
  e.g. `4/2 — wang et al. comparison + next steps`. Prose is lowercase, terse.
- **Open with a one-sentence executive summary** of the finding or the reason for
  the session.
- **Body = 3–7 labelled subsections**, each `**fix N: descriptive title**` or
  `**hypothesis:** / **diagnosis:** / **decision:**`, with the *physics/architecture
  rationale*, what changed, and results.
- **End with concrete next steps:** the exact `sbatch`/`bash` command, a new config
  to add, or a numeric decision rule.

### 5.2 Conventions
- **Bold** marks critical findings / decision triggers / surprises
  (`**synthetic shadows do not match**`).
- `backticks` for every file path, function, class, config key, CLI flag.
- `$...$` inline LaTeX for physical quantities (`$\omega_{kl}=E_k-E_l$`),
  `$$...$$` for key equations.
- **Metrics** as 2–3 sig figs (`pearson 0.51`, `range_ratio ≈ 0.95`); per-geometry
  results as markdown tables (`R (Å) | exact gap (E_h) | model peak | δ`).
- **Versions** as `v1, v2, …`; run tags as `molecule-observable-config`
  (`h2-k1-500sh`).
- **End substantive code entries with a `files:` line** listing touched modules.
- **Cite commands in place**, with the full `--time`/flags and a one-line note on
  the compute budget / parallelization.

### 5.3 When & why to log
- **When:** at every meaningful checkpoint — a bug fixed, a hypothesis tested, an
  architecture changed, a sweep launched, a result read, a session closed. Cadence
  is roughly per experiment-cycle (datagen→train→sample→eval ≈ many hours), so
  daily-to-every-few-days during active work.
- **Why:** the log is *why we did things*, not just what. Capture the hypothesis
  and the decision rule **before** you see results, then the outcome and the call.
  This is what lets a fresh agent avoid re-running dead ends — the regression
  project's log is the only reason its failures (256-way classifier, FiLM vs
  cross-attention) didn't get repeated.
- **What:** rationale > narration. Record the negative results explicitly ("no
  improvement over FiLM" is a load-bearing finding). Always note the next concrete
  action.

### 5.4 Entry template
```markdown
M/DD — <terse title>

<one-sentence executive summary of the finding / session purpose>

**hypothesis:** <what you expected and why>

**fix 1: <title>**
<physics/architecture rationale; what changed; result with numbers>
files: `path/one.py`, `path/two.py`

**diagnosis / result:**
<what the numbers showed; a table if per-geometry>

**decision / next:**
<the call, and the exact command or config for the next run>
`ROWS=4 COLS=4 ITERATIONS=200 sbatch slurm/02_train_transformer.sh`
```

---

### TL;DR for the incoming agent
1. The method generates shadow bitstrings autoregressively, conditioned on the
   random basis `Q` (our novel bit) + `(R,t)`; goal is faithful temporal
   correlations → energy-gap spectra.
2. It currently fails the *only* metric that matters (spectral peaks) while looking
   fine on cross-entropy — fix that gap; CE is a trap (see §4.1).
3. Edit shared blocks in `transformer_core/`; `transformer/` & `gctransformer/`
   re-export from it.
4. Compute is on Trillium (`$SCRATCH/generative-quantum-states`, `gqs` venv,
   `rrg-aspuru`, `compute_full_node`, 4 GPUs); fetch small artifacts home with
   `fetch_results.sh`; avoid nodes `trig0019/trig0034`.
5. Keep the research log in the `M/DD — title` format; record hypotheses and
   decision rules, not just narration.
