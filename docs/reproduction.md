# OGBench v1.2.1 reproduction

## Reference and scope

The algorithm reference is [OGBench v1.2.1](https://github.com/seohongpark/ogbench/tree/v1.2.1/impls), commit `1d4140997f60c52c6fb0702ec100dc988b18c548`. We source-aligned the six continuous-action agents, their networks/encoders, compact goal datasets, evaluation and release hyperparameters. Limited cross-framework numerical validation and short training checks have been completed; some strict elementwise comparisons remain outside tolerance. Full million-update, multi-seed benchmark reproduction is pending. As checked on December 2, 2026, upstream master at `6eda27402c69681cfe584cc9f3a3fe2a24ec9163` had an identical `impls/` tree. The environment runtime uses OGBench 1.2.1. Paper scores can depend on the original experiment version and are not asserted here.

## Algorithm alignment

- GCIVL uses two independently parameterized value heads, a twin target, the target-min expectile advantage, individual TD residuals and mean-head AWR advantage. Default expectile is 0.9.
- GCIVL, GCIQL and HIQL update targets from the online parameters preceding Adam. HIQL's shared goal representation stays online; the target value and visual state encoder are independent.
- Hidden and output kernels use Flax-equivalent fan-average variance scaling. Actor final kernel variance scale 0.01 maps to Xavier gain 0.1. Lazy kernels initialize on materialization. GELU approximation and LayerNorm epsilon follow the reference.
- Visual observations are NHWC, with SAME pooling (including even volumes), channel-last flattening and shared ensemble encoders. The two value heads still have independent MLP parameters. QRL uses broadcast-capable IQE, stable sort and equal-maximum gradient sharing; its duplicate initialization pass is removed.
- GCIQL/QRL/CRL AWR and DDPG+BC branches retain reference objectives. Actor DDPG gradients flow through actions while critic/value/dynamics parameters are frozen for that branch. Existing numerical clamps for zero norms and normalization denominators are documented deviations at degenerate inputs.
- Compact goal relabeling retains the reference NumPy draw sequence, including the augmentation probability draw when p_aug=0. State data rewards/masks are stored in float32. Valid indices avoid crossing episode boundaries.

Legacy single-value GCIVL checkpoints and visual twin checkpoints with separate encoders have different parameter trees. Load the checkpoints with the code version that created them. New checkpoints preserve model, optimizers, configuration and steps.

## Run the official task settings

```bash
conda env create -f environment.yml
conda activate ogcrl
python main.py --config configs/gciql.yaml --official env_name=pointmaze-medium-navigate-v0
python main.py --config configs/hiql.yaml --official env_name=cube-single-play-v0
```

`--official` applies the 82 continuous environments and 492 agent/task combinations extracted from the pinned `impls/hyperparameters.sh`. The original YAML is the algorithm default; explicit CLI overrides take precedence over the release profile. The resolved configuration is persisted. Visual profiles include their encoder, training budget, batch size, augmentation and representation settings. The launcher continues to accept ordinary YAML/overrides without the flag.

The release profile enables checkpoints, evaluation after the initial update and each evaluation interval, and CPU evaluation where specified. Rendering videos and value maps is optional. For repeatable paired resets, add `eval.seed=0`. This is a local evaluation extension. When unset, resets use the original environment behavior. The framework-specific initializers and action RNGs are not elementwise matched by the seed. Logging retains aggregated training metrics; unlike official JAX, the ordinary PyTorch loop does not log a sampled validation loss at each logging interval, and its evaluation does not consume a JAX actor RNG draw. Consequently long-run sampling streams are not claimed identical across frameworks.

## Installation and entrypoint validation

All three dependency manifests now pin Gymnasium 1.1.1, MuJoCo 3.1.6 and
dm_control 1.0.20, the versions used for the PyTorch baseline validation.
A fresh Python 3.9 install with the previous open-ended simulator constraints
selected MuJoCo 3.5.0 from a source distribution and failed to build without
`MUJOCO_PATH`. With the validated simulator versions supplied as constraints,
Gymnasium 0.29.1 did run the sampled PointMaze, AntMaze, HumanoidMaze and Cube
reset/step probes; it is pinned to 1.1.1 for consistency with the tested
runtime, not because 0.29.1 is universally incompatible.

The `--official` release table is now a package resource,
`offline_gcrl/ogbench_v1.2.1.yaml`. Its contents are unchanged, and the 492
continuous-agent reference commands still match. The previous wheel omitted
the table and its installed entrypoint failed with `FileNotFoundError` outside
the repository. The corrected wheel contains the resource; users still supply
their algorithm YAML through `--config`. In a new Python 3.9.21 CPU virtual
environment, regular wheel installation and editable installation both passed
`pip check`. Repo-local, installed wheel and editable entrypoints each ran one
real PointMaze GCIQL update, one evaluation episode and checkpoint saving.
Both installed entrypoints ran from a directory outside the repository; their
resolved configurations had the release alpha of 0.003 and honored the
explicit episode-count override. Fresh wheel environment probes also passed
PointMaze, AntMaze, HumanoidMaze, Cube and visual AntMaze resets and steps.
These are installation checks, not benchmark runs.

Both Conda environment files were created from scratch in separate prefixes.
On Python 3.9.23, they installed PyTorch 2.2.2+cpu and 2.2.2+cu121 respectively,
NumPy 1.26.4 and the pinned simulator dependencies. Both passed `pip check`,
the ordinary PyTorch suite and real PointMaze, AntMaze and Cube reset/step
probes. The fresh CUDA environment also ran one real GCIQL training update
on the RTX 4090, CPU evaluation and checkpoint saving. Linux is the tested
platform; macOS MPS behavior has not been validated in this study.

To reproduce the installed entrypoint check with a fresh environment name:

```bash
conda env create -f environment_cpu.yml -n ogcrl-install-check
conda activate ogcrl-install-check
repo="$PWD"  # run from the repository root
work=$(mktemp -d)
python -m pip wheel --no-deps -w "$work" .
python -m pip install "$work"/*.whl
cp configs/gciql.yaml "$work/gciql.yaml"
cd "$work"
offline-gcrl-train --config gciql.yaml --official env_name=pointmaze-medium-navigate-v0 \
  device=cpu agent.batch_size=8 train.train_steps=1 train.log_interval=1 \
  train.eval_interval=1 eval.num_tasks=1 eval.num_episodes=1 eval.seed=0
python -m pip install -e "$repo"
# The same command now uses the editable package.
```

## Numerical validation

Run the PyTorch suite without JAX installed:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
```

The optional cross-framework tests invoke the official JAX source in a separate interpreter. Install reference dependencies in a separate environment, leaving PyTorch unchanged. Tests map Dense kernels by transpose, conv HWIO to OIHW, biases/LN/scalars by their parameter identities, and split Flax ensemble kernels along the ensemble dimension. Shared encoders and target trees are mapped explicitly. They compare reference forward values, log probabilities, individual losses, gradients and optimizer/target state over repeated updates. Fixed deterministic actor branches or supplied external action noise are used when the distributions sample. FP32 strict elementwise criteria are generally atol=1e-5, rtol=1e-4; errors outside them are retained.

```bash
git clone --branch v1.2.1 --depth 1 https://github.com/seohongpark/ogbench.git /tmp/ogbench-v1.2.1
export OGBENCH_REFERENCE=/tmp/ogbench-v1.2.1
export OGBENCH_JAX_PYTHON=/path/to/jax-env/bin/python
export OGBENCH_REAL_DATASET=pointmaze-medium-navigate-v0
export OGBENCH_REAL_VISUAL_DATASET=visual-antmaze-medium-navigate-v0
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl python -m unittest discover -s tests -v
```

Reference validation used the actual tag source with JAX 0.6.2, Flax 0.10.7, Optax 0.2.6 in a separate environment. An additional JAX 0.4.30 diagnostic exhibited eager/JIT differences on identical twin-value parameters; those discrepancies are noted in the numerical evidence. Equivalent initializer distributions do not imply equal random initial weights. Near-zero gradient differences can produce observable Adam parameter differences because the optimizer epsilon is 1e-8. CUDA convolution accumulation differences also remain under the existing TF32 settings.

## Performance protocol

`python -m experiments.benchmark_metrics --output outputs/metrics-performance.json` measures two logging paths with the same corrected algorithms, sampling stream, 25 warmup updates, 100 synchronized timed updates and three repeats. Per-scalar mode transfers each metric separately; deferred mode accumulates detached tensors on device until the logging boundary. Both share the current non-blocking batch transfers and FP32 training settings.

Shared RTX 4090, PyTorch 2.2.2 CUDA 12.1, PointMaze medium, batch 1024. Medians under the observed concurrent GPU load.

| Agent | Per-scalar updates/s | Deferred updates/s | Deferred samples/s | ms/update | Peak MiB | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| GCBC | 49.46 | 60.19 | 61638 | 16.61 | 39.41 | 1.217 |
| GCIVL | 46.57 | 55.90 | 57241 | 17.89 | 93.80 | 1.200 |
| GCIQL | 34.00 | 39.23 | 40173 | 25.49 | 145.12 | 1.154 |
| HIQL | 24.32 | 24.68 | 25271 | 40.52 | 158.77 | 1.015 |
| QRL | 23.65 | 23.50 | 24063 | 42.55 | 306.51 | 0.994 |
| CRL | 30.44 | 30.21 | 30935 | 33.10 | 212.93 | 0.992 |

These measurements isolate the logging path, not the algorithm changes. Other GPU workloads create timing variance, and not every agent showed a measured speedup. The final run projects approximately 48.9 GPU-hours for the six million-step training loops, excluding evaluation. Earlier measurements under a different concurrent load projected 40 hours; both illustrate the resource gap.

## Runtime differences and strict numerical results

The PyTorch runtime on this server was Python 3.9.21, PyTorch 2.2.2/CUDA 12.1,
NumPy 1.26.4, Gymnasium 1.1.1, MuJoCo 3.1.6 and OGBench 1.2.1. The reference
JAX test process used Python 3.10.19, JAX 0.6.2, Flax 0.10.7, Optax 0.2.6,
NumPy 2.2.6, Gymnasium 1.2.2 and MuJoCo 3.3.7, with the actual v1.2.1 source
directory overriding the separately installed OGBench 1.2.0 package.
The numeric fixed-batch comparisons use identical arrays, independent of
MuJoCo simulation. Online comparisons use the same OGBench source and paired
reset procedure, but simulator/library versions are not identical.

Starting from mapped official parameters, three-step fixed-batch tests were
run on state and visual inputs across all agents. Synthetic cases use small
networks to exercise branches; real PointMaze and cached visual AntMaze
batches are separate tests (the latter use an IMPALA debug encoder).
Learned and fixed standard deviations, AWR/DDPG+BC and IQE/MRN variants,
HIQL representation gradient switches and checkpoint round trips are tested.
Gradients use the reference noise for reparameterized stochastic policies.
The optimizer's Adam epsilon remains unchanged. Exact action-clipping
boundary gradients use minimum/maximum, matching JAX's half-gradient at ±1.

The strict criteria are not met by every case. GCIQL real state cases
showed near-zero-gradient-induced Adam differences despite matching
forward/loss/gradient tolerances; several visual cases have backend
convolution or accumulated floating-point differences. CPU re-alignment
of parameters and Adam moments at each update separates accumulated error
from a single step. GCBC/QRL/CRL also compare the optimizer with identical
official input gradients. An isolated gradient accumulation diagnostic
recomputed first-convolution weight gradients on CPU from the unchanged
CUDA activation and cotangent and substantially reduced the CUDA residual.
These observations do not establish elementwise equivalence for all
possible inputs.

Remaining differences include evaluation RNG/video behavior described above,
finite-clamped zero norms, positive temperature floor for deterministic
Gaussian action mode, and framework arithmetic/precision. FP32, TF32, AMP
and deterministic runtime flags were not changed to force parity.

### Real PointMaze fixed-batch result

Maximum absolute differences over the three sequential mapped updates. The published tests use strict elementwise tolerance. Absolute maxima alone do not determine pass/fail, because the allowed error also depends on the reference magnitude.

| Agent | Device | Forward | Loss¹ | Gradient | Online params | Target params | Strict |
|---|---|---:|---:|---:|---:|---:|---|
| GCBC | cpu | 1.91e-06 | 7.15e-07 | 7.63e-06 | 5.96e-08 | — | pass |
| GCBC | cuda | 1.91e-06 | 7.15e-07 | 7.63e-06 | 5.96e-08 | — | pass |
| GCIVL | cpu | 7.75e-06 | 5.25e-06 | 2.48e-05 | 1.51e-06 | 1.49e-08 | pass |
| GCIVL | cuda | 6.79e-06 | 3.34e-06 | 1.91e-05 | 1.51e-06 | 1.49e-08 | pass |
| GCIQL | cpu | 9.54e-07 | 1.43e-06 | 2.38e-06 | 3.96e-05 | 1.19e-07 | fail |
| GCIQL | cuda | 1.91e-06 | 9.54e-07 | 2.38e-06 | 3.96e-05 | 1.19e-07 | fail |
| HIQL | cpu | 1.07e-06 | 1.43e-06 | 3.81e-06 | 9.18e-06 | 4.5e-11 | pass |
| HIQL | cuda | 1.43e-06 | 2.86e-06 | 6.68e-06 | 9.18e-06 | 9.31e-10 | pass |
| QRL | cpu | 1.91e-06 | 3.05e-05 | 1.52e-06 | 1.13e-07 | — | pass |
| QRL | cuda | 2.38e-06 | 3.05e-05 | 1.75e-06 | 1.13e-07 | — | pass |
| CRL | cpu | 1.19e-06 | 3.58e-07 | 1.43e-06 | 4.47e-07 | — | pass |
| CRL | cuda | 9.54e-07 | 2.38e-07 | 1.01e-06 | 4.47e-07 | — | pass |

¹ Loss comparisons include auxiliary loss/metric scalars where collected by the TD comparison. Fixed-batch results are on small mapped networks and a real dataset sample, distinct from full-size online benchmark policies. Dataset sampling and augmentation comparisons used an independent official process, identical raw arrays and RNG state, and passed.

The final CPU optional reference suite (39 tests, one optional diagnostic
skipped) reproduced the same ten strict failing subcases as the prior suite:
nine TD cases and one real-pixel QRL case. The final real-state CPU/CUDA check
again failed strictly for GCIQL on both devices. The ordinary PyTorch suite
is separate: 38 tests, 25 passed and 13 optional reference checks skipped.
No tolerance was changed after these failures. These limitations are retained
in tests, rather than marking the comparisons as universally passing.

### GCIQL identical-reference-gradient Adam isolation

To isolate optimizer arithmetic from model differentiation, we reused the
failing real PointMaze validation fixture (seed 0, batch 8, hidden dimensions
8, 8, alpha 0.003). For each of the three reference updates, we used the same
archived JAX gradient, exact mapped pre-update online parameters, Adam first
and second moments and update count. A separate call to the official
`TrainState.apply_gradients` supplies the Optax result for those exact inputs;
we do not assume the independently compiled full agent update used the same
gradient. The PyTorch optimizer is the actual agent's Adam, with its existing
FP32 settings, epsilon and hyperparameters. The native forward, backward,
update and target-network comparisons remain unchanged.

Maximum absolute errors across the three individually aligned optimizer
updates (strict criteria: atol=1e-5, rtol=1e-4):

| Device | Online parameters | Adam first moment | Adam second moment | Strict |
|---|---:|---:|---:|---|
| CPU | 5.96e-08 | 1.19e-07 | 1.49e-08 | pass |
| CUDA | 5.96e-08 | 1.19e-07 | 0 | pass |

The isolated official Adam result and its native online update differ by at
most 2.91e-10 on this fixture. In contrast, the native PyTorch/JAX trajectory
still differs by up to 3.96e-05 on each device. For example, the second update
of `critic.q1.value.net.0.bias[2]` on CPU has gradients 2.38e-07 (PyTorch) and
1.36e-07 (JAX). Both fit the gradient absolute tolerance, but the difference
is appreciable relative to the near-zero gradient. Adam normalization and
accumulation of the moments make these differences visible in the updates.
The isolation results support the diagnosis that native gradients and their
accumulation, rather than different Adam update rules, account for the strict
failure on this batch. They do not establish numerical equivalence for all
batches or remove any native failure.

Reproduce this diagnostic with the pinned reference checkout and interpreter
configured above:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl \
  OGBENCH_REAL_DATASET=pointmaze-medium-navigate-v0 PYTHONPATH=.:tests \
  python -m unittest test_td_reference.TDReferenceTest.test_gciql_identical_reference_gradient_adam -v
```

## Limited-budget online comparison

One seed (0), PointMaze medium, 5,000 training updates, batch 1024, release
hyperparameters, temperatures 0, 50 episodes per task, all five tasks, first
and final checkpoints evaluated. Independent framework initialization with
paired reset seeds. The JAX run uses actual v1.2.1 agent and optimizer code;
a local wrapper disables external logging and pairs the evaluation resets.
The official evaluator's CPU per-step overhead constrained the completed JAX
comparison to GCBC. No result was selected by performance.

| Framework | Agent | Step 1 | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 | Final total | Training s (Torch) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch | GCBC | 0/250 | 3/50 | 37/50 | 33/50 | 0/50 | 1/50 | 74/250 (29.6%) | 86.3 |
| PyTorch | GCIVL | 0/250 | 0/50 | 41/50 | 0/50 | 0/50 | 0/50 | 41/250 (16.4%) | 98.6 |
| PyTorch | GCIQL | 0/250 | 0/50 | 0/50 | 0/50 | 0/50 | 14/50 | 14/250 (5.6%) | 103.6 |
| PyTorch | HIQL | 0/250 | 50/50 | 50/50 | 0/50 | 0/50 | 50/50 | 150/250 (60.0%) | 176.6 |
| PyTorch | QRL | 0/250 | 50/50 | 50/50 | 24/50 | 47/50 | 50/50 | 221/250 (88.4%) | 215.1 |
| PyTorch | CRL | 0/250 | 3/50 | 31/50 | 0/50 | 0/50 | 28/50 | 62/250 (24.8%) | 135.5 |
| JAX | GCBC | 12/250 | 20/50 | 26/50 | 19/50 | 0/50 | 12/50 | 77/250 (30.8%) | — |

The 5,000-update outcomes are a limited-budget validation of executable
training and evaluation. They are not official million-update benchmark
reproductions or comparisons with paper scores. Full 1,000,000-step
PointMaze runs, the other five long-budget JAX comparators, AntMaze and Cube
benchmark training remain pending.

Use the matching official settings for full PyTorch experiments:

```bash
for algo in gcbc gcivl gciql hiql qrl crl; do
  python main.py --config "configs/$algo.yaml" --official env_name=pointmaze-medium-navigate-v0 seed=0 eval.seed=0
done
```

For the bounded paired comparison, set `STUDY_DIR`, `PYTHON`,
`OGBENCH_REFERENCE`, and `OGBENCH_JAX_PYTHON`, then run
`bash experiments/run_pointmaze_comparison.sh 5000` from the Torch repository.
The script schedules all six paired runs; this session completed the six
Torch runs and only the first JAX run. The evaluation seed is a documented
local extension to the release protocol. No paper performance comparison is
implied by these numbers.

All six final Torch checkpoints were independently reconstructed, loaded
strictly and checked on real PointMaze actions. Separately, each of the
six agents completed 100 real-data updates (batch 1024) with the release
profiles on AntMaze medium and Cube single, followed by one finite
environment transition. These twelve smoke cases are not benchmark
reproductions.
