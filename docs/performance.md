# Training throughput and parallel evaluation

## CUDA updates

All six agents pack a float32 NumPy training batch into one pinned CPU buffer and
copy it to CUDA once. Their update methods keep scalar metrics as tensors, then
transfer one detached vector for logging after the optimizer/target updates. CPU,
mixed-dtype, and already-tensor batches retain the original conversion fallback,
as do uint8 visual batches. Public loss methods still return Python float metrics
by default.

The fast training calls disable PyTorch Normal argument/sample validation, which
otherwise reads scalar validity results back from CUDA. Default public loss calls
and rollout distributions retain their checks. Nonfinite intermediate training
values can therefore appear in logged metrics instead of immediately raising a
Normal validation error; this change does not add a new finite-value scan each step.

These are scheduling and transfer changes. They do not change batch size, loss
equations, gradient paths, learning rates, Adam, target-update order, initialization,
normalization, or floating-point precision. In particular, this contribution keeps
the upstream HIQL numerical conventions at `68c81a4`; it does not introduce a
separate numerical-alignment or algorithm change.

### Measured throughput

Measured on 2026-09-15 with RTX 4090, PyTorch 2.2.2, FP32, TF32 disabled, batch 1024,
one CPU thread, and actual `antmaze-giant-navigate-v0` data. Two other GPU jobs remained
present. Each configuration had three warmup updates and twenty synchronized timed
updates per round; original/current/current/original rounds were alternated within
the same process. The table averages each implementation's two round medians.

| Agent | Original ms/update | Current ms/update | Ratio |
|---|---:|---:|---:|
| GCBC | 42.28 | 3.67 | 11.53x |
| GCIVL | 63.91 | 4.44 | 14.38x |
| GCIQL | 82.45 | 5.34 | 15.45x |
| HIQL | 94.21 | 10.27 | 9.17x |
| QRL | 90.62 | 20.95 | 4.33x |
| CRL | 82.80 | 9.75 | 8.49x |

Timings include goal sampling, data transfer, forward/backward, optimizer/target
updates, and metric collection. They exclude loading, evaluation, and saving.
Shared GPU scheduling makes repeated synchronizations particularly expensive;
these short measurements are not a dedicated-GPU benchmark or a guaranteed speedup
on another workload. No JAX timing or long-run success-rate claim is made here.
[Raw timing and five-update equivalence results](../benchmarks/results/2026-09-15-rtx4090.json).

Reproduce a current-code measurement without saving checkpoints:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python benchmarks/training_throughput.py --agents hiql \
  --steps 20 --warmup 3 --output /tmp/hiql-throughput.json
```

For an original/current comparison, also pass `--reference-root` pointing to a
pristine checkout of upstream commit `68c81a4a971d8be1a136c276324e06942936ba4a`.
The script loads its original agent implementations and restores their original
per-field batch conversion. Five same-batch updates precede timing and compare all
network parameters and metrics. All six agents matched exactly in the recorded run.

## Parallel evaluation

`eval.num_envs=N` uses up to N spawned CPU environment workers. The parent process
owns one policy model, batches observations/goals from active environments, and
routes each returned action to its worker. Episodes may terminate at different
times; finished slots receive new jobs without stepping completed episodes.
The pool closes workers on success or error, with bounded waits and termination/
kill fallbacks for unresponsive workers.

```bash
python main.py --config configs/hiql.yaml \
  env_name=antmaze-giant-navigate-v0 agent.discount=0.995 \
  eval.num_envs=8 eval.num_episodes=50 eval.seed=0 \
  eval.plot_value_map=false
```

The same flag works for GCBC, GCIVL, GCIQL, QRL, and CRL. `eval.num_envs=1` keeps
serial evaluation. No new dependency or model copy per worker is needed.

- Parallel evaluation supports floating state vectors and continuous vector actions;
  frame stacking, visual encoders, and video episodes are rejected in this mode.
- `eval.worker_timeout` defaults to 120 seconds per worker response. Failures identify
  the worker and phase; timeouts remain `TimeoutError`.
- The base evaluation seed defaults to the training seed in parallel mode. Episode
  seeds are `base + (task_id - 1) * num_episodes + episode_index`, with zero-based
  episode indices. Workers seed Python, NumPy, the action space, and environment reset.
- For seeded serial comparisons, explicitly set the same `eval.seed` with
  `eval.num_envs=1`. Without that override, legacy serial reset behavior is preserved.
  Serial video seeds are allocated after all ordinary evaluation seeds, so video
  episodes cannot overlap another task's evaluation episodes.
- Deterministic policies with matched episode seeds are tested against serial
  action routing and success aggregation. Batched floating-point evaluation and
  stochastic policies may produce different trajectories/RNG consumption; do not
  infer bitwise or final-score equivalence from using the same seed.
- Evaluation can change RNG consumption relative to serial training runs. Use one
  fixed evaluation protocol across methods when comparing learning curves.

For programmatic use, `evaluate_parallel(agent, config, task_infos)` returns task
statistics, episode seeds, completed episodes, environment-step and policy-call
counts, and elapsed time. Optional `save_trajectories` and an `on_episode` callback
stream completed trajectory records; no per-step arrays are retained by default.

## Verification

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m unittest discover -s tests
```

The suite covers thirteen seeded configurations (including AWR/DDPGBC, learned
standard deviations, and QRL MRN) against initialization and three-update fixtures
generated from pristine upstream. CUDA tests check input/logging transfer counts
and compare legacy versus packed transfers. Real spawned-worker tests cover all
six policy interfaces, episode seeds, action noise, incomplete batches,
termination/truncation, worker failures, serial video seeds, and timeout cleanup
including a worker that ignores SIGTERM. CUDA tests skip when CUDA is unavailable;
the SIGTERM-specific case skips on non-POSIX systems.

A real `main.py` smoke run on `antmaze-giant-navigate-v0` also completed ten HIQL
updates and two evaluation episodes using two CPU workers. This checks the CLI,
dataset, policy, environment, and CSV logging integration; ten updates are not
enough to assess policy quality.

The reference fixture is generated from synthetic small batches and small network
configurations, not trained task checkpoints. Its generator requires the unchanged
upstream commit and refuses to overwrite it from modified agent code. Short update
equivalence is evidence for the implementation, not a proof of equal long-training
success rates under every hardware and evaluation configuration.
