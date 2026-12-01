# Torch-OGCRL

`Torch-OGCRL` is a PyTorch-first codebase for offline goal-conditioned reinforcement learning on [OGBench](https://github.com/seohongpark/ogbench).

The design goal is not "put five paper names behind one flag." The goal is to keep the parts that truly should be shared shared, while preserving the algorithm-specific details that actually matter for reproduction:

- `GCBC`, `GCIVL`, `GCIQL`, `CRL`, and `QRL` share a flat goal-conditioned batch schema.
- `HIQL` needs a different hierarchical batch schema and should not be force-fit into the same training target contract.
- OGBench reproduction depends as much on goal sampling and task evaluation semantics as it does on the agent loss itself.

## Status

This codebase currently provides:

- A PyTorch training loop wired to OGBench.
- OGBench-compatible flat and hierarchical goal relabeling datasets.
- Shared modules for actors, value functions, bilinear critics, and quasimetric value parameterizations.
- Agent implementations for `GCBC`, `GCIVL`, `GCIQL`, `HIQL`, `QRL`, and `CRL`.

The current scope is continuous-control first. Discrete-action support is intentionally left out of the first cut because it adds branching in several agents but is not required for the main OGBench offline GCRL setting.

## Reference and benchmark settings

The six continuous-action implementations have been source-aligned with OGBench
v1.2.1, commit `1d4140997f60c52c6fb0702ec100dc988b18c548`. The optional release
profiles apply the official task-specific arguments to each algorithm's YAML
before explicit CLI overrides.

```bash
python main.py --config configs/gciql.yaml --official env_name=pointmaze-medium-navigate-v0
```

The profile covers all 82 continuous-control environments in the release,
including the visual training budgets and encoders. It enables checkpoint
saving and the release evaluation schedule. The resolved config is saved with
each run. The default PointMaze seed-0 budget is 1,000,000 updates with 50
episodes per evaluation task.

See [reproduction and verification](docs/reproduction.md) for parameter
mapping tests against the actual JAX source, measured training throughput,
remaining numerical limitations and benchmark status. Limited cross-framework
numerical validation is complete; some strict elementwise comparisons still
fail. Full million-update, multi-seed benchmark reproduction remains pending.
Old single-head GCIVL and separate-encoder visual twin checkpoints require
their original code version.

## Installation

The tested runtime is Python 3.9 on Linux. There are two supported installation workflows.

### Option 1: Repo-local development with Conda

Create the `ogcrl` environment and work directly in this repository:

```bash
conda env create -f environment.yml
conda activate ogcrl
```

After activation, you can run the repo directly from the root directory:

```bash
python main.py --config configs/hiql.yaml env_name=antmaze-large-navigate-v0
```

This workflow does not require `pip install -e .`. It is the simplest option if you want to edit the code in place and launch experiments from the repo root.

Notes:

- `environment.yml` is OGBench-focused and does not include old D4RL or CleanDiffuser-specific dependencies.
- The environment is intentionally pip-heavy: Conda provides the base Python environment, and most runtime packages are installed through pip.
- For CPU wheels, use `conda env create -f environment_cpu.yml`. On CPU, set `device=cpu`. On macOS, `device=mps` can be used if available; this backend has not been validated here.
- The runtime uses the validated OGBench 1.2.1, Gymnasium 1.1.1, MuJoCo 3.1.6 and dm_control 1.0.20 versions.

### Option 2: Package install

If you want to install this repo as a package and use the console entry point, run:

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e .[wandb,dev]
```

This installs the runtime dependencies declared in `pyproject.toml` and exposes
the `offline-gcrl-train` command. A regular (non-editable) install with
`pip install .` also works. The release profile used by `--official` is bundled
with the package. From outside the repository, supply the path to your
algorithm YAML explicitly:

```bash
offline-gcrl-train --config /path/to/configs/gciql.yaml --official env_name=pointmaze-medium-navigate-v0
```

Value-map rendering requires Matplotlib, which can be installed separately.
Set `eval.plot_value_map=false` to disable it.

## Quick Start

The primary launcher is the root-level `main.py`.

Recommended commands:

- Repo-local: `python main.py ...`
- Installed console alias: `offline-gcrl-train ...`

There is no separate `train.py`, and there is no `offline_gcrl.main` module entry point. If you are working directly in the repository, use `python main.py ...`.

Train `GCBC` on an OGBench task:

```bash
python main.py --config configs/gcbc.yaml env_name=antmaze-large-navigate-v0
```

Equivalent installed form:

```bash
offline-gcrl-train --config configs/gcbc.yaml env_name=antmaze-large-navigate-v0
```

Swap the algorithm config:

```bash
python main.py --config configs/gciql.yaml env_name=antmaze-large-navigate-v0
python main.py --config configs/gcivl.yaml env_name=antmaze-large-navigate-v0
python main.py --config configs/hiql.yaml env_name=antmaze-large-navigate-v0
python main.py --config configs/qrl.yaml env_name=antmaze-large-navigate-v0
python main.py --config configs/crl.yaml env_name=antmaze-large-navigate-v0
```

### Command-Line Overrides

Configs are regular YAML files under `configs/`, and you can override any field from the command line with `key=value` syntax.

Examples:

```bash
python main.py --config configs/qrl.yaml env_name=antmaze-large-navigate-v0
python main.py --config configs/qrl.yaml train.train_steps=100000 eval.num_episodes=20 device=cuda
python main.py --config configs/gcivl.yaml logging.use_wandb=true
python main.py --config configs/gcbc.yaml "model.actor_hidden_dims=[256, 256, 256]"
python main.py --config configs/hiql.yaml "eval.gaussian=null"
```

Override rules:

- Nested fields use dots, for example `train.train_steps=100000`.
- Values are parsed as YAML, so numbers, booleans, `null`, and lists all work.
- In PowerShell, values with brackets or spaces should be quoted.

## Repository Layout

```text
main.py             repo-local training launcher
configs/            algorithm configs and sweep overrides
offline_gcrl/
  agents/           algorithm implementations
  config.py         YAML loading and command-line overrides
  dataset.py        OGBench-compatible replay and goal relabeling datasets
  envs.py           OGBench environment helpers and evaluation
  networks.py       shared encoders, actors, critics, and value functions
```

## Reproduction Notes

- We mirror OGBench's compact dataset assumption and infer `next_observations` when needed.
- Goal sampling follows the reference JAX implementation: current-state, same-trajectory, and random-goal mixtures with optional geometric sampling.
- `HIQL` uses separate low-level and high-level actor supervision targets.
- `QRL` includes both IQE and MRN quasimetric value parameterizations, plus the optional latent dynamics term for `ddpgbc`.

## Roadmap

- Add experiment manifests for standard OGBench sweeps.
- Extend state and visual numerical reference coverage.
- Add checkpoint resume tooling and complete full-budget benchmark runs.
