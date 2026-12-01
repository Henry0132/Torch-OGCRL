"""Explicit PyTorch parameter mapping for optional official JAX reference tests."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn


def leaf_mapping(torch_prefix, jax_prefix, kind="dense", head=None):
    first = "scale" if kind == "norm" else "kernel"
    transform = "identity" if kind == "norm" else kind
    return {
        torch_prefix + ".weight": (jax_prefix + "/" + first, head, transform),
        torch_prefix + ".bias": (jax_prefix + "/bias", head, "identity"),
    }


def mlp_mapping(torch_prefix, jax_prefix, mlp, head=None):
    mapping = {}
    dense_index = norm_index = 0
    for index, layer in enumerate(mlp.net):
        path = torch_prefix + f".net.{index}"
        if isinstance(layer, nn.Linear):
            mapping.update(leaf_mapping(path, jax_prefix + f"/Dense_{dense_index}", head=head))
            dense_index += 1
        elif isinstance(layer, nn.LayerNorm):
            mapping.update(leaf_mapping(path, jax_prefix + f"/LayerNorm_{norm_index}", kind="norm", head=head))
            norm_index += 1
    return mapping


def impala_mapping(torch_prefix, jax_prefix, encoder):
    mapping = {}
    for index, stack in enumerate(encoder.stacks):
        path = torch_prefix + f".stacks.{index}"
        jpath = jax_prefix + f"/stack_blocks_{index}"
        mapping.update(leaf_mapping(path + ".conv_in", jpath + "/Conv_0", "conv"))
        for block, _ in enumerate(stack.blocks):
            for conv in range(2):
                mapping.update(leaf_mapping(path + f".blocks.{block}.{conv}",
                                            jpath + f"/Conv_{2 * block + conv + 1}", "conv"))
    mapping.update(mlp_mapping(torch_prefix + ".mlp", jax_prefix + "/MLP_0", encoder.mlp))
    if getattr(encoder, "output_norm", None) is not None:
        mapping.update(leaf_mapping(torch_prefix + ".output_norm", jax_prefix + "/LayerNorm_0", "norm"))
    return mapping


def gc_encoder_mapping(torch_prefix, jax_prefix, gc_encoder):
    mapping = {}
    if gc_encoder is not None:
        for key in ("state_encoder", "goal_encoder", "concat_encoder"):
            encoder = getattr(gc_encoder, key)
            if encoder is not None and hasattr(encoder, "stacks"):
                mapping.update(impala_mapping(torch_prefix + "." + key, jax_prefix + "/" + key, encoder))
    return mapping


def actor_mapping(torch_prefix, jax_prefix, actor):
    mapping = mlp_mapping(torch_prefix + ".backbone", jax_prefix + "/actor_net", actor.backbone)
    mapping.update(leaf_mapping(torch_prefix + ".mean", jax_prefix + "/mean_net"))
    if actor.state_dependent_std:
        mapping.update(leaf_mapping(torch_prefix + ".log_std", jax_prefix + "/log_std_net"))
    elif not actor.const_std:
        mapping[torch_prefix + ".log_std_parameter"] = (jax_prefix + "/log_stds", None, "identity")
    mapping.update(gc_encoder_mapping(torch_prefix + ".gc_encoder", jax_prefix + "/gc_encoder", actor.gc_encoder))
    return mapping


def array_for(archive, section, name, mapping):
    path, head, transform = mapping[name]
    array = archive[section + "/" + path]
    if head is not None:
        array = array[head]
    if transform == "dense":
        array = array.T
    elif transform == "conv":
        array = array.transpose(3, 2, 0, 1)
    return array


def load_parameters(agent, archive, mapping):
    parameters = dict(agent.networks.named_parameters())
    assert parameters.keys() == mapping.keys(), (parameters.keys() - mapping.keys(), mapping.keys() - parameters.keys())
    reference_paths = {name.removeprefix("params/") for name in archive if name.startswith("params/")}
    mapped_paths = {path for path, _, _ in mapping.values()}
    assert reference_paths == mapped_paths, (reference_paths - mapped_paths, mapped_paths - reference_paths)
    with torch.no_grad():
        for name, param in parameters.items():
            arr = array_for(archive, "params", name, mapping)
            assert arr.shape == param.shape, (name, arr.shape, param.shape)
            param.copy_(torch.as_tensor(arr.copy(), device=param.device, dtype=param.dtype))


def reference_available():
    return bool(os.environ.get("OGBENCH_REFERENCE") and os.environ.get("OGBENCH_JAX_PYTHON"))


def run_reference(name, batch, config, steps=3, *, isolate_adam=False):
    with tempfile.TemporaryDirectory(prefix="ogbench-parity-") as path:
        folder = Path(path)
        np.savez_compressed(folder / "batch.npz", **{k: np.asarray(v) for k, v in batch.items()})
        (folder / "config.json").write_text(json.dumps(config))
        executable = os.environ["OGBENCH_JAX_PYTHON"]
        ref = Path(os.environ["OGBENCH_REFERENCE"])
        sha = subprocess.check_output(["git", "-C", str(ref), "rev-parse", "HEAD"], text=True).strip()
        if sha != "1d4140997f60c52c6fb0702ec100dc988b18c548":
            raise ValueError(f"Expected OGBench v1.2.1 reference checkout, got {sha}")
        env = dict(os.environ, JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1",
                   PYTHONPATH=os.pathsep.join((str(ref / "impls"), str(ref))))
        command = [executable, str(Path(__file__).with_name("reference_jax.py")),
                   "--agent", name, "--batch", str(folder / "batch.npz"),
                   "--config", str(folder / "config.json"), "--output", str(folder / "ref.npz"),
                   "--steps", str(steps)]
        if isolate_adam:
            command.append("--isolate-adam")
        subprocess.run(command, env=env, check=True)
        with np.load(folder / "ref.npz", allow_pickle=False) as result:
            return dict(result)
