"""Compare official GCIVL value eager and JIT execution with identical arrays.

Use a batch and parameter archive from tests/reference_jax.py (GCIVL, hidden
dimensions 8,8, layer_norm=True, encoder=None, at least two updates).
"""
import argparse
import json
import numpy as np
import jax
import flax
from flax.traverse_util import unflatten_dict
from utils.networks import GCValue


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",required=True)
    parser.add_argument("--reference",required=True)
    args=parser.parse_args()
    with np.load(args.batch) as f:
        batch=dict(f)
    with np.load(args.reference) as f:
        arrays=dict(f)
    model=GCValue(hidden_dims=(8,8),layer_norm=True,ensemble=True)
    rows=[]
    for section in ("params","step1/params","step2/params"):
        prefix=section+"/modules_value/"
        params=unflatten_dict({tuple(k[len(prefix):].split("/")):arrays[k] for k in arrays if k.startswith(prefix)})
        inputs=batch["observations"],batch["actor_goals"]
        eager=np.asarray(model.apply({"params":params},*inputs))
        compiled=np.asarray(jax.jit(model.apply)({"params":params},*inputs))
        rows.append(dict(section=section,eager=eager.tolist(),compiled=compiled.tolist(),
                         head_max_abs=np.max(np.abs(eager-compiled),axis=1).tolist()))
    print(json.dumps(dict(jax=jax.__version__,flax=flax.__version__,rows=rows),indent=2))


if __name__=="__main__":
    main()
