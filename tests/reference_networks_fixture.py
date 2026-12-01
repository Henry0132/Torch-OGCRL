"""Export actual v1.2.1 Flax parameters, outputs and gradients for network tests.

Run in the reference verification Python with the official impls on PYTHONPATH.
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict

from utils.encoders import GCEncoder, ImpalaEncoder
from utils.networks import GCActor, GCBilinearValue, GCIQEValue, GCMRNValue, GCValue


def export(output_path):
    rng = np.random.default_rng(23)
    obs = rng.normal(size=(4, 5)).astype(np.float32)
    goal = rng.normal(size=(4, 5)).astype(np.float32)
    actions = rng.uniform(-1, 1, size=(4, 2)).astype(np.float32)
    images = rng.uniform(0, 255, size=(4, 8, 7, 3)).astype(np.float32)
    image_goals = rng.uniform(0, 255, size=images.shape).astype(np.float32)

    def encoder():
        return ImpalaEncoder(stack_sizes=(4, 8), num_blocks=1, mlp_hidden_dims=(12,), layer_norm=False)

    def norm_encoder():
        return ImpalaEncoder(stack_sizes=(4, 8), num_blocks=1, mlp_hidden_dims=(12,), layer_norm=True)

    def goal_encoder():
        return GCEncoder(concat_encoder=encoder())

    def actor_outputs(module, params, s, g, a):
        d = module.apply({'params': params}, s, g, temperature=.6)
        return d.mode(), d.scale_diag, d.log_prob(a)

    def value_outputs(module, params, s, g, a):
        return module.apply({'params': params}, s, g, a)

    def bilinear_outputs(module, params, s, g, a):
        return module.apply({'params': params}, s, g, actions=a, info=True)

    def phi_outputs(module, params, s, g, a):
        return module.apply({'params': params}, s, g, is_phi=True)

    # Explicit overlapping endpoints and tied maximal components plus broadcasting.
    x = np.array([[[0., 1., 0., 1.]], [[0., 2., 0., 2.]]], np.float32)
    y = np.array([[[2., 3., 2., 3.], [3., 4., 3., 4.]]], np.float32)
    cases = [
        ('state_actor_const', GCActor((12, 8), 2, const_std=True), obs, goal, actions, actor_outputs),
        ('state_actor_learned', GCActor((12, 8), 2, const_std=False), obs, goal, actions, actor_outputs),
        ('state_actor_dependent', GCActor((12, 8), 2, state_dependent_std=True), obs, goal, actions, actor_outputs),
        ('visual_actor', GCActor((12, 8), 2, const_std=False, gc_encoder=goal_encoder()), images, image_goals,
         actions, actor_outputs),
        ('state_value', GCValue((12, 8), ensemble=True), obs, goal, actions, value_outputs),
        ('visual_value', GCValue((12, 8), ensemble=True, gc_encoder=goal_encoder()), images, image_goals,
         actions, value_outputs),
        ('visual_bilinear', GCBilinearValue((12, 8), 4, ensemble=True, state_encoder=encoder(), goal_encoder=encoder()),
         images, image_goals, actions, bilinear_outputs),
        ('visual_bilinear_norm_stress',
         GCBilinearValue((12, 8), 4, ensemble=True, state_encoder=norm_encoder(), goal_encoder=norm_encoder()),
         images, image_goals, actions, bilinear_outputs),
        ('iqe', GCIQEValue((8,), 4, dim_per_component=2), x, y, None, phi_outputs),
        ('mrn', GCMRNValue((8,), 4), x, y, None, phi_outputs),
    ]

    all_arrays = {}
    for i, (name, module, inputs, targets, a, forward) in enumerate(cases):
        args = (jnp.asarray(inputs), jnp.asarray(targets))
        original_seed = {'visual_bilinear_norm_stress': 6, 'iqe': 7, 'mrn': 8}
        key = jax.random.PRNGKey(original_seed.get(name, i))
        if name in ('iqe', 'mrn'):
            params = module.init(key, *args, is_phi=True).get('params', {})
        elif 'actor' in name:
            params = module.init(key, *args)['params']
        else:
            params = module.init(key, *args, a)['params']

        def loss(p, s, g):
            output = forward(module, p, s, g, a)
            components = output if isinstance(output, tuple) else (output,)
            # Include all returned components in a single scalar derivative.
            return sum((index + 1) * arr.mean() for index, arr in enumerate(components)), components

        (scalar, outputs), (param_grads, input_grad, goal_grad) = jax.value_and_grad(
            loss, argnums=(0, 1, 2), has_aux=True)(params, *args)
        arrays = dict(obs=inputs, goal=targets, loss=scalar, obs_grad=input_grad, goal_grad=goal_grad)
        if a is not None:
            arrays['actions'] = a
        arrays.update({f'output/{j}': arr for j, arr in enumerate(outputs)})
        for group, tree in (('params', params), ('grads', param_grads)):
            arrays.update({f"{group}/{'/'.join(path)}": arr for path, arr in flatten_dict(tree).items()})
        all_arrays.update({f'{name}/{name_in_case}': np.asarray(value) for name_in_case, value in arrays.items()})
    np.savez(output_path, **all_arrays)


if __name__ == '__main__':
    export(sys.argv[1])
