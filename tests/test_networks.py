import math
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from offline_gcrl.networks import (
    GCActor, GCEncoder, GCIQEValue, GCMRNValue, ImpalaEncoder, LengthNormalize,
    MLP, ResnetStack, TwinGCBilinearCritic, TwinGCValue,
)


class NetworkTests(unittest.TestCase):
    def test_lazy_initialization_and_actor_scale(self):
        torch.manual_seed(0)
        actor = GCActor([32], 4, const_std=False)
        obs, goal = torch.ones(3, 7), torch.ones(3, 7)
        dist = actor(obs, goal)
        hidden, final = actor.backbone.net[0], actor.mean
        for layer, scale in ((hidden, 1.0), (final, .01)):
            bound = math.sqrt(6 * scale / (layer.in_features + layer.out_features))
            self.assertLessEqual(layer.weight.abs().max().item(), bound)
            self.assertGreater(layer.weight.abs().max().item(), bound * .8)
            torch.testing.assert_close(layer.bias, torch.zeros_like(layer.bias), atol=0, rtol=0)
        torch.testing.assert_close(dist.scale_diag, torch.ones(3, 4), atol=0, rtol=0)
        before = {name: param.clone() for name, param in actor.named_parameters()}
        actor(obs, goal)
        for name, param in actor.named_parameters():
            torch.testing.assert_close(param, before[name], atol=0, rtol=0)

    def test_conv_and_norm_initialization(self):
        torch.manual_seed(1)
        encoder = ImpalaEncoder(stack_sizes=(4, 8), num_blocks=2, mlp_hidden_dims=(10,), layer_norm=True)
        encoder(torch.rand(2, 8, 7, 3))
        for module in encoder.modules():
            if isinstance(module, nn.Conv2d):
                receptive = math.prod(module.kernel_size)
                bound = math.sqrt(6. / (receptive * (module.in_channels + module.out_channels)))
                self.assertLessEqual(module.weight.abs().max().item(), bound)
                self.assertGreater(module.weight.abs().max().item(), .75 * bound)
                torch.testing.assert_close(module.bias, torch.zeros_like(module.bias), atol=0, rtol=0)
            elif isinstance(module, nn.LayerNorm):
                torch.testing.assert_close(module.weight, torch.ones_like(module.weight), atol=0, rtol=0)
                torch.testing.assert_close(module.bias, torch.zeros_like(module.bias), atol=0, rtol=0)

    def test_mlp_gelu_layer_norm(self):
        mlp = MLP([7], activate_final=True, layer_norm=True)
        x = torch.randn(4, 3)
        actual = mlp(x)
        h = F.gelu(F.linear(x, mlp.net[0].weight, mlp.net[0].bias), approximate='tanh')
        expected = F.layer_norm(h, (7,), eps=1e-6)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_same_pooling_even_and_odd(self):
        stack = ResnetStack(1, 0)
        for h, w in ((4, 6), (5, 7), (5, 4)):
            x = -torch.arange(h*w, dtype=torch.float32).reshape(1,1,h,w) - 1
            stack(x)
            with torch.no_grad():
                stack.conv_in.weight.zero_()
                stack.conv_in.weight[0,0,1,1] = 1
                stack.conv_in.bias.zero_()
            expected = F.max_pool2d(F.pad(x, (w%2, 1, h%2, 1), value=-torch.inf), 3, 2)
            torch.testing.assert_close(stack(x), expected, atol=0, rtol=0)

    def test_impala_channel_last_and_leading_dims(self):
        encoder = ImpalaEncoder(stack_sizes=(4,), num_blocks=0, mlp_hidden_dims=(8,), layer_norm=False)
        x = torch.arange(2*6*5*3,dtype=torch.float32).reshape(2,6,5,3)
        y = encoder(x)
        with torch.no_grad():
            h = encoder.stacks[0](x.permute(0,3,1,2) / 255.)
            expected = encoder.mlp(F.relu(h).permute(0,2,3,1).reshape(2,-1))
        torch.testing.assert_close(y, expected, atol=0, rtol=0)
        torch.testing.assert_close(encoder(x.reshape(1,2,6,5,3)), y.unsqueeze(0))
        torch.testing.assert_close(encoder(x[0]), y[0])

    def test_channel_normalization(self):
        encoder = ImpalaEncoder(stack_sizes=(4,), num_blocks=0, mlp_hidden_dims=(6,), layer_norm=True)
        x = torch.arange(2*5*7*2, dtype=torch.float32).reshape(2,5,7,2)
        y = encoder(x)
        h = F.relu(encoder.stacks[0](x.permute(0,3,1,2)/255)).permute(0,2,3,1)
        expected = encoder.mlp(F.layer_norm(h, (4,), eps=1e-6).reshape(2,-1))
        torch.testing.assert_close(y, expected)

    def test_shared_encoder_and_combined_gc_encoder(self):
        def encode():
            return nn.Linear(3, 4)
        twin = TwinGCBilinearCritic([4], 2, state_encoder_factory=encode, goal_encoder_factory=encode)
        obs, goal = torch.rand(3, 3), torch.rand(3, 3)
        calls = []
        twin.state_encoder.register_forward_hook(lambda *args: calls.append(1))
        v, phi, psi = twin(obs, goal, info=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(v.shape, (2,3))
        self.assertEqual(phi.shape, (2,3,2))
        self.assertFalse(twin.q1.state_encoder)
        self.assertFalse(twin.q2.state_encoder)
        twin_v = TwinGCValue([4], gc_encoder_factory=lambda: GCEncoder(concat_encoder=nn.Linear(6, 4)))
        calls = []
        twin_v.gc_encoder.register_forward_hook(lambda *args: calls.append(1))
        self.assertEqual(len(twin_v(obs, goal)), 2)
        self.assertEqual(len(calls), 1)
        encoder = GCEncoder(state_encoder=nn.Identity(), concat_encoder=nn.Identity())
        torch.testing.assert_close(encoder(obs, goal), torch.cat((obs, obs, goal), -1))
        torch.testing.assert_close(encoder(obs, goal, goal_encoded=True), torch.cat((obs, goal), -1))

    def test_iqe_broadcast_and_tied_max_gradients(self):
        value = GCIQEValue([8], 4, dim_per_component=2)
        x = torch.tensor([[[0., 1., 0., 1.]], [[0., 2., 0., 2.]]], requires_grad=True)
        y = torch.tensor([[[2., 3., 2., 3.], [3., 4., 3., 4.]]])
        v = value(x,y,is_phi=True)
        self.assertEqual(v.shape, (2,2))
        x_exp, y_exp = torch.broadcast_tensors(x,y)
        torch.testing.assert_close(v, value(x_exp, y_exp, is_phi=True))
        v.sum().backward()
        torch.testing.assert_close(x.grad[..., :2], x.grad[..., 2:])

    def test_length_normalize_zero_guard(self):
        x = torch.zeros(2, 3)
        self.assertTrue(torch.isfinite(LengthNormalize()(x)).all())


class ReferenceNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        from pathlib import Path
        import subprocess
        import tempfile
        import numpy as np

        reference = os.environ.get('OGBENCH_REFERENCE')
        jax_python = os.environ.get('OGBENCH_JAX_PYTHON')
        if not reference or not jax_python:
            raise unittest.SkipTest('Set OGBENCH_REFERENCE and OGBENCH_JAX_PYTHON to run pinned cross-framework checks')
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        fixture = Path(cls.temp.name) / 'reference.npz'
        env = dict(os.environ, JAX_PLATFORMS='cpu', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', PYTHONPATH=str(Path(reference) / 'impls'))
        subprocess.run([jax_python, str(Path(__file__).with_name('reference_networks_fixture.py')), str(fixture)],
                       env=env, check=True)
        cls.fixture = np.load(fixture)
        cls.addClassCleanup(cls.fixture.close)

    def test_aligned_forward_and_gradients(self):
        import os
        import json
        from reference_alignment import array_for, actor_mapping, gc_encoder_mapping, impala_mapping, mlp_mapping

        def encoder():
            return ImpalaEncoder(stack_sizes=(4, 8), num_blocks=1, mlp_hidden_dims=(12,), layer_norm=False)

        def norm_encoder():
            return ImpalaEncoder(stack_sizes=(4, 8), num_blocks=1, mlp_hidden_dims=(12,), layer_norm=True)

        def goal_encoder():
            return GCEncoder(concat_encoder=encoder())

        cases = {
            'state_actor_const': lambda: GCActor((12,8),2,const_std=True),
            'state_actor_learned': lambda: GCActor((12,8),2,const_std=False),
            'state_actor_dependent': lambda: GCActor((12,8),2,state_dependent_std=True),
            'visual_actor': lambda: GCActor((12,8),2,const_std=False,gc_encoder=goal_encoder()),
            'state_value': lambda: TwinGCValue((12,8)),
            'visual_value': lambda: TwinGCValue((12,8),gc_encoder_factory=goal_encoder),
            'visual_bilinear': lambda: TwinGCBilinearCritic((12,8),4,state_encoder_factory=encoder,goal_encoder_factory=encoder),
            'visual_bilinear_norm_stress': lambda: TwinGCBilinearCritic((12,8),4,state_encoder_factory=norm_encoder,
                                                                     goal_encoder_factory=norm_encoder),
            'iqe': lambda: GCIQEValue((8,),4,dim_per_component=2),
            'mrn': lambda: GCMRNValue((8,),4),
        }
        from offline_gcrl.utils import set_seed
        set_seed(0)
        results = {}
        strict_failures = []
        for device in ('cpu','cuda') if torch.cuda.is_available() else ('cpu',):
            for name, make_module in cases.items():
                with self.subTest(device=device, case=name):
                    ref = lambda key: self.fixture[f'{name}/{key}']
                    tensor = lambda arr: torch.as_tensor(arr.copy(),device=device)
                    obs, goal = [tensor(ref(k)).requires_grad_() for k in ('obs','goal')]
                    actions = tensor(ref('actions')) if name not in ('iqe','mrn') else None
                    net = make_module().to(device)
                    if 'actor' in name:
                        forward = lambda: (lambda dist: (dist.mode(),dist.scale_diag,dist.log_prob(actions)))(net(obs,goal,temperature=.6))
                    elif 'bilinear' in name:
                        forward = lambda: net(obs,goal,actions=actions,info=True)
                    elif 'value' in name:
                        forward = lambda: (torch.stack(net(obs,goal,actions),0),)
                    else:
                        forward = lambda: (net(obs,goal,is_phi=True),)
                    with torch.no_grad():
                        forward()
                    if 'actor' in name:
                        mapping = actor_mapping('', '', net)
                    elif 'bilinear' in name:
                        mapping = {}
                        for head_index, head in enumerate(('q1','q2')):
                            for component in ('phi','psi'):
                                mapping.update(mlp_mapping(f'{head}.{component}',component,
                                                           getattr(getattr(net,head),component),head=head_index))
                        for encoder_name in ('state_encoder','goal_encoder'):
                            enc = getattr(net,encoder_name)
                            if enc is not None:
                                mapping.update(impala_mapping(encoder_name,encoder_name,enc))
                    elif 'value' in name:
                        mapping = gc_encoder_mapping('gc_encoder','gc_encoder',net.gc_encoder)
                        for head_index,head in enumerate(('q1','q2')):
                            mapping.update(mlp_mapping(f'{head}.value','value_net',getattr(net,head).value,head=head_index))
                    elif 'iqe' == name:
                        mapping = {'alpha.value':('alpha/value',None,'identity')}
                    else:
                        mapping = {}
                    mapping = {k.lstrip('.'):(path.lstrip('/'),idx,kind) for k,(path,idx,kind) in mapping.items()}

                    params = dict(net.named_parameters())
                    # Validate coverage of the initialized, active network.
                    self.assertEqual({m[0] for m in mapping.values()},
                                     {k.removeprefix(f'{name}/params/') for k in self.fixture
                                      if k.startswith(f'{name}/params/')})
                    active_params = {k for k in params if name not in ('iqe','mrn') or not k.startswith('phi.')}
                    self.assertEqual(set(mapping), active_params)
                    def mapped(section, parameter_name):
                        return array_for(self.fixture, f'{name}/{section}',parameter_name,mapping)
                    with torch.no_grad():
                        for parameter_name in mapping:
                            params[parameter_name].copy_(tensor(mapped('params',parameter_name)))
                    outputs = forward()
                    scalar = sum((index+1)*arr.mean() for index,arr in enumerate(outputs))
                    scalar.backward()
                    error = {'strict_failures': []}
                    def compare(group, actual, expected, parameter_name=None):
                        expected = tensor(expected) if not isinstance(expected,torch.Tensor) else expected.to(device)
                        if expected.shape != actual.shape:
                            expected = torch.broadcast_to(expected, actual.shape)
                        difference = (actual.detach()-expected).abs()
                        error[group] = max(error.get(group,0.),float(difference.max()))
                        # Pre-established strict tolerances apply to all tensors.
                        # Report every failure before returning a nonzero test status.
                        bad = difference > 1e-5+1e-4*expected.abs()
                        if bool(bad.any()) or not bool(actual.detach().isfinite().all()):
                            failure = dict(parameter=parameter_name, group=group,
                                           max_abs=float(difference.max()), violating=int(bad.sum()))
                            if parameter_name and '.stacks.' in parameter_name:
                                # Tensor-normalized diagnostics for known conv accumulation /
                                # precision differences, never an alternate acceptance rule.
                                target_norm = float(expected.double().norm())
                                failure['relative_l2'] = (float(difference.double().norm()) / target_norm
                                                          if target_norm > 0 else None)
                                if device == 'cuda' and torch.backends.cudnn.allow_tf32:
                                    failure['tf32_resolution'] = 2.0**-10
                                failure['expected_max_abs'] = float(expected.abs().max())
                            error['strict_failures'].append(failure)
                            strict_failures.append(dict(device=device, case=name, **failure))
                    for i,arr in enumerate(outputs):
                        compare('forward',arr,ref(f'output/{i}'))
                    compare('loss',scalar,ref('loss'))
                    compare('input_grad',obs.grad,ref('obs_grad'))
                    compare('goal_grad',goal.grad,ref('goal_grad'))
                    for parameter_name in mapping:
                        compare('parameter_grad',params[parameter_name].grad,mapped('grads',parameter_name),parameter_name)
                    for k in set(params) - active_params:
                        self.assertIsNone(params[k].grad)
                    error['strict_pass'] = not error['strict_failures']
                    results[f'{device}/{name}'] = error
        if path := os.environ.get('OGBENCH_NETWORK_REPORT'):
            from pathlib import Path
            Path(path).write_text(json.dumps(results,indent=2)+'\n')
        self.assertFalse(strict_failures, f'Official mapped network tolerances failed: {strict_failures}')


if __name__ == '__main__':
    unittest.main()
