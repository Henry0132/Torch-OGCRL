from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Independent, Normal


def default_init(scale: float = 1.0):
    # Flax variance_scaling(scale, 'fan_avg', 'uniform') scales variance.
    def init(tensor: torch.Tensor) -> None:
        nn.init.xavier_uniform_(tensor, gain=math.sqrt(scale))

    return init


class LazyLinear(nn.LazyLinear):
    def __init__(self, out_features: int, *, scale: float = 1.0):
        self.scale = scale
        super().__init__(out_features)

    def reset_parameters(self) -> None:
        if not self.has_uninitialized_params() and self.in_features != 0:
            default_init(self.scale)(self.weight)
            nn.init.zeros_(self.bias)


class Conv2d(nn.Conv2d):
    def reset_parameters(self) -> None:
        default_init()(self.weight)
        nn.init.zeros_(self.bias)


class LazyConv2d(nn.LazyConv2d):
    def reset_parameters(self) -> None:
        if not self.has_uninitialized_params() and self.in_channels != 0:
            default_init()(self.weight)
            nn.init.zeros_(self.bias)


class Identity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class LengthNormalize(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(1e-6)
        return x / norm * math.sqrt(x.shape[-1])


class MLP(nn.Module):
    def __init__(
        self,
        hidden_dims: Sequence[int],
        *,
        activation: type[nn.Module] = nn.GELU,
        activate_final: bool = False,
        layer_norm: bool = False,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        for index, dim in enumerate(hidden_dims):
            layers.append(LazyLinear(dim))
            should_activate = index + 1 < len(hidden_dims) or activate_final
            if should_activate:
                layers.append(activation(approximate="tanh") if activation is nn.GELU else activation())
                if layer_norm:
                    layers.append(nn.LayerNorm(dim, eps=1e-6))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResnetStack(nn.Module):
    def __init__(self, num_features: int, num_blocks: int, max_pooling: bool = True):
        super().__init__()
        self.conv_in = LazyConv2d(num_features, kernel_size=3, stride=1, padding=1)
        self.max_pooling = max_pooling
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.blocks.append(
                nn.ModuleList(
                    [
                        Conv2d(num_features, num_features, kernel_size=3, stride=1, padding=1),
                        Conv2d(num_features, num_features, kernel_size=3, stride=1, padding=1),
                    ]
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        if self.max_pooling:
            # SAME uses asymmetric padding for even spatial sizes.
            h, w = x.shape[-2:]
            x = F.max_pool2d(F.pad(x, (w % 2, 1, h % 2, 1), value=-torch.inf), kernel_size=3, stride=2)
        for conv1, conv2 in self.blocks:
            residual = x
            x = F.relu(x)
            x = conv1(x)
            x = F.relu(x)
            x = conv2(x)
            x = x + residual
        return x


class ImpalaEncoder(nn.Module):
    def __init__(
        self,
        *,
        width: int = 1,
        stack_sizes: tuple[int, ...] = (16, 32, 32),
        num_blocks: int = 2,
        mlp_hidden_dims: Sequence[int] = (512,),
        layer_norm: bool = False,
        dropout_rate: float | None = None,
    ):
        super().__init__()
        self.layer_norm = layer_norm
        self.dropout_rate = dropout_rate
        self.stacks = nn.ModuleList(
            [ResnetStack(num_features=size * width, num_blocks=num_blocks) for size in stack_sizes]
        )
        if layer_norm:
            self.output_norm = nn.LayerNorm(stack_sizes[-1] * width, eps=1e-6)
        self.mlp = MLP(mlp_hidden_dims, activate_final=True, layer_norm=layer_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The OGBench observation convention is channel-last, including
        # frames/goals concatenated on the last axis.
        leading_shape = x.shape[:-3]
        x = x.float() / 255.0
        x = x.reshape(-1, *x.shape[-3:]).permute(0, 3, 1, 2).contiguous()
        for stack in self.stacks:
            x = stack(x)
            if self.dropout_rate is not None:
                x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = F.relu(x).permute(0, 2, 3, 1)
        if self.layer_norm:
            x = self.output_norm(x)
        return self.mlp(x.reshape(*leading_shape, -1))


class GCEncoder(nn.Module):
    def __init__(
        self,
        *,
        state_encoder: nn.Module | None = None,
        goal_encoder: nn.Module | None = None,
        concat_encoder: nn.Module | None = None,
    ):
        super().__init__()
        self.state_encoder = state_encoder
        self.goal_encoder = goal_encoder
        self.concat_encoder = concat_encoder

    def forward(
        self,
        observations: torch.Tensor,
        goals: torch.Tensor | None = None,
        *,
        goal_encoded: bool = False,
    ) -> torch.Tensor:
        reps = []
        if self.state_encoder is not None:
            reps.append(self.state_encoder(observations))
        if goals is not None:
            if goal_encoded:
                if self.goal_encoder is not None and self.concat_encoder is not None:
                    raise ValueError("Encoded goals cannot replace both goal and concat encoders.")
                reps.append(goals)
            else:
                if self.goal_encoder is not None:
                    reps.append(self.goal_encoder(goals))
                if self.concat_encoder is not None:
                    reps.append(self.concat_encoder(torch.cat([observations, goals], dim=-1)))
        return torch.cat(reps, dim=-1)


class DiagGaussian:
    def __init__(self, mean: torch.Tensor, log_std: torch.Tensor, temperature: float = 1.0):
        scale = log_std.exp() * max(temperature, 1e-6)
        self.mean = mean
        self.log_std = log_std
        self.scale_diag = scale
        self.dist = Independent(Normal(loc=mean, scale=scale), 1)

    def sample(self) -> torch.Tensor:
        return self.dist.sample()

    def rsample(self) -> torch.Tensor:
        return self.dist.rsample()

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.dist.log_prob(actions)

    def mode(self) -> torch.Tensor:
        return self.mean


class GCActor(nn.Module):
    def __init__(
        self,
        hidden_dims: Sequence[int],
        action_dim: int,
        *,
        gc_encoder: nn.Module | None = None,
        const_std: bool = True,
        state_dependent_std: bool = False,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        self.gc_encoder = gc_encoder
        self.const_std = const_std
        self.state_dependent_std = state_dependent_std
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.backbone = MLP(hidden_dims, activate_final=True)
        self.mean = LazyLinear(action_dim, scale=1e-2)
        if self.state_dependent_std:
            self.log_std = LazyLinear(action_dim, scale=1e-2)
        elif not self.const_std:
            self.log_std_parameter = nn.Parameter(torch.zeros(action_dim))

    def forward(
        self,
        observations: torch.Tensor,
        goals: torch.Tensor | None = None,
        *,
        goal_encoded: bool = False,
        temperature: float = 1.0,
    ) -> DiagGaussian:
        if self.gc_encoder is not None:
            inputs = self.gc_encoder(observations, goals, goal_encoded=goal_encoded)
        else:
            items = [observations]
            if goals is not None:
                items.append(goals)
            inputs = torch.cat(items, dim=-1)
        features = self.backbone(inputs)
        mean = self.mean(features)
        if self.state_dependent_std:
            log_std = self.log_std(features)
        elif self.const_std:
            log_std = torch.zeros_like(mean)
        else:
            log_std = self.log_std_parameter.expand_as(mean)
        log_std = torch.maximum(
            torch.minimum(log_std, log_std.new_tensor(self.log_std_max)),
            log_std.new_tensor(self.log_std_min),
        )
        return DiagGaussian(mean, log_std, temperature=temperature)


class GCValueNet(nn.Module):
    def __init__(
        self,
        hidden_dims: Sequence[int],
        *,
        gc_encoder: nn.Module | None = None,
        layer_norm: bool = True,
    ):
        super().__init__()
        self.gc_encoder = gc_encoder
        self.value = MLP((*hidden_dims, 1), activate_final=False, layer_norm=layer_norm)

    def forward(
        self,
        observations: torch.Tensor,
        goals: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.gc_encoder is not None:
            inputs = [self.gc_encoder(observations, goals)]
        else:
            inputs = [observations]
            if goals is not None:
                inputs.append(goals)
        if actions is not None:
            inputs.append(actions)
        features = torch.cat(inputs, dim=-1)
        return self.value(features).squeeze(-1)


class TwinGCValue(nn.Module):
    def __init__(
        self,
        hidden_dims: Sequence[int],
        *,
        gc_encoder_factory=None,
        layer_norm: bool = True,
    ):
        super().__init__()
        self.gc_encoder = None if gc_encoder_factory is None else gc_encoder_factory()
        self.q1 = GCValueNet(hidden_dims, layer_norm=layer_norm)
        self.q2 = GCValueNet(hidden_dims, layer_norm=layer_norm)

    def forward(
        self,
        observations: torch.Tensor,
        goals: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.gc_encoder is not None:
            observations, goals = self.gc_encoder(observations, goals), None
        return self.q1(observations, goals, actions), self.q2(observations, goals, actions)


class BilinearValueHead(nn.Module):
    def __init__(
        self,
        hidden_dims: Sequence[int],
        latent_dim: int,
        *,
        state_encoder: nn.Module | None = None,
        goal_encoder: nn.Module | None = None,
        layer_norm: bool = True,
        value_exp: bool = False,
    ):
        super().__init__()
        self.state_encoder = state_encoder
        self.goal_encoder = goal_encoder
        self.latent_dim = latent_dim
        self.value_exp = value_exp
        self.phi = MLP((*hidden_dims, latent_dim), activate_final=False, layer_norm=layer_norm)
        self.psi = MLP((*hidden_dims, latent_dim), activate_final=False, layer_norm=layer_norm)

    def forward(
        self,
        observations: torch.Tensor,
        goals: torch.Tensor,
        *,
        actions: torch.Tensor | None = None,
        info: bool = False,
    ):
        if self.state_encoder is not None:
            observations = self.state_encoder(observations)
        if self.goal_encoder is not None:
            goals = self.goal_encoder(goals)
        phi_inputs = observations if actions is None else torch.cat([observations, actions], dim=-1)
        phi = self.phi(phi_inputs)
        psi = self.psi(goals)
        value = (phi * psi / math.sqrt(self.latent_dim)).sum(dim=-1)
        if self.value_exp:
            value = value.exp()
        if info:
            return value, phi, psi
        return value


class GCBilinearValue(nn.Module):
    def __init__(
        self,
        hidden_dims: Sequence[int],
        latent_dim: int,
        *,
        state_encoder: nn.Module | None = None,
        goal_encoder: nn.Module | None = None,
        layer_norm: bool = True,
        value_exp: bool = False,
    ):
        super().__init__()
        self.head = BilinearValueHead(
            hidden_dims,
            latent_dim,
            state_encoder=state_encoder,
            goal_encoder=goal_encoder,
            layer_norm=layer_norm,
            value_exp=value_exp,
        )

    def forward(
        self,
        observations: torch.Tensor,
        goals: torch.Tensor,
        *,
        actions: torch.Tensor | None = None,
        info: bool = False,
    ):
        return self.head(observations, goals, actions=actions, info=info)


class TwinGCBilinearCritic(nn.Module):
    def __init__(
        self,
        hidden_dims: Sequence[int],
        latent_dim: int,
        *,
        state_encoder_factory=None,
        goal_encoder_factory=None,
        layer_norm: bool = True,
        value_exp: bool = False,
    ):
        super().__init__()
        self.state_encoder = None if state_encoder_factory is None else state_encoder_factory()
        self.goal_encoder = None if goal_encoder_factory is None else goal_encoder_factory()
        self.q1 = BilinearValueHead(hidden_dims, latent_dim, layer_norm=layer_norm, value_exp=value_exp)
        self.q2 = BilinearValueHead(hidden_dims, latent_dim, layer_norm=layer_norm, value_exp=value_exp)

    def forward(
        self,
        observations: torch.Tensor,
        goals: torch.Tensor,
        *,
        actions: torch.Tensor | None = None,
        info: bool = False,
    ):
        if self.state_encoder is not None:
            observations = self.state_encoder(observations)
        if self.goal_encoder is not None:
            goals = self.goal_encoder(goals)
        if info:
            v1, phi1, psi1 = self.q1(observations, goals, actions=actions, info=True)
            v2, phi2, psi2 = self.q2(observations, goals, actions=actions, info=True)
            return torch.stack([v1, v2], dim=0), torch.stack([phi1, phi2], dim=0), torch.stack([psi1, psi2], dim=0)
        return self.q1(observations, goals, actions=actions), self.q2(observations, goals, actions=actions)


class ScalarParameter(nn.Module):
    def __init__(self, init_value: float = 0.0):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(float(init_value)))

    def forward(self) -> torch.Tensor:
        return self.value


class ExpScalarParameter(nn.Module):
    def __init__(self, init_value: float = 1.0):
        super().__init__()
        self.log_value = nn.Parameter(torch.tensor(math.log(init_value), dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return self.log_value.exp()


class GCMRNValue(nn.Module):
    def __init__(
        self,
        hidden_dims: Sequence[int],
        latent_dim: int,
        *,
        encoder: nn.Module | None = None,
        layer_norm: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.latent_dim = latent_dim
        self.phi = MLP((*hidden_dims, latent_dim), activate_final=False, layer_norm=layer_norm)

    def forward(
        self,
        observations: torch.Tensor,
        goals: torch.Tensor,
        *,
        is_phi: bool = False,
        info: bool = False,
    ):
        if is_phi:
            phi_s, phi_g = observations, goals
        else:
            if self.encoder is not None:
                observations = self.encoder(observations)
                goals = self.encoder(goals)
            phi_s = self.phi(observations)
            phi_g = self.phi(goals)
        split = self.latent_dim // 2
        sym_s, asym_s = phi_s[..., :split], phi_s[..., split:]
        sym_g, asym_g = phi_g[..., :split], phi_g[..., split:]
        squared = (sym_s - sym_g).square().sum(dim=-1)
        quasi = F.relu((asym_s - asym_g).amax(dim=-1))
        value = torch.sqrt(torch.maximum(squared, squared.new_tensor(1e-12))) + quasi
        if info:
            return value, phi_s, phi_g
        return value


class GCIQEValue(nn.Module):
    def __init__(
        self,
        hidden_dims: Sequence[int],
        latent_dim: int,
        *,
        dim_per_component: int,
        encoder: nn.Module | None = None,
        layer_norm: bool = True,
    ):
        super().__init__()
        if latent_dim % dim_per_component != 0:
            raise ValueError("latent_dim must be divisible by dim_per_component for IQE.")
        self.encoder = encoder
        self.dim_per_component = dim_per_component
        self.phi = MLP((*hidden_dims, latent_dim), activate_final=False, layer_norm=layer_norm)
        self.alpha = ScalarParameter(0.0)

    def forward(
        self,
        observations: torch.Tensor,
        goals: torch.Tensor,
        *,
        is_phi: bool = False,
        info: bool = False,
    ):
        alpha = torch.sigmoid(self.alpha())
        if is_phi:
            phi_s, phi_g = observations, goals
        else:
            if self.encoder is not None:
                observations = self.encoder(observations)
                goals = self.encoder(goals)
            phi_s = self.phi(observations)
            phi_g = self.phi(goals)
        x = phi_s.reshape(*phi_s.shape[:-1], -1, self.dim_per_component)
        y = phi_g.reshape(*phi_g.shape[:-1], -1, self.dim_per_component)
        x, y = torch.broadcast_tensors(x, y)
        valid = x < y
        xy = torch.cat([x, y], dim=-1)
        sxy, ixy = torch.sort(xy, dim=-1, stable=True)
        gathered_valid = torch.gather(valid.float(), dim=-1, index=ixy % self.dim_per_component)
        signs = torch.where(ixy < self.dim_per_component, -1.0, 1.0)
        neg_inc_copies = gathered_valid * signs
        neg_inp_copies = torch.cumsum(neg_inc_copies, dim=-1)
        neg_f = -1.0 * (neg_inp_copies < 0).float()
        neg_incf = torch.cat([neg_f[..., :1], neg_f[..., 1:] - neg_f[..., :-1]], dim=-1)
        components = (sxy * neg_incf).sum(dim=-1)
        value = alpha * components.mean(dim=-1) + (1.0 - alpha) * components.amax(dim=-1)
        if info:
            return value, phi_s, phi_g
        return value


def build_visual_encoder(name: str | None) -> nn.Module | None:
    if name is None:
        return None
    name = name.lower()
    if name == "impala":
        return ImpalaEncoder()
    if name == "impala_small":
        return ImpalaEncoder(num_blocks=1)
    if name == "impala_debug":
        return ImpalaEncoder(num_blocks=1, stack_sizes=(4, 4))
    if name == "impala_large":
        return ImpalaEncoder(stack_sizes=(64, 128, 128), mlp_hidden_dims=(1024,))
    raise ValueError(f"Unsupported encoder: {name}")
