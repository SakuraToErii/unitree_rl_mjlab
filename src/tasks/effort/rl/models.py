"""RSL-RL models for absolute-effort policies."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization, HiddenState
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict

from src.tasks.effort.rl.chrono_attn import ChronoEncoder
from src.tasks.effort.rl.model_cfg import validate_chrono_config


def _initialize_output_layer(module: nn.Module, gain: float) -> None:
  linear_layers = [layer for layer in module.modules() if isinstance(layer, nn.Linear)]
  if not linear_layers:
    raise ValueError("The policy head must contain an nn.Linear output layer.")
  output_layer = linear_layers[-1]
  nn.init.orthogonal_(output_layer.weight, gain=gain)
  nn.init.zeros_(output_layer.bias)


class ResidualMlpModel(MLPModel):
  """MLP policy with a small-gain orthogonal action output layer."""

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    *,
    hidden_dims: tuple[int, ...] | list[int],
    activation: str,
    obs_normalization: bool,
    distribution_cfg: dict[str, str | float | tuple[float, float]] | None = None,
    output_gain: float,
  ) -> None:
    super().__init__(
      obs=obs,
      obs_groups=obs_groups,
      obs_set=obs_set,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=distribution_cfg,
    )
    _initialize_output_layer(self.mlp, output_gain)


class _ChronoModel(MLPModel):
  """Normalize each time step and feed ChronoAttn features to an RSL-RL head."""

  _critic: bool

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    *,
    hidden_dims: tuple[int, ...] | list[int],
    activation: str,
    obs_normalization: bool,
    distribution_cfg: dict[str, str | float | tuple[float, float]] | None = None,
    history_length: int,
    num_heads: int,
    encoder_hidden_dim: int,
    token_hidden_dim: int,
    action_obs_group: str = "actions",
    amp_bf16: bool = False,
  ) -> None:
    validate_chrono_config(
      history_length, encoder_hidden_dim, token_hidden_dim, num_heads, action_obs_group
    )
    self.action_obs_group = action_obs_group
    self.history_length = history_length
    self.encoder_hidden_dim = encoder_hidden_dim
    self.amp_bf16 = amp_bf16
    super().__init__(
      obs=obs,
      obs_groups=obs_groups,
      obs_set=obs_set,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=distribution_cfg,
    )

    self.encoder = ChronoEncoder(
      obs_dim=self.state_dim,
      action_dim=self.action_dim,
      past_length=history_length - 1,
      embed_dim=encoder_hidden_dim,
      token_hidden_dim=token_hidden_dim,
      num_heads=num_heads,
      critic=self._critic,
    )

  def forward(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
    stochastic_output: bool = False,
  ) -> torch.Tensor:
    if not self.amp_bf16:
      return super().forward(obs, masks, hidden_state, stochastic_output)
    obs = (
      unpad_trajectories(obs, masks)
      if masks is not None and not self.is_recurrent
      else obs
    )
    # Keep obs normalization, distribution math, and PPO losses in FP32.
    sequence = self.obs_normalizer(self._sequence(obs))
    with torch.amp.autocast(device_type=sequence.device.type, dtype=torch.bfloat16):
      mlp_output = self.mlp(self.encoder(sequence))
    mlp_output = mlp_output.float()
    if self.distribution is not None:
      if stochastic_output:
        self.distribution.update(mlp_output)
        return self.distribution.sample()
      return self.distribution.deterministic_output(mlp_output)
    return mlp_output

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    return self.encoder(self.obs_normalizer(self._sequence(obs)))

  def update_normalization(self, obs: TensorDict) -> None:
    if self.obs_normalization:
      assert isinstance(self.obs_normalizer, EmpiricalNormalization)
      self.obs_normalizer.update(self._sequence(obs).flatten(0, 1))

  def as_jit(self) -> nn.Module:
    return _TorchChronoModel(self)

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    return _OnnxChronoModel(self, verbose)

  def diagnostics(self) -> dict[str, float]:
    prefix = "ChronoAttnCritic" if self._critic else "ChronoAttn"
    return self.encoder.diagnostics(prefix=prefix)

  def _get_obs_dim(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
  ) -> tuple[list[str], int]:
    groups = obs_groups[obs_set]
    if groups.count(self.action_obs_group) != 1:
      raise ValueError(
        f"Expected action_obs_group '{self.action_obs_group}' exactly once in '{obs_set}'."
      )
    state_groups = [key for key in groups if key != self.action_obs_group]
    if not state_groups:
      raise ValueError(
        f"Expected at least one state observation group for '{obs_set}'."
      )
    ordered_groups = [*state_groups, self.action_obs_group]
    self._group_dims = [self._frames(obs, key).size(-1) for key in ordered_groups]
    self.state_dim = sum(self._group_dims[:-1])
    self.action_dim = self._group_dims[-1]
    self.single_step_dim = self.state_dim + self.action_dim
    return ordered_groups, self.single_step_dim

  def _frames(self, obs: TensorDict, key: str) -> torch.Tensor:
    frames = obs[key]
    if not isinstance(frames, torch.Tensor) or frames.ndim != 3:
      raise ValueError(f"Expected [batch, history, features] observations for '{key}'.")
    if frames.size(1) != self.history_length:
      raise ValueError(
        f"Expected {self.history_length} history frames for '{key}', received {frames.size(1)}."
      )
    if frames.size(2) == 0:
      raise ValueError(f"Expected at least one feature for '{key}'.")
    return frames

  def _sequence(self, obs: TensorDict) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for key, dim in zip(self.obs_groups, self._group_dims, strict=True):
      frames = self._frames(obs, key)
      if frames.size(2) != dim:
        raise ValueError(
          f"Expected {dim} features for '{key}', received {frames.size(2)}."
        )
      if parts and frames.size(0) != parts[0].size(0):
        raise ValueError(f"Mismatched batch size for '{key}'.")
      parts.append(frames)
    return torch.cat(parts, dim=-1)

  def _get_latent_dim(self) -> int:
    return 2 * self.encoder_hidden_dim


class ChronoCriticModel(_ChronoModel):
  """State value from actor-layout observations with the standard PPO head."""

  _critic = True


class ChronoActorModel(_ChronoModel):
  """ChronoAttn policy over native time-major mjlab observation history."""

  _critic = False

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    *,
    hidden_dims: tuple[int, ...] | list[int],
    activation: str,
    obs_normalization: bool,
    distribution_cfg: dict[str, str | float | tuple[float, float]] | None = None,
    output_gain: float,
    history_length: int,
    num_heads: int,
    encoder_hidden_dim: int,
    token_hidden_dim: int,
    action_obs_group: str = "actions",
    amp_bf16: bool = False,
  ) -> None:
    super().__init__(
      obs,
      obs_groups,
      obs_set,
      output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=distribution_cfg,
      history_length=history_length,
      num_heads=num_heads,
      encoder_hidden_dim=encoder_hidden_dim,
      token_hidden_dim=token_hidden_dim,
      action_obs_group=action_obs_group,
      amp_bf16=amp_bf16,
    )
    _initialize_output_layer(self.mlp, output_gain)


class _ChronoExportCore(nn.Module):
  def __init__(self, model: _ChronoModel) -> None:
    super().__init__()
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.encoder = copy.deepcopy(model.encoder)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is None:
      self.deterministic_output = nn.Identity()
    else:
      self.deterministic_output = model.distribution.as_deterministic_output_module()

  def forward(self, observations: torch.Tensor) -> torch.Tensor:
    latent = self.encoder(self.obs_normalizer(observations))
    return self.deterministic_output(self.mlp(latent))


class _TorchChronoModel(_ChronoExportCore):
  @torch.jit.export
  def reset(self) -> None:
    pass


class _OnnxChronoModel(_ChronoExportCore):
  is_recurrent = False

  def __init__(self, model: _ChronoModel, verbose: bool) -> None:
    super().__init__(model)
    self.verbose = verbose
    self.history_length = model.history_length
    self.single_step_dim = model.single_step_dim

  def get_dummy_inputs(self) -> tuple[torch.Tensor]:
    return (torch.zeros(1, self.history_length, self.single_step_dim),)

  @property
  def input_names(self) -> list[str]:
    return ["obs"]

  @property
  def output_names(self) -> list[str]:
    return ["actions"]
