"""Actor and critic settings for absolute-effort policies."""

from dataclasses import dataclass, field
from typing import Literal

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@dataclass
class ResidualMlpModelCfg(RslRlModelCfg):
  """RSL-RL MLP config with small initial action means."""

  class_name: str = "src.tasks.effort.rl.models:ResidualMlpModel"
  output_gain: float = 0.01
  obs_normalization: bool = True


@dataclass(kw_only=True)
class _ChronoEncoderCfg:
  """Attention over a window including the current observation."""

  history_length: int = 6
  action_obs_group: str = "actions"
  encoder_hidden_dim: int = 128
  token_hidden_dim: int = 256
  num_heads: int = 8

  def __post_init__(self) -> None:
    validate_chrono_config(
      self.history_length,
      self.encoder_hidden_dim,
      self.token_hidden_dim,
      self.num_heads,
      self.action_obs_group,
    )


@dataclass(kw_only=True)
class ChronoActorModelCfg(_ChronoEncoderCfg, ResidualMlpModelCfg):
  """ChronoAttn actor with a small-gain action head (stays in FP32/TF32)."""

  class_name: str = "src.tasks.effort.rl.models:ChronoActorModel"


@dataclass(kw_only=True)
class ChronoCriticModelCfg(_ChronoEncoderCfg, RslRlModelCfg):
  """ChronoAttn state value model with the standard PPO head."""

  class_name: str = "src.tasks.effort.rl.models:ChronoCriticModel"
  amp_bf16: bool = False


@dataclass
class EffortPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """PPO config exposing configurable adaptive learning-rate bounds."""

  class_name: str = "src.tasks.effort.rl.ppo:EffortPPO"
  min_learning_rate: float = 1e-5
  max_learning_rate: float = 1e-2

  def __post_init__(self) -> None:
    if self.min_learning_rate <= 0.0:
      raise ValueError("min_learning_rate must be positive.")
    if self.max_learning_rate < self.min_learning_rate:
      raise ValueError("max_learning_rate must be >= min_learning_rate.")


@dataclass
class EffortOnPolicyRunnerCfg(RslRlOnPolicyRunnerCfg):
  """Runner config exposing optional torch.compile and critic-only BF16 AMP.

  ``amp_bf16`` enables bfloat16 autocast for ``ChronoCriticModel`` only. The
  Gaussian policy actor stays in FP32/TF32 because 7-bit BF16 matmul rounding
  between rollout and minibatch sizes inflates ``KL / log_prob`` by ``1/std^2``
  and locks RSL-RL's adaptive learning rate at ``1e-5``.
  """

  algorithm: EffortPpoAlgorithmCfg = field(default_factory=EffortPpoAlgorithmCfg)
  torch_compile_mode: (
    Literal["auto", "default", "max-autotune-no-cudagraphs"] | None
  ) = None
  amp_bf16: bool = False


def validate_chrono_config(
  history_length: int,
  encoder_hidden_dim: int,
  token_hidden_dim: int,
  num_heads: int,
  action_obs_group: str,
) -> None:
  """Validate both dataclass construction and direct RSL-RL model arguments."""
  if not isinstance(action_obs_group, str) or not action_obs_group.strip():
    raise ValueError("action_obs_group must be a non-empty string.")
  if history_length < 2:
    raise ValueError("history_length must include at least two observation frames.")
  if encoder_hidden_dim <= 0:
    raise ValueError("encoder_hidden_dim must be positive.")
  if token_hidden_dim <= 0:
    raise ValueError("token_hidden_dim must be positive.")
  if num_heads <= 0:
    raise ValueError("num_heads must be positive.")
  if encoder_hidden_dim % num_heads:
    raise ValueError("encoder_hidden_dim must be divisible by num_heads.")
