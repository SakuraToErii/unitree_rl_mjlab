"""Actor settings for absolute-effort policies."""

from dataclasses import dataclass

from mjlab.rl import RslRlModelCfg


@dataclass
class ResidualMlpModelCfg(RslRlModelCfg):
  """RSL-RL MLP config with small initial action means."""

  class_name: str = "src.tasks.effort.rl.models:ResidualMlpModel"
  output_gain: float = 0.01
  obs_normalization: bool = True


@dataclass(kw_only=True)
class ResidualMhaModelCfg(ResidualMlpModelCfg):
  """RSL-RL config for the native time-major 4+1 MHA actor."""

  class_name: str = "src.tasks.effort.rl.models:ResidualMhaModel"
  history_length: int
  num_heads: int = 4
  encoder_hidden_dim: int = 256
  learnable_pos_embedding: bool = True
