"""RL configuration for Unitree G1 absolute-effort task."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

from src.tasks.effort.config.g1.env_cfgs import G1EffortTask
from src.tasks.effort.rl.model_cfg import (
  ResidualMhaModelCfg,
  ResidualMlpModelCfg,
)


def unitree_g1_ppo_runner_cfg(task: G1EffortTask) -> RslRlOnPolicyRunnerCfg:
  """Use one checkpoint directory for each registered actor and observation layout."""
  actor: ResidualMlpModelCfg
  if task.encoder == "TimeMHA":
    actor = ResidualMhaModelCfg(history_length=task.history_length)
  else:
    actor = ResidualMlpModelCfg()
  actor.hidden_dims = (512, 256, 128)
  actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 1.0,
    "std_type": "scalar",
    "std_range": (1e-3, 2.0),
  }
  return RslRlOnPolicyRunnerCfg(
    actor=actor,
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.001,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    logger="tensorboard",
    experiment_name=task.task_id.removeprefix("Unitree-").replace("-", "_").lower(),
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=10_000 if task.encoder == "TimeMHA" else 50_000,
  )
