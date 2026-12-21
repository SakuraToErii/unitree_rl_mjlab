"""RL configuration for Unitree G1 absolute-effort task."""

from mjlab.rl import RslRlModelCfg

from src.tasks.effort.config.g1.env_cfgs import G1EffortTask
from src.tasks.effort.rl.model_cfg import (
  ChronoActorModelCfg,
  ChronoCriticModelCfg,
  EffortOnPolicyRunnerCfg,
  EffortPpoAlgorithmCfg,
  ResidualMlpModelCfg,
)


def unitree_g1_ppo_runner_cfg(task: G1EffortTask) -> EffortOnPolicyRunnerCfg:
  """Use one checkpoint directory for each registered actor and critic layout."""
  assert task.history_length is not None
  actor: ResidualMlpModelCfg
  if task.encoder == "ChronoAttn":
    actor = ChronoActorModelCfg(history_length=task.history_length)
  else:
    actor = ResidualMlpModelCfg()
  actor.hidden_dims = (512, 256, 128)
  actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 1.0,
    "std_type": "scalar",
    "std_range": (1e-3, 2.0),
  }
  critic: RslRlModelCfg
  if task.encoder == "ChronoAttn" and not task.privileged_critic:
    critic = ChronoCriticModelCfg(history_length=task.history_length)
  else:
    critic = RslRlModelCfg()
  critic.hidden_dims = (512, 256, 128)
  critic.activation = "elu"
  critic.obs_normalization = True
  actor_groups = ("actor", "actions") if task.encoder == "ChronoAttn" else ("actor",)
  obs_groups = {
    "actor": actor_groups,
    "critic": ("critic",) if task.privileged_critic else actor_groups,
  }
  return EffortOnPolicyRunnerCfg(
    actor=actor,
    critic=critic,
    obs_groups=obs_groups,
    torch_compile_mode="auto" if task.encoder == "ChronoAttn" else None,
    amp_bf16=False,
    algorithm=EffortPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.001,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      min_learning_rate=1.0e-6 if task.encoder == "ChronoAttn" else 1.0e-5,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    seed=3407,
    logger="tensorboard",
    experiment_name=task.task_id.removeprefix("Unitree-").replace("-", "_").lower(),
    save_interval=1000,
    num_steps_per_env=24,
    max_iterations=50_000,
  )
