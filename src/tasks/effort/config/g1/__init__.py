from dataclasses import replace

from mjlab.tasks.registry import register_mjlab_task

from src.tasks.effort.config.g1.env_cfgs import (
  G1EffortTask,
  unitree_g1_flat_env_cfg,
  unitree_g1_rough_env_cfg,
)
from src.tasks.effort.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from src.tasks.effort.rl.runner import EffortOnPolicyRunner

_CHRONO_ATTN_TASKS = (
  G1EffortTask(terrain="Rough", encoder="ChronoAttn"),
  G1EffortTask(encoder="ChronoAttn"),
  G1EffortTask(actor_obs="no_imu", encoder="ChronoAttn"),
  G1EffortTask(actor_obs="no_imu", encoder="ChronoAttn", command_curriculum=False),
  G1EffortTask(actor_obs="imu_jpos", encoder="ChronoAttn", command_curriculum=False),
  G1EffortTask(actor_obs="no_ankle", encoder="ChronoAttn"),
  G1EffortTask(actor_obs="no_ankle", encoder="ChronoAttn", command_curriculum=False),
)

for task in (
  G1EffortTask(terrain="Rough"),
  G1EffortTask(),
  G1EffortTask(actor_obs="no_imu"),
  G1EffortTask(actor_obs="no_imu", command_curriculum=False),
  G1EffortTask(actor_obs="imu_jpos", command_curriculum=False),
  G1EffortTask(actor_obs="no_ankle"),
  G1EffortTask(actor_obs="no_ankle", command_curriculum=False),
  G1EffortTask(actor_obs="no_ankle", history_length=1, command_curriculum=False),
  *_CHRONO_ATTN_TASKS,
  *(replace(t, privileged_critic=False) for t in _CHRONO_ATTN_TASKS),
):
  make_env = (
    unitree_g1_rough_env_cfg if task.terrain == "Rough" else unitree_g1_flat_env_cfg
  )
  register_mjlab_task(
    task_id=task.task_id,
    env_cfg=make_env(task),
    play_env_cfg=make_env(task, play=True),
    rl_cfg=unitree_g1_ppo_runner_cfg(task),
    runner_cls=EffortOnPolicyRunner,
  )
