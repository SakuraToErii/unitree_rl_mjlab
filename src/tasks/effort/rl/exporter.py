"""ONNX metadata for policies that command joint torques."""

import torch
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointEffortAction

_MetadataValue = (
  str
  | float
  | list[str]
  | list[float]
  | list[bool]
  | list[int]
  | list[list[float]]
  | list[float | list[float]]
)


def _first_env_value(value: torch.Tensor | float) -> list[float] | float:
  """Convert an action parameter to the metadata representation."""
  if isinstance(value, torch.Tensor):
    value = value[0] if value.ndim > 0 else value
    return value.detach().cpu().tolist()
  return value


def _action_offset_metadata(action: JointEffortAction) -> list[float]:
  """Return one offset value per controlled action dimension."""
  offset = _first_env_value(action.offset)
  if isinstance(offset, (int, float)):
    return [float(offset)] * action.action_dim
  return offset


def _action_clip_metadata(action: JointEffortAction) -> list[list[float]]:
  """Return resolved processed-action clipping bounds in action order."""
  if action.cfg.clip is None:
    raise ValueError("Effort action metadata requires configured action clipping.")
  clip = action._clip
  if clip.ndim != 3 or clip.shape[0] == 0 or clip.shape[1:] != (action.action_dim, 2):
    raise ValueError(
      f"Unexpected clip shape {tuple(clip.shape)} for {action.action_dim} actions."
    )
  return clip[0].detach().cpu().tolist()


def get_effort_metadata(
  env: ManagerBasedRlEnv, run_path: str, obs_groups: tuple[str, ...] = ("actor",)
) -> dict[str, _MetadataValue]:
  """Build ONNX metadata for an affine joint-effort policy."""
  robot: Entity = env.scene["robot"]
  action = env.action_manager.get_term("joint_effort")
  if not isinstance(action, JointEffortAction):
    raise TypeError(f"Expected JointEffortAction, received {type(action).__name__}.")

  joint_name_to_ctrl_id = {
    actuator.target.split("/")[-1]: actuator.id for actuator in robot.spec.actuators
  }
  ctrl_ids_natural = [
    joint_name_to_ctrl_id[joint_name]
    for joint_name in robot.joint_names
    if joint_name in joint_name_to_ctrl_id
  ]
  host_model = env.sim.mj_model

  observation_term_scale: list[float | list[float]] = []
  observation_term_flatten_history_dim: list[bool] = []
  observation_term_history_length: list[int] = []
  observation_term_clip: list[list[float]] = []
  observation_names: list[str] = []
  for group in obs_groups:
    for active_term in env.observation_manager.active_terms[group]:
      observation_names.append(active_term)
      cfg = env.observation_manager.get_term_cfg(group, active_term)

      if cfg.scale is None:
        observation_term_scale.append(1.0)
      else:
        raw_scale = cfg.scale
        scale = (
          raw_scale.cpu().tolist() if isinstance(raw_scale, torch.Tensor) else raw_scale
        )
        observation_term_scale.append(scale)

      raw_clip = cfg.clip
      if raw_clip is None:
        observation_term_clip.append([float("-inf"), float("inf")])
      else:
        observation_term_clip.append(list(raw_clip))

      observation_term_flatten_history_dim.append(cfg.flatten_history_dim)
      observation_term_history_length.append(cfg.history_length)

  return {
    "run_path": run_path,
    "joint_names": list(robot.joint_names),
    "joint_stiffness": [0.0] * len(ctrl_ids_natural),
    "joint_damping": [0.0] * len(ctrl_ids_natural),
    "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
    "command_names": list(env.command_manager.active_terms),
    "observation_names": observation_names,
    "observation_terms_scale": observation_term_scale,
    "observation_terms_flatten_history_dim": observation_term_flatten_history_dim,
    "observation_terms_history_length": observation_term_history_length,
    "observation_terms_clip": observation_term_clip,
    "action_term": "joint_effort",
    "action_names": action.target_names,
    "action_scale": _first_env_value(action.scale),
    "action_offset": _action_offset_metadata(action),
    "action_clip": _action_clip_metadata(action),
    "joint_effort_limit": [
      max(abs(float(value)) for value in host_model.actuator_forcerange[ctrl_id])
      for ctrl_id in ctrl_ids_natural
    ],
  }
