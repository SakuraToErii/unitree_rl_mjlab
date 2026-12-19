"""G1 velocity tracking with absolute joint torques."""

from dataclasses import dataclass
from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointEffortActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
)

import src.tasks.effort.mdp as mdp
from src.tasks.effort.config.g1.g1_constants import (
  EFFORT_ACTION_CLIP,
  EFFORT_ACTION_SCALE,
  EFFORT_STANDING_ROOT_HEIGHT,
  get_g1_effort_robot_cfg,
)
from src.tasks.effort.effort_env_cfg import (
  configure_foot_height_sensor,
  make_effort_env_cfg,
)
from src.tasks.effort.mdp.velocity_command import UniformVelocityCommandCfg

# Every controlled joint except the four ankles, for ankle-blind actors.
_G1_NO_ANKLE_JOINT_NAMES = (
  ".*_hip_.*_joint",
  ".*_knee_joint",
  "waist_.*_joint",
  ".*_shoulder_.*_joint",
  ".*_elbow_joint",
  ".*_wrist_.*_joint",
)


@dataclass(frozen=True, kw_only=True)
class G1EffortTask:
  """The observation and training choices encoded in a registered task ID."""

  terrain: Literal["Flat", "Rough"] = "Flat"
  actor_obs: Literal["full", "no_imu", "imu_jpos", "no_ankle"] = "full"
  encoder: Literal["MLP", "ChronoAttn"] = "MLP"
  history_length: Literal[1, 5, 6] | None = None
  command_curriculum: bool = True
  privileged_critic: bool = True

  def __post_init__(self) -> None:
    if self.history_length is None:
      # ChronoAttn defaults to T=5 past (o, a) tokens plus the current observation.
      object.__setattr__(
        self, "history_length", 6 if self.encoder == "ChronoAttn" else 5
      )
    assert self.history_length is not None
    if self.terrain == "Rough" and self.actor_obs != "full":
      raise ValueError("Rough tasks require the full actor with height scan.")
    if self.encoder == "ChronoAttn" and self.history_length < 2:
      raise ValueError("ChronoAttn requires at least two observation frames.")

  @property
  def task_id(self) -> str:
    observations = {
      "full": "IMU-JPos-JVel-Phase",
      "no_imu": "NoIMU-JPos-NoJVel-NoPhase",
      "imu_jpos": "IMU-JPos-NoJVel-NoPhase",
      "no_ankle": "IMU-JPosNoAnkle-NoJVel-NoPhase",
    }[self.actor_obs]
    scan = "-HeightScan" if self.terrain == "Rough" else ""
    terrain_curriculum = "-TerrainCurr" if self.terrain == "Rough" else ""
    command = "CmdCurr" if self.command_curriculum else "NoCurr"
    critic = "" if self.privileged_critic else "-NoPrivCritic"
    return (
      f"Unitree-G1-Effort-0PD-{self.terrain}-{observations}{scan}"
      f"-H{self.history_length}-{self.encoder}-L1Pose-{command}{terrain_curriculum}{critic}"
    )


def _g1_base_env_cfg(task: G1EffortTask, *, play: bool) -> ManagerBasedRlEnvCfg:
  assert task.history_length is not None
  cfg = make_effort_env_cfg(
    history_length=task.history_length, flatten_actor_history=task.encoder == "MLP"
  )
  cfg.scene.num_envs = 1 if play else 4096

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500

  cfg.scene.entities = {"robot": get_g1_effort_robot_cfg()}

  # Set raycast sensor frame to G1 pelvis.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = "pelvis"

  site_names = ("left_foot", "right_foot")
  geom_names = (r"^(left|right)_foot[1-5]_collision$",)

  configure_foot_height_sensor(cfg, site_names)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  action = cfg.actions["joint_effort"]
  assert isinstance(action, JointEffortActionCfg)
  action.scale = EFFORT_ACTION_SCALE.copy()
  action.offset = 0.0
  action.clip = EFFORT_ACTION_CLIP.copy()

  cfg.rewards["joint_deviation_arms"].params["asset_cfg"].joint_names = (
    ".*_shoulder_.*_joint",
    ".*_elbow_joint",
    ".*_wrist_.*",
  )
  cfg.rewards["joint_deviation_waists"].params["asset_cfg"].joint_names = ("waist.*",)
  cfg.rewards["joint_deviation_legs"].params["asset_cfg"].joint_names = (
    ".*_hip_roll_joint",
    ".*_hip_yaw_joint",
  )
  cfg.rewards["base_height"].params["target_height"] = EFFORT_STANDING_ROOT_HEIGHT

  cfg.viewer.body_name = "torso_link"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.15

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )

  if not task.command_curriculum:
    del cfg.curriculum["command_vel"]

  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def _configure_observation_groups(
  cfg: ManagerBasedRlEnvCfg, task: G1EffortTask
) -> None:
  """Split action history after selecting the actor's state terms."""
  assert task.history_length is not None
  if task.encoder == "ChronoAttn":
    cfg.observations["actions"] = ObservationGroupCfg(
      terms={"actions": cfg.observations["actor"].terms.pop("actions")},
      concatenate_terms=True,
      enable_corruption=False,
      history_length=task.history_length,
      flatten_history_dim=False,
    )
  if not task.privileged_critic:
    cfg.observations.pop("critic", None)


def unitree_g1_rough_env_cfg(
  task: G1EffortTask, *, play: bool = False
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 rough terrain absolute-effort configuration."""
  if task.terrain != "Rough":
    raise ValueError(f"Expected a Rough task, received {task.task_id}.")
  cfg = _g1_base_env_cfg(task, play=play)
  _configure_observation_groups(cfg, task)
  return cfg


def unitree_g1_flat_env_cfg(
  task: G1EffortTask, *, play: bool = False
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 flat terrain absolute-effort configuration."""
  if task.terrain != "Flat":
    raise ValueError(f"Expected a Flat task, received {task.task_id}.")
  cfg = _g1_base_env_cfg(task, play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Remove raycast sensor and height scan (no terrain to scan).
  cfg.scene.sensors = tuple(
    s
    for s in (cfg.scene.sensors or ())
    if s.name not in ("terrain_scan", "foot_height_scan")
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  cfg.observations["critic"].terms["foot_height"].params.pop("sensor_name")
  cfg.rewards["foot_clearance"].params.pop("height_sensor_name")

  actor = cfg.observations["actor"]
  if task.actor_obs == "no_imu":
    actor.terms = {
      name: actor.terms[name] for name in ("command", "joint_pos", "actions")
    }
  elif task.actor_obs in ("imu_jpos", "no_ankle"):
    names = ("base_ang_vel", "projected_gravity", "command", "joint_pos", "actions")
    actor.terms = {name: actor.terms[name] for name in names}
    if task.actor_obs == "no_ankle":
      actor.terms["joint_pos"].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=_G1_NO_ANKLE_JOINT_NAMES
      )

  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-2.0, 2.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  _configure_observation_groups(cfg, task)
  return cfg
