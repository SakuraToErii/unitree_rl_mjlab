"""Contracts for absolute-effort velocity tasks."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import onnxruntime
import torch
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointEffortActionCfg, JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm
from mjlab.rl import RslRlModelCfg, RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import get_base_metadata
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.string import resolve_matching_names_values
from rsl_rl.models import MLPModel
from rsl_rl.utils import resolve_callable
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensordict import TensorDict

import src.tasks  # noqa: F401
import src.tasks.effort.mdp as mdp
from src.assets.robots.unitree_g1.g1_constants import (
  ARMATURE_4010,
  ARMATURE_5020,
  ARMATURE_7520_14,
  ARMATURE_7520_22,
)
from src.tasks.effort.config.g1.env_cfgs import (
  G1EffortTask,
  unitree_g1_flat_env_cfg,
  unitree_g1_rough_env_cfg,
)
from src.tasks.effort.config.g1.g1_constants import (
  EFFORT_ACTION_CLIP,
  EFFORT_ACTION_LIMIT,
  EFFORT_ACTION_SCALE,
  EFFORT_ACTION_SCALE_FRACTION,
  EFFORT_STANDING_JOINT_POSITION,
  EFFORT_STANDING_ROOT_HEIGHT,
  get_g1_effort_robot_cfg,
)
from src.tasks.effort.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from src.tasks.effort.rl.exporter import get_effort_metadata
from src.tasks.effort.rl.model_cfg import (
  ChronoCriticModelCfg,
  EffortPpoAlgorithmCfg,
)
from src.tasks.effort.rl.models import (
  ChronoActorModel,
  ChronoCriticModel,
  ResidualMlpModel,
)
from src.tasks.effort.rl.ppo import EffortPPO
from src.tasks.effort.rl.runner import EffortOnPolicyRunner
from src.tasks.effort.rl.training_metrics import (
  EffortLogger,
  append_training_metrics,
  is_metrics_iteration,
)

G1_FLAT_MLP = "Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-L1Pose-CmdCurr"
G1_PRIVILEGED_TASK_IDS = (
  "Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-MLP-L1Pose-CmdCurr-TerrainCurr",
  G1_FLAT_MLP,
  "Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr",
  "Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-MLP-L1Pose-NoCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPos-NoJVel-NoPhase-H5-MLP-L1Pose-NoCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-NoCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H1-MLP-L1Pose-NoCurr",
  "Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H6-ChronoAttn-L1Pose-CmdCurr",
  "Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H6-ChronoAttn-L1Pose-NoCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPos-NoJVel-NoPhase-H6-ChronoAttn-L1Pose-NoCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H6-ChronoAttn-L1Pose-CmdCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H6-ChronoAttn-L1Pose-NoCurr",
  "Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H6-ChronoAttn-L1Pose-CmdCurr-TerrainCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H6-ChronoAttn-L1Pose-CmdCurr",
)
G1_NO_PRIV_CRITIC_IDS = tuple(
  task_id + "-NoPrivCritic"
  for task_id in G1_PRIVILEGED_TASK_IDS
  if "-ChronoAttn-" in task_id
)
G1_EFFORT_TASK_IDS = G1_PRIVILEGED_TASK_IDS + G1_NO_PRIV_CRITIC_IDS

# Every effort task id must spell out its actor observations, history, encoder,
# reward, curriculum and optional critic suffix in this order.
_EFFORT_TASK_ID = re.compile(
  r"Unitree-G1-Effort-0PD-(?P<terrain>Flat|Rough)"
  r"-(?P<imu>IMU|NoIMU)-(?P<jpos>JPos|JPosNoAnkle)-(?P<jvel>JVel|NoJVel)"
  r"-(?P<phase>Phase|NoPhase)(?P<scan>-HeightScan)?"
  r"-(?P<history>H1|H5|H6)-(?P<encoder>MLP|ChronoAttn)"
  r"-L1Pose-(?P<cmd>CmdCurr|NoCurr)(?P<terrain_curr>-TerrainCurr)?"
  r"(?P<no_priv>-NoPrivCritic)?"
)

_G1_ANKLE_JOINTS = (
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
)


VELOCITY_TASK_IDS = (
  "Unitree-G1-Rough",
  "Unitree-G1-Flat",
  "Unitree-G1-23Dof-Rough",
  "Unitree-G1-23Dof-Flat",
  "Unitree-Go2-Rough",
  "Unitree-Go2-Flat",
)


def _last_linear(module: torch.nn.Module) -> torch.nn.Linear:
  layers = [layer for layer in module.modules() if isinstance(layer, torch.nn.Linear)]
  assert layers
  return layers[-1]


class _FakeActionManager:
  def __init__(self, term: ActionTerm) -> None:
    self._terms: dict[str, ActionTerm] = {"joint_effort": term}
    self.active_terms: list[str] = list(self._terms)
    self.action_term_dim: list[int] = [term.action_dim]
    self.prev_action: torch.Tensor = torch.zeros(term.num_envs, term.action_dim)

  def get_term(self, name: str) -> ActionTerm:
    return self._terms[name]


class EffortTaskTest(unittest.TestCase):
  def test_factory_rejects_mismatched_terrain(self) -> None:
    """A direct factory call could build a different terrain than its task ID."""
    for factory, task in (
      (unitree_g1_flat_env_cfg, G1EffortTask(terrain="Rough")),
      (unitree_g1_rough_env_cfg, G1EffortTask(actor_obs="no_ankle")),
    ):
      with self.subTest(task=task.task_id), self.assertRaises(ValueError):
        factory(task)

  def test_effort_loads_without_sibling_tasks(self) -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp) / "src"
      (root / "tasks").mkdir(parents=True)
      for path in ("__init__.py", "assets", "tasks/__init__.py", "tasks/effort"):
        (root / path).symlink_to(src / path, target_is_directory=(src / path).is_dir())
      subprocess.run(
        [
          sys.executable,
          "-B",
          "-c",
          """
import sys
import src.tasks
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from rsl_rl.utils import resolve_callable

for task_id in sys.argv[1:]:
    load_env_cfg(task_id)
    load_env_cfg(task_id, play=True)
    resolve_callable(load_rl_cfg(task_id).actor.class_name)
    resolve_callable(load_rl_cfg(task_id).critic.class_name)
    resolve_callable(load_rl_cfg(task_id).algorithm.class_name)
    assert load_runner_cls(task_id)
""",
          *G1_EFFORT_TASK_IDS,
        ],
        cwd=tmp,
        check=True,
      )

  def test_effort_tasks_are_registered_without_colliding_with_velocity(self) -> None:
    task_ids = list_tasks()
    for task_id in G1_EFFORT_TASK_IDS:
      self.assertIn(task_id, task_ids)
    experiment_names = [
      load_rl_cfg(task_id).experiment_name for task_id in G1_EFFORT_TASK_IDS
    ]
    self.assertEqual(len(set(experiment_names)), len(G1_EFFORT_TASK_IDS))
    for task_id in VELOCITY_TASK_IDS:
      self.assertIn(task_id, task_ids)
      cfg = load_env_cfg(task_id)
      self.assertIn("joint_pos", cfg.actions)
      self.assertIsInstance(cfg.actions["joint_pos"], JointPositionActionCfg)

  def test_actor_overrides_leave_critic_observations_unchanged(self) -> None:
    """Actor scale and phase overrides used to change the critic inputs too."""
    cfg = load_env_cfg(G1_FLAT_MLP)
    actor = cfg.observations["actor"].terms
    critic = cfg.observations["critic"].terms
    original = deepcopy(critic)

    for term in actor.values():
      term.scale = 2.0
    actor["phase"].params["period"] = 0.8

    for name in actor:
      self.assertEqual(critic[name], original[name], name)

  def test_effort_task_ids_describe_their_configs(self) -> None:
    effort_task_ids = {task_id for task_id in list_tasks() if "-Effort-" in task_id}
    self.assertEqual(effort_task_ids, set(G1_EFFORT_TASK_IDS))
    robot = Entity(get_g1_effort_robot_cfg())
    encoder_models = {
      "MLP": ":ResidualMlpModel",
      "ChronoAttn": ":ChronoActorModel",
    }

    for task_id in sorted(effort_task_ids):
      with self.subTest(task_id=task_id):
        match = _EFFORT_TASK_ID.fullmatch(task_id)
        assert match is not None, task_id
        cfg = load_env_cfg(task_id)
        rl_cfg = load_rl_cfg(task_id)
        actor_obs = cfg.observations["actor"]
        terms = set(actor_obs.terms)
        chrono = match["encoder"] == "ChronoAttn"
        actor_groups = ("actor", "actions") if chrono else ("actor",)
        action_terms = () if chrono else ("actions",)
        self.assertEqual("actions" in terms, not chrono)
        self.assertEqual("actions" in cfg.observations, chrono)
        if match["imu"] == "NoIMU":
          self.assertEqual(
            tuple(actor_obs.terms), ("command", "joint_pos", *action_terms)
          )
        elif match["jvel"] == "NoJVel":
          self.assertEqual(
            tuple(actor_obs.terms),
            (
              "base_ang_vel",
              "projected_gravity",
              "command",
              "joint_pos",
              *action_terms,
            ),
          )

        assert cfg.scene.terrain is not None
        self.assertEqual(
          cfg.scene.terrain.terrain_type == "plane", match["terrain"] == "Flat"
        )
        self.assertEqual(
          {"base_ang_vel", "projected_gravity"} <= terms, match["imu"] == "IMU"
        )
        self.assertFalse(
          match["imu"] == "NoIMU"
          and bool({"base_ang_vel", "projected_gravity"} & terms)
        )
        joint_pos_cfg = actor_obs.terms["joint_pos"].params.get("asset_cfg")
        observed = (
          robot.joint_names
          if joint_pos_cfg is None
          else robot.find_joints(joint_pos_cfg.joint_names)[1]
        )
        hides_ankles = not set(_G1_ANKLE_JOINTS) & set(observed)
        self.assertEqual(hides_ankles, match["jpos"] == "JPosNoAnkle")
        self.assertEqual("joint_vel" in terms, match["jvel"] == "JVel")
        self.assertEqual("phase" in terms, match["phase"] == "Phase")
        self.assertEqual("height_scan" in terms, match["scan"] is not None)
        scan = ("height_scan",) if match["scan"] else ()
        privileged_terms = (
          "base_ang_vel",
          "projected_gravity",
          "command",
          "phase",
          "joint_pos",
          "joint_vel",
          "actions",
          *scan,
          "base_lin_vel",
          "foot_height",
          "foot_air_time",
          "foot_contact",
          "foot_contact_forces",
        )
        if match["no_priv"]:
          self.assertNotIn("critic", cfg.observations)
          self.assertEqual(
            rl_cfg.obs_groups, {"actor": actor_groups, "critic": actor_groups}
          )
        else:
          critic_obs = cfg.observations["critic"]
          self.assertEqual(tuple(critic_obs.terms), privileged_terms)
          self.assertEqual(critic_obs.history_length, actor_obs.history_length)
          self.assertFalse(critic_obs.enable_corruption)
          self.assertTrue(critic_obs.flatten_history_dim)
          self.assertEqual(
            rl_cfg.obs_groups, {"actor": actor_groups, "critic": ("critic",)}
          )
        self.assertIs(
          resolve_callable(rl_cfg.critic.class_name),
          ChronoCriticModel if match["no_priv"] else MLPModel,
        )
        self.assertEqual(actor_obs.history_length, int(match["history"][1:]))
        self.assertTrue(
          rl_cfg.actor.class_name.endswith(encoder_models[match["encoder"]])
        )

        self.assertFalse(any(name.startswith("posture_") for name in cfg.rewards))
        self.assertIn("stand_still", cfg.rewards)

        self.assertEqual("command_vel" in cfg.curriculum, match["cmd"] == "CmdCurr")
        self.assertEqual(
          "terrain_levels" in cfg.curriculum, match["terrain_curr"] is not None
        )
        self.assertTrue(rl_cfg.actor.obs_normalization)
        self.assertTrue(rl_cfg.critic.obs_normalization)
        self.assertEqual(
          rl_cfg.experiment_name,
          task_id.removeprefix("Unitree-").replace("-", "_").lower(),
        )

  def test_g1_effort_robot_has_zero_gain_actuators(self) -> None:
    cfg = get_g1_effort_robot_cfg()
    self.assertEqual(cfg.init_state.pos, (0.0, 0.0, EFFORT_STANDING_ROOT_HEIGHT))
    self.assertEqual(cfg.init_state.joint_pos, EFFORT_STANDING_JOINT_POSITION)
    self.assertIsNotNone(cfg.articulation)
    assert cfg.articulation is not None
    self.assertEqual(len(cfg.articulation.actuators), 6)

    for actuator_cfg in cfg.articulation.actuators:
      self.assertIsInstance(actuator_cfg, IdealPdActuatorCfg)
      self.assertEqual(actuator_cfg.stiffness, 0.0)
      self.assertEqual(actuator_cfg.damping, 0.0)

    robot = Entity(cfg)
    controlled_joints = [
      joint_name for actuator in robot.actuators for joint_name in actuator.target_names
    ]
    self.assertEqual(len(controlled_joints), 29)
    self.assertEqual(len(set(controlled_joints)), 29)
    self.assertEqual(set(controlled_joints), set(robot.joint_names))

  def test_g1_effort_applies_unitree_mujoco_joint_defaults(self) -> None:
    robot = Entity(get_g1_effort_robot_cfg())
    model = robot.spec.compile()

    for joint_name in robot.joint_names:
      joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
      dof_id = int(model.jnt_dofadr[joint_id])
      expected_frictionloss = (
        0.1 if joint_name.endswith(("wrist_pitch_joint", "wrist_yaw_joint")) else 0.2
      )
      if joint_name.endswith(("wrist_pitch_joint", "wrist_yaw_joint")):
        expected_armature = ARMATURE_4010
      elif joint_name.endswith(("ankle_pitch_joint", "ankle_roll_joint")) or (
        joint_name in ("waist_pitch_joint", "waist_roll_joint")
      ):
        expected_armature = ARMATURE_5020 * 2
      elif joint_name.endswith(("hip_pitch_joint", "hip_yaw_joint")) or (
        joint_name == "waist_yaw_joint"
      ):
        expected_armature = ARMATURE_7520_14
      elif joint_name.endswith(("hip_roll_joint", "knee_joint")):
        expected_armature = ARMATURE_7520_22
      else:
        expected_armature = ARMATURE_5020
      self.assertAlmostEqual(float(model.dof_damping[dof_id]), 0.05)
      self.assertAlmostEqual(float(model.dof_armature[dof_id]), expected_armature)
      self.assertAlmostEqual(
        float(model.dof_frictionloss[dof_id]), expected_frictionloss
      )

    free_joint_id = mujoco.mj_name2id(
      model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
    )
    free_dof_id = int(model.jnt_dofadr[free_joint_id])
    self.assertEqual(
      model.dof_damping[free_dof_id : free_dof_id + 6].tolist(),
      [0.0] * 6,
    )
    self.assertEqual(
      model.dof_armature[free_dof_id : free_dof_id + 6].tolist(),
      [0.0] * 6,
    )
    self.assertEqual(
      model.dof_frictionloss[free_dof_id : free_dof_id + 6].tolist(),
      [0.0] * 6,
    )

  def test_absolute_effort_action_scales_by_fraction_and_clips_at_y1(self) -> None:
    robot = Entity(get_g1_effort_robot_cfg())
    joint_names = list(robot.joint_names)
    action_cfg = load_env_cfg(G1_FLAT_MLP).actions["joint_effort"]
    self.assertIsInstance(action_cfg, JointEffortActionCfg)
    self.assertEqual(action_cfg.scale, EFFORT_ACTION_SCALE)
    self.assertEqual(action_cfg.offset, 0.0)
    self.assertEqual(action_cfg.clip, EFFORT_ACTION_CLIP)

    indices, _, limits = resolve_matching_names_values(EFFORT_ACTION_LIMIT, joint_names)
    self.assertEqual(sorted(indices), list(range(29)))
    self.assertEqual(len(limits), 29)

    env = Mock(spec=ManagerBasedRlEnv)
    env.num_envs = 2
    env.device = "cpu"
    env.scene = {"robot": robot}
    action = action_cfg.build(env)
    self.assertEqual(action.target_names, joint_names)
    expected_y1 = torch.tensor(
      [
        next(
          limit
          for joint_expr, limit in EFFORT_ACTION_LIMIT.items()
          if re.fullmatch(joint_expr, name)
        )
        for name in joint_names
      ]
    )

    action.process_actions(torch.zeros(2, 29))
    torch.testing.assert_close(action._processed_actions, torch.zeros(2, 29))

    action.process_actions(torch.ones(2, 29))
    torch.testing.assert_close(
      action._processed_actions[0], EFFORT_ACTION_SCALE_FRACTION * expected_y1
    )

    saturate = 1.0 / EFFORT_ACTION_SCALE_FRACTION
    action.process_actions(torch.full((2, 29), saturate))
    torch.testing.assert_close(action._processed_actions[0], expected_y1)

    action.process_actions(torch.full((2, 29), 100.0))
    torch.testing.assert_close(action._processed_actions[0], expected_y1)

  def test_effort_export_metadata_uses_torque_action_contract(self) -> None:
    cfg = load_env_cfg(G1_FLAT_MLP)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
      with self.assertRaises(KeyError):
        get_base_metadata(env, "test-effort")

      metadata = get_effort_metadata(env, "test-effort")
      joint_names = list(env.scene["robot"].joint_names)
      self.assertEqual(metadata["run_path"], "test-effort")
      self.assertEqual(metadata["action_term"], "joint_effort")
      self.assertEqual(metadata["action_names"], joint_names)
      for actual, expected in zip(
        metadata["action_offset"],
        [0.0] * len(joint_names),
        strict=True,
      ):
        self.assertAlmostEqual(actual, expected, places=5)
      expected_scale = [
        next(
          EFFORT_ACTION_SCALE_FRACTION * limit
          for joint_expr, limit in EFFORT_ACTION_LIMIT.items()
          if re.fullmatch(joint_expr, name)
        )
        for name in joint_names
      ]
      for actual, expected in zip(
        metadata["action_scale"], expected_scale, strict=True
      ):
        self.assertAlmostEqual(actual, expected, places=5)
      expected_clip = [
        [
          -next(
            limit
            for joint_expr, limit in EFFORT_ACTION_LIMIT.items()
            if re.fullmatch(joint_expr, name)
          ),
          next(
            limit
            for joint_expr, limit in EFFORT_ACTION_LIMIT.items()
            if re.fullmatch(joint_expr, name)
          ),
        ]
        for name in joint_names
      ]
      for actual, expected in zip(metadata["action_clip"], expected_clip, strict=True):
        for actual_bound, expected_bound in zip(actual, expected, strict=True):
          self.assertAlmostEqual(actual_bound, expected_bound, places=5)
      self.assertEqual(metadata["joint_stiffness"], [0.0] * len(joint_names))
      self.assertEqual(metadata["joint_damping"], [0.0] * len(joint_names))
      self.assertNotEqual(
        metadata["action_clip"][joint_names.index("left_ankle_pitch_joint")],
        [-50.0, 50.0],
      )
      self.assertEqual(len(metadata["joint_effort_limit"]), len(joint_names))
    finally:
      env.close()

  def test_g1_effort_rewards_use_walkable_pose_split(self) -> None:
    cfg = load_env_cfg(G1_FLAT_MLP)

    self.assertNotIn("pose", cfg.rewards)
    self.assertIs(cfg.rewards["stand_still"].func, mdp.stand_still)
    self.assertEqual(mdp.stand_still.__module__, "src.tasks.effort.mdp.rewards")
    self.assertEqual(cfg.rewards["stand_still"].weight, -1.0)
    self.assertEqual(cfg.rewards["stand_still"].params["command_threshold"], 0.1)
    self.assertNotIn("action_rate_l2", cfg.rewards)
    self.assertEqual(cfg.rewards["joint_deviation_arms"].weight, -0.3)
    self.assertEqual(
      cfg.rewards["joint_deviation_arms"].params["asset_cfg"].joint_names,
      (".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*"),
    )
    self.assertEqual(
      cfg.rewards["joint_deviation_waists"].params["asset_cfg"].joint_names,
      ("waist.*",),
    )
    self.assertEqual(cfg.rewards["joint_deviation_waists"].weight, -1.0)
    self.assertEqual(
      cfg.rewards["joint_deviation_legs"].params["asset_cfg"].joint_names,
      (".*_hip_roll_joint", ".*_hip_yaw_joint"),
    )
    self.assertEqual(cfg.rewards["joint_deviation_legs"].weight, -1.0)
    self.assertEqual(cfg.rewards["body_orientation_l2"].weight, -4.0)
    self.assertEqual(cfg.rewards["body_ang_vel"].weight, -0.15)
    for term_name in (
      "joint_deviation_arms",
      "joint_deviation_waists",
      "joint_deviation_legs",
    ):
      joint_names = cfg.rewards[term_name].params["asset_cfg"].joint_names
      self.assertFalse(
        any("hip_pitch" in name or "knee" in name for name in joint_names)
      )
    self.assertEqual(cfg.rewards["base_height"].weight, -10.0)
    self.assertEqual(
      cfg.rewards["base_height"].params["target_height"],
      EFFORT_STANDING_ROOT_HEIGHT,
    )
    self.assertEqual(cfg.rewards["base_height"].params["deadzone"], 0.02)
    self.assertIn("effort_action_rate_l2", cfg.rewards)
    self.assertEqual(
      cfg.actions["joint_effort"].offset,
      0.0,
    )
    self.assertEqual(cfg.actions["joint_effort"].scale, EFFORT_ACTION_SCALE)
    self.assertIn("nan_detection", cfg.terminations)
    self.assertEqual(cfg.rewards["foot_gait"].weight, 5.0)
    self.assertEqual(cfg.rewards["foot_gait"].params["period"], 0.6)
    self.assertEqual(cfg.rewards["feet_air_time"].weight, 2.0)
    self.assertEqual(cfg.rewards["feet_air_time"].params["threshold"], 0.30)
    self.assertEqual(
      cfg.rewards["feet_air_time"].params["sensor_name"],
      "feet_ground_contact",
    )
    self.assertEqual(cfg.rewards["feet_air_time"].params["command_name"], "twist")

  def test_effort_action_rate_uses_processed_torque_fraction(self) -> None:
    robot = Entity(get_g1_effort_robot_cfg())
    env = Mock(spec=ManagerBasedRlEnv)
    env.num_envs = 2
    env.device = "cpu"
    env.scene = {"robot": robot}
    action = load_env_cfg(G1_FLAT_MLP).actions["joint_effort"].build(env)
    action_manager = _FakeActionManager(action)
    env.action_manager = action_manager

    action.process_actions(torch.zeros(2, action.action_dim))
    torch.testing.assert_close(mdp.effort_action_rate_l2(env), torch.zeros(2))

    current_raw = torch.zeros(2, action.action_dim)
    current_raw[:, 0] = 1.0
    action_manager.prev_action = torch.zeros_like(current_raw)
    action.process_actions(current_raw)
    torch.testing.assert_close(
      mdp.effort_action_rate_l2(env),
      torch.full((2,), EFFORT_ACTION_SCALE_FRACTION**2),
      atol=1.0e-6,
      rtol=0.0,
    )

    ankle_index = action.target_names.index("left_ankle_pitch_joint")
    current_raw.zero_()
    current_raw[:, ankle_index] = 100.0
    action_manager.prev_action = torch.zeros_like(current_raw)
    action.process_actions(current_raw)
    torch.testing.assert_close(
      mdp.effort_action_rate_l2(env), torch.ones(2), atol=1.0e-6, rtol=0.0
    )

  def test_effort_rewards_use_torque_and_pose_data(self) -> None:
    robot = Entity(get_g1_effort_robot_cfg())
    action_env = Mock(spec=ManagerBasedRlEnv)
    action_env.num_envs = 2
    action_env.device = "cpu"
    action_env.scene = {"robot": robot}
    action = load_env_cfg(G1_FLAT_MLP).actions["joint_effort"].build(action_env)
    action_manager = _FakeActionManager(action)
    action_env.action_manager = action_manager

    raw_action = torch.zeros(2, action.action_dim)
    hip_pitch_index = action.target_names.index("left_hip_pitch_joint")
    raw_action[:, hip_pitch_index] = 1.0
    action.process_actions(raw_action)

    asset = SimpleNamespace(
      data=SimpleNamespace(
        joint_vel=torch.zeros(2, action.action_dim),
        joint_pos=torch.zeros(2, action.action_dim),
        default_joint_pos=torch.zeros(2, action.action_dim),
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.789733], [0.0, 0.0, 0.789733]]),
      )
    )
    action_env.scene = {"robot": asset}

    torch.testing.assert_close(mdp.energy(action_env), torch.zeros(2))
    asset.data.joint_vel[:, hip_pitch_index] = 1.0
    hip_peak = EFFORT_ACTION_LIMIT[r".*_hip_pitch_joint"]
    torch.testing.assert_close(
      mdp.energy(action_env),
      torch.full((2,), EFFORT_ACTION_SCALE_FRACTION * hip_peak),
    )

    joint_cfg = mdp.SceneEntityCfg("robot", joint_ids=[0, 1])
    torch.testing.assert_close(
      mdp.joint_deviation_l1(action_env, asset_cfg=joint_cfg), torch.zeros(2)
    )
    asset.data.joint_pos[:, 0] = 0.25
    torch.testing.assert_close(
      mdp.joint_deviation_l1(action_env, asset_cfg=joint_cfg),
      torch.full((2,), 0.25),
    )

    torch.testing.assert_close(
      mdp.base_height_l2(action_env, target_height=0.789733),
      torch.zeros(2),
    )
    torch.testing.assert_close(
      mdp.base_height_l2(action_env, target_height=0.7),
      torch.full((2,), (0.789733 - 0.7) ** 2),
    )
    asset.data.root_link_pos_w[:, 2] = 0.80
    torch.testing.assert_close(
      mdp.base_height_l2(action_env, target_height=0.78, deadzone=0.02),
      torch.zeros(2),
    )
    asset.data.root_link_pos_w[:, 2] = 0.82
    torch.testing.assert_close(
      mdp.base_height_l2(action_env, target_height=0.78, deadzone=0.02),
      torch.full((2,), 0.02**2),
    )

  def test_chrono_variants_split_action_history_from_state(self) -> None:
    for task_id in G1_PRIVILEGED_TASK_IDS:
      if "-ChronoAttn-" not in task_id:
        continue
      base_cfg = load_env_cfg(task_id.replace("-H6-ChronoAttn-", "-H5-MLP-"))
      chrono_cfg = load_env_cfg(task_id)
      self.assertEqual(base_cfg.rewards, chrono_cfg.rewards)
      self.assertEqual(base_cfg.curriculum, chrono_cfg.curriculum)
      state_terms = base_cfg.observations["actor"].terms.copy()
      action_term = state_terms.pop("actions")
      self.assertEqual(chrono_cfg.observations["actor"].terms, state_terms)
      self.assertEqual(
        tuple(chrono_cfg.observations["actor"].terms), tuple(state_terms)
      )
      actions = chrono_cfg.observations["actions"]
      self.assertEqual(actions.terms, {"actions": action_term})
      self.assertIs(action_term.func, mdp.last_action)
      self.assertTrue(actions.concatenate_terms)
      self.assertFalse(actions.enable_corruption)
      self.assertEqual(actions.history_length, 6)
      self.assertFalse(actions.flatten_history_dim)
      self.assertEqual(
        base_cfg.observations["critic"].terms, chrono_cfg.observations["critic"].terms
      )
      self.assertEqual(base_cfg.observations["actor"].history_length, 5)
      self.assertTrue(base_cfg.observations["actor"].flatten_history_dim)
      self.assertEqual(base_cfg.observations["critic"].history_length, 5)
      self.assertTrue(base_cfg.observations["critic"].flatten_history_dim)
      self.assertEqual(chrono_cfg.observations["actor"].history_length, 6)
      self.assertFalse(chrono_cfg.observations["actor"].flatten_history_dim)
      self.assertEqual(chrono_cfg.observations["critic"].history_length, 6)
      self.assertTrue(chrono_cfg.observations["critic"].flatten_history_dim)

      no_priv = load_env_cfg(task_id + "-NoPrivCritic")
      self.assertEqual(no_priv.rewards, base_cfg.rewards)
      self.assertEqual(no_priv.curriculum, base_cfg.curriculum)
      self.assertEqual(no_priv.observations["actor"], chrono_cfg.observations["actor"])
      self.assertNotIn("critic", no_priv.observations)

  def test_nonprivileged_critic_shares_actor_observation_stream(self) -> None:
    privileged = {
      "base_lin_vel",
      "foot_height",
      "foot_air_time",
      "foot_contact",
      "foot_contact_forces",
    }
    for task_id in G1_NO_PRIV_CRITIC_IDS:
      rl_cfg = load_rl_cfg(task_id)
      self.assertEqual(
        rl_cfg.obs_groups,
        {"actor": ("actor", "actions"), "critic": ("actor", "actions")},
      )
      for play in (False, True):
        with self.subTest(task_id=task_id, play=play):
          cfg = load_env_cfg(task_id, play=play)
          actor = cfg.observations["actor"]
          base = load_env_cfg(task_id.removesuffix("-NoPrivCritic"), play=play)
          self.assertEqual(actor, base.observations["actor"])
          self.assertEqual(cfg.observations["actions"], base.observations["actions"])
          self.assertNotIn("critic", cfg.observations)
          self.assertEqual(
            cfg.rewards["foot_clearance"], base.rewards["foot_clearance"]
          )
          self.assertEqual(actor.enable_corruption, not play)
          self.assertFalse(actor.flatten_history_dim)
          self.assertTrue(privileged.isdisjoint(actor.terms))
          self.assertIsNotNone(actor.terms["joint_pos"].noise)
          self.assertTrue(actor.terms["joint_pos"].params["biased"])

  def test_nonprivileged_mlp_shares_flattened_actor_history(self) -> None:
    task = G1EffortTask(actor_obs="no_imu", privileged_critic=False)
    cfg = unitree_g1_flat_env_cfg(task)
    actor = cfg.observations["actor"]
    self.assertNotIn("critic", cfg.observations)
    self.assertEqual(tuple(actor.terms), ("command", "joint_pos", "actions"))
    self.assertTrue(actor.flatten_history_dim)
    self.assertEqual(actor.history_length, 5)
    self.assertTrue(actor.enable_corruption)
    self.assertIsNotNone(actor.terms["joint_pos"].noise)
    rl_cfg = unitree_g1_ppo_runner_cfg(task)
    self.assertEqual(rl_cfg.obs_groups, {"actor": ("actor",), "critic": ("actor",)})
    self.assertEqual(rl_cfg.critic, load_rl_cfg(G1_FLAT_MLP).critic)

  def test_noimu_actor_keeps_command_joint_position_and_previous_action(self) -> None:
    cfg = load_env_cfg(
      "Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr"
    )
    play_cfg = load_env_cfg(
      "Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr",
      play=True,
    )

    self.assertEqual(
      set(cfg.observations["actor"].terms),
      {"joint_pos", "command", "actions"},
    )
    self.assertEqual(
      set(play_cfg.observations["actor"].terms),
      {"joint_pos", "command", "actions"},
    )
    self.assertFalse(play_cfg.observations["actor"].enable_corruption)

    self.assertEqual(cfg.observations["actor"].history_length, 5)
    self.assertTrue(cfg.observations["actor"].flatten_history_dim)

    chrono_cfg = load_env_cfg(
      "Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H6-ChronoAttn-L1Pose-CmdCurr"
    )
    self.assertEqual(
      set(chrono_cfg.observations["actor"].terms),
      {"joint_pos", "command"},
    )
    self.assertFalse(chrono_cfg.observations["actor"].flatten_history_dim)
    self.assertTrue(
      load_rl_cfg(
        "Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H6-ChronoAttn-L1Pose-CmdCurr"
      ).actor.class_name.endswith(":ChronoActorModel")
    )

  def test_imu_noankle_actor_keeps_imu_and_drops_ankle_encoders(
    self,
  ) -> None:
    cfg = load_env_cfg(
      "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr"
    )
    play_cfg = load_env_cfg(
      "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr",
      play=True,
    )
    chrono_cfg = load_env_cfg(
      "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H6-ChronoAttn-L1Pose-CmdCurr"
    )

    self.assertEqual(
      set(cfg.observations["actor"].terms),
      {
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "command",
        "actions",
      },
    )
    self.assertEqual(
      set(play_cfg.observations["actor"].terms),
      {
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "command",
        "actions",
      },
    )
    self.assertNotIn("joint_vel", cfg.observations["actor"].terms)
    self.assertNotIn("phase", cfg.observations["actor"].terms)
    self.assertFalse(play_cfg.observations["actor"].enable_corruption)
    self.assertNotIn("asset_cfg", cfg.observations["critic"].terms["joint_pos"].params)
    self.assertNotIn("asset_cfg", cfg.observations["actor"].terms["actions"].params)
    flat_cfg = load_env_cfg(G1_FLAT_MLP)
    self.assertEqual(cfg.curriculum, flat_cfg.curriculum)
    self.assertIn("command_vel", cfg.curriculum)
    self.assertEqual(play_cfg.curriculum, {})
    self.assertEqual(chrono_cfg.curriculum, cfg.curriculum)
    stages = cfg.curriculum["command_vel"].params["velocity_stages"]
    self.assertEqual(stages[1]["step"], 20000 * 24)
    self.assertEqual(stages[2]["step"], 30000 * 24)

    robot = Entity(get_g1_effort_robot_cfg())
    keep_names = (
      cfg.observations["actor"].terms["joint_pos"].params["asset_cfg"].joint_names
    )
    _, observed_joints = robot.find_joints(keep_names)
    dropped = [name for name in robot.joint_names if name not in observed_joints]
    self.assertEqual(dropped, list(_G1_ANKLE_JOINTS))
    self.assertEqual(len(observed_joints), 25)
    self.assertEqual(len(robot.joint_names), 29)

    action_cfg = cfg.actions["joint_effort"]
    self.assertEqual(action_cfg.actuator_names, (".*",))

    twist_cmd = cfg.commands["twist"]
    self.assertEqual(twist_cmd.ranges.lin_vel_x, (-2.0, 2.0))
    self.assertEqual(twist_cmd.ranges.lin_vel_y, (-1.0, 1.0))
    self.assertEqual(twist_cmd.ranges.ang_vel_z, (-1.0, 1.0))

    self.assertEqual(
      set(chrono_cfg.observations["actor"].terms),
      {
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "command",
      },
    )
    self.assertFalse(chrono_cfg.observations["actor"].flatten_history_dim)
    self.assertTrue(
      load_rl_cfg(
        "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr"
      ).actor.class_name.endswith(":ResidualMlpModel")
    )
    self.assertTrue(
      load_rl_cfg(
        "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H6-ChronoAttn-L1Pose-CmdCurr"
      ).actor.class_name.endswith(":ChronoActorModel")
    )
    no_curr_mlp = load_env_cfg(
      "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-NoCurr"
    )
    self.assertNotIn("command_vel", no_curr_mlp.curriculum)
    self.assertNotIn("terrain_levels", no_curr_mlp.curriculum)
    self.assertEqual(no_curr_mlp.commands["twist"].ranges.lin_vel_x, (-2.0, 2.0))
    self.assertEqual(no_curr_mlp.commands["twist"].ranges.lin_vel_y, (-1.0, 1.0))
    self.assertEqual(no_curr_mlp.commands["twist"].ranges.ang_vel_z, (-1.0, 1.0))
    self.assertEqual(
      set(no_curr_mlp.observations["actor"].terms),
      set(cfg.observations["actor"].terms),
    )
    self.assertEqual(no_curr_mlp.observations["actor"].history_length, 5)
    self.assertTrue(no_curr_mlp.observations["actor"].flatten_history_dim)
    self.assertTrue(
      load_rl_cfg(
        "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-NoCurr"
      ).actor.class_name.endswith(":ResidualMlpModel")
    )
    h1_no_curr_mlp = load_env_cfg(
      "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H1-MLP-L1Pose-NoCurr"
    )
    self.assertNotIn("command_vel", h1_no_curr_mlp.curriculum)
    self.assertNotIn("terrain_levels", h1_no_curr_mlp.curriculum)
    self.assertEqual(h1_no_curr_mlp.commands["twist"].ranges.lin_vel_x, (-2.0, 2.0))
    self.assertEqual(h1_no_curr_mlp.commands["twist"].ranges.lin_vel_y, (-1.0, 1.0))
    self.assertEqual(h1_no_curr_mlp.commands["twist"].ranges.ang_vel_z, (-1.0, 1.0))
    self.assertEqual(
      set(h1_no_curr_mlp.observations["actor"].terms),
      set(cfg.observations["actor"].terms),
    )
    self.assertEqual(
      set(h1_no_curr_mlp.observations["critic"].terms),
      set(cfg.observations["critic"].terms),
    )
    self.assertEqual(h1_no_curr_mlp.observations["actor"].history_length, 1)
    self.assertEqual(h1_no_curr_mlp.observations["critic"].history_length, 1)
    self.assertTrue(h1_no_curr_mlp.observations["actor"].flatten_history_dim)
    self.assertTrue(h1_no_curr_mlp.observations["critic"].flatten_history_dim)
    self.assertTrue(
      load_rl_cfg(
        "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H1-MLP-L1Pose-NoCurr"
      ).actor.class_name.endswith(":ResidualMlpModel")
    )
    no_curr_chrono = load_env_cfg(
      "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H6-ChronoAttn-L1Pose-NoCurr"
    )
    self.assertNotIn("command_vel", no_curr_chrono.curriculum)
    self.assertNotIn("terrain_levels", no_curr_chrono.curriculum)
    self.assertEqual(no_curr_chrono.commands["twist"].ranges.lin_vel_x, (-2.0, 2.0))
    self.assertEqual(no_curr_chrono.commands["twist"].ranges.lin_vel_y, (-1.0, 1.0))
    self.assertEqual(no_curr_chrono.commands["twist"].ranges.ang_vel_z, (-1.0, 1.0))
    self.assertEqual(
      set(no_curr_chrono.observations["actor"].terms),
      set(chrono_cfg.observations["actor"].terms),
    )
    self.assertEqual(no_curr_chrono.observations["actor"].history_length, 6)
    self.assertFalse(no_curr_chrono.observations["actor"].flatten_history_dim)
    self.assertTrue(
      load_rl_cfg(
        "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H6-ChronoAttn-L1Pose-NoCurr"
      ).actor.class_name.endswith(":ChronoActorModel")
    )

  def test_all_effort_variants_use_joint_effort_actions(self) -> None:
    for task_id in G1_EFFORT_TASK_IDS:
      cfg = load_env_cfg(task_id)
      self.assertEqual(list(cfg.actions), ["joint_effort"])
      action_cfg = cfg.actions["joint_effort"]
      self.assertIsInstance(action_cfg, JointEffortActionCfg)
      self.assertEqual(action_cfg.offset, 0.0)
      self.assertIsInstance(action_cfg.scale, dict)
      self.assertIsInstance(action_cfg.clip, dict)
      self.assertEqual(set(action_cfg.scale), set(action_cfg.clip))
      for expr, scale in action_cfg.scale.items():
        lo, hi = action_cfg.clip[expr]
        self.assertEqual(lo, -hi)
        self.assertAlmostEqual(scale, EFFORT_ACTION_SCALE_FRACTION * hi)
      self.assertIn("nan_detection", cfg.terminations)

  def test_ppo_configs_use_effort_initialization_and_chrono_model(self) -> None:
    ppo_cfg = load_rl_cfg(G1_FLAT_MLP)
    chrono_cfg = load_rl_cfg(G1_FLAT_MLP.replace("-H5-MLP-", "-H6-ChronoAttn-"))
    expected_mlp_distribution = {
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
      "std_range": (1e-3, 2.0),
    }
    expected_chrono_distribution = {
      **expected_mlp_distribution,
      "std_type": "log",
    }

    self.assertTrue(ppo_cfg.actor.class_name.endswith(":ResidualMlpModel"))
    self.assertTrue(chrono_cfg.actor.class_name.endswith(":ChronoActorModel"))
    self.assertIs(resolve_callable(ppo_cfg.actor.class_name), ResidualMlpModel)
    self.assertIs(resolve_callable(chrono_cfg.actor.class_name), ChronoActorModel)
    self.assertEqual(ppo_cfg.actor.distribution_cfg, expected_mlp_distribution)
    self.assertEqual(chrono_cfg.actor.distribution_cfg, expected_chrono_distribution)
    self.assertTrue(ppo_cfg.actor.obs_normalization)
    self.assertTrue(chrono_cfg.actor.obs_normalization)
    self.assertTrue(ppo_cfg.critic.obs_normalization)
    self.assertTrue(chrono_cfg.critic.obs_normalization)
    self.assertIsNone(ppo_cfg.clip_actions)
    self.assertIsNone(chrono_cfg.clip_actions)
    self.assertEqual(ppo_cfg.algorithm.entropy_coef, 0.001)
    self.assertEqual(chrono_cfg.algorithm.entropy_coef, 0.001)
    self.assertIs(resolve_callable(ppo_cfg.algorithm.class_name), EffortPPO)
    self.assertIs(resolve_callable(chrono_cfg.algorithm.class_name), EffortPPO)
    self.assertEqual(ppo_cfg.algorithm.min_learning_rate, 1e-5)
    self.assertEqual(chrono_cfg.algorithm.min_learning_rate, 1e-5)
    self.assertEqual(chrono_cfg.algorithm.max_learning_rate, 1e-2)
    with self.assertRaises(ValueError):
      EffortPpoAlgorithmCfg(min_learning_rate=0.0)
    with self.assertRaises(ValueError):
      EffortPpoAlgorithmCfg(min_learning_rate=1e-4, max_learning_rate=1e-5)
    self.assertEqual(ppo_cfg.max_iterations, 50_000)
    self.assertEqual(chrono_cfg.max_iterations, 50_000)
    self.assertEqual(ppo_cfg.save_interval, 1000)
    self.assertEqual(chrono_cfg.save_interval, 1000)
    self.assertEqual(ppo_cfg.seed, 3407)
    self.assertEqual(chrono_cfg.seed, 3407)
    self.assertIsNone(ppo_cfg.torch_compile_mode)
    self.assertEqual(chrono_cfg.torch_compile_mode, "auto")
    self.assertFalse(ppo_cfg.amp_bf16)
    self.assertFalse(chrono_cfg.amp_bf16)
    self.assertEqual(load_env_cfg(G1_FLAT_MLP).scene.num_envs, 4096)
    self.assertEqual(load_env_cfg(G1_FLAT_MLP, play=True).scene.num_envs, 1)

    serialized_chrono_cfg = asdict(chrono_cfg)
    self.assertEqual(serialized_chrono_cfg["actor"]["history_length"], 6)
    self.assertEqual(serialized_chrono_cfg["actor"]["num_heads"], 8)
    self.assertEqual(serialized_chrono_cfg["actor"]["encoder_hidden_dim"], 128)
    self.assertEqual(serialized_chrono_cfg["actor"]["token_hidden_dim"], 256)

    for task_id in G1_EFFORT_TASK_IDS:
      registered_cfg = load_rl_cfg(task_id)
      critic = registered_cfg.critic
      self.assertEqual(critic.hidden_dims, (512, 256, 128))
      self.assertEqual(critic.activation, "elu")
      self.assertIsNone(critic.distribution_cfg)
      if task_id.endswith("-NoPrivCritic"):
        self.assertIsInstance(critic, ChronoCriticModelCfg)
        self.assertEqual(critic.history_length, registered_cfg.actor.history_length)
        self.assertEqual(critic.encoder_hidden_dim, 128)
        self.assertEqual(critic.token_hidden_dim, 256)
        self.assertEqual(critic.num_heads, 8)
        self.assertEqual(
          registered_cfg.obs_groups,
          {"actor": ("actor", "actions"), "critic": ("actor", "actions")},
        )
        original = load_rl_cfg(task_id.removesuffix("-NoPrivCritic"))
        self.assertEqual(
          replace(
            registered_cfg,
            critic=original.critic,
            obs_groups=original.obs_groups,
            experiment_name=original.experiment_name,
          ),
          original,
        )
      else:
        self.assertEqual(
          critic,
          RslRlModelCfg(
            hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True
          ),
        )
      if "-ChronoAttn-" in task_id:
        self.assertEqual(registered_cfg.actor, chrono_cfg.actor, task_id)
        self.assertIs(load_runner_cls(task_id), EffortOnPolicyRunner)
      self.assertTrue(
        registered_cfg.actor.obs_normalization,
        task_id,
      )
      self.assertTrue(
        registered_cfg.critic.obs_normalization,
        task_id,
      )

  def test_residual_mlp_centers_actor_output(self) -> None:
    batch_size = 8
    output_dim = 29
    mlp_cfg = load_rl_cfg(G1_FLAT_MLP).actor
    mlp_obs = TensorDict(
      {"actor": torch.zeros(batch_size, 64)}, batch_size=[batch_size]
    )
    mlp = ResidualMlpModel(
      mlp_obs,
      {"actor": ["actor"]},
      "actor",
      output_dim,
      hidden_dims=(64, 32),
      activation=mlp_cfg.activation,
      obs_normalization=mlp_cfg.obs_normalization,
      distribution_cfg=mlp_cfg.distribution_cfg,
      output_gain=mlp_cfg.output_gain,
    )
    mlp_output_layer = _last_linear(mlp.mlp)
    torch.testing.assert_close(
      mlp_output_layer.weight.norm(dim=1),
      torch.full((output_dim,), 0.01),
      atol=1.0e-6,
      rtol=1.0e-5,
    )
    torch.testing.assert_close(
      mlp_output_layer.bias, torch.zeros_like(mlp_output_layer.bias)
    )

  @torch.no_grad()
  def test_chrono_rollout_pairs_each_state_with_its_applied_action(self) -> None:
    """Check reset backfill, partial history and eviction against actual transitions."""
    task = G1EffortTask(encoder="ChronoAttn", privileged_critic=False)
    cfg = load_env_cfg(task.task_id)
    cfg.scene.num_envs = 2
    cfg.seed = 47
    env = ManagerBasedRlEnv(cfg, device="cpu")
    self.addCleanup(env.close)
    rl_cfg = load_rl_cfg(task.task_id)
    rl_cfg.actor.obs_normalization = False  # Compare raw sensor and action values.
    runner = EffortOnPolicyRunner(RslRlVecEnvWrapper(env), asdict(rl_cfg))
    actor = runner.alg.get_policy()
    encoder = actor.encoder
    obs, _ = runner.env.reset()
    zero = torch.zeros(cfg.scene.num_envs, runner.env.num_actions)
    first = torch.cat((obs["actor"][:, -1], zero), dim=-1)
    past = [first] * (task.history_length - 1)
    with (
      patch.object(encoder.token, "forward", wraps=encoder.token.forward) as token,
      patch.object(encoder.query, "forward", wraps=encoder.query.forward) as query,
      patch.object(
        encoder.current, "forward", wraps=encoder.current.forward
      ) as current,
    ):
      for step in range(task.history_length + 2):
        with self.subTest(step=step):
          if step:
            action = torch.full_like(zero, step * 0.01)
            past.append(torch.cat((obs["actor"][:, -1], action), dim=-1))
            obs, _, dones, _ = runner.env.step(action)
            self.assertFalse(dones.any())
          actor(obs)
          expected = torch.stack(past[-(task.history_length - 1) :], dim=1)
          torch.testing.assert_close(token.call_args.args[0], expected, rtol=0, atol=0)
          for projection in (query, current):
            torch.testing.assert_close(
              projection.call_args.args[0], obs["actor"][:, -1], rtol=0, atol=0
            )

  def test_chrono_runner_ppo_update_save_load_and_diagnostics(self) -> None:
    for privileged in (True, False):
      task_id = G1EffortTask(
        actor_obs="no_ankle", encoder="ChronoAttn", privileged_critic=privileged
      ).task_id
      with self.subTest(task_id=task_id), tempfile.TemporaryDirectory() as tmp:
        cfg = load_env_cfg(task_id)
        cfg.scene.num_envs = 2
        rl_cfg = load_rl_cfg(task_id)
        rl_cfg.num_steps_per_env = 4
        rl_cfg.algorithm.num_learning_epochs = 1
        rl_cfg.algorithm.num_mini_batches = 2
        rl_cfg.amp_bf16 = True
        env = ManagerBasedRlEnv(cfg, device="cpu")
        self.addCleanup(env.close)
        runner = EffortOnPolicyRunner(
          RslRlVecEnvWrapper(env), asdict(rl_cfg), log_dir=tmp
        )
        actor, critic = runner.alg.get_policy(), runner.alg.critic
        self.assertIsInstance(actor, ChronoActorModel)
        self.assertFalse(actor.amp_bf16)
        self.assertIs(type(critic), MLPModel if privileged else ChronoCriticModel)
        if not privileged:
          self.assertTrue(critic.amp_bf16)
        obs = runner.env.get_observations()
        self.assertEqual(obs["actor"].shape, (2, 6, 34))
        self.assertEqual(obs["actions"].shape, (2, 6, 29))
        self.assertEqual(actor.encoder.temporal.past_dist.shape, (5, 5))
        self.assertEqual(actor.encoder.readout.readout_dist.shape, (5,))
        if privileged:
          self.assertEqual(obs["critic"].shape, (2, 6 * 113))
        else:
          self.assertNotIn("critic", obs)
          self.assertEqual(critic.encoder.temporal.past_dist.shape, (5, 5))
          self.assertEqual(critic.encoder.readout.readout_dist.shape, (5,))
          # Distinguish the two models' metrics even at initialization.
          with torch.no_grad():
            critic.encoder.readout.q_norm.weight.fill_(1.5)
        for _ in range(rl_cfg.num_steps_per_env):
          with torch.inference_mode():
            actions = runner.alg.act(obs)
            values = critic(obs)
            self.assertEqual(actions.shape, (2, 29))
            self.assertEqual(values.shape, (2, 1))
            self.assertTrue(torch.isfinite(values).all())
            torch.testing.assert_close(runner.alg.transition.values, values)
            obs, rewards, dones, extras = runner.env.step(actions)
            runner.alg.process_env_step(obs, rewards, dones, extras)
        with torch.inference_mode():
          runner.alg.compute_returns(obs)
        losses = runner.alg.update()
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in losses.values()))

        ckpt_path = str(Path(tmp) / "model_1.pt")
        runner.save(ckpt_path)
        legacy_cfg = asdict(rl_cfg)
        legacy_cfg["actor"]["amp_bf16"] = True
        reloaded = EffortOnPolicyRunner(runner.env, legacy_cfg, log_dir=None)
        self.assertFalse(reloaded.alg.get_policy().amp_bf16)
        reloaded.load(ckpt_path, strict=True)
        torch.testing.assert_close(
          reloaded.alg.get_policy().state_dict(), actor.state_dict()
        )
        torch.testing.assert_close(
          reloaded.alg.critic.state_dict(), critic.state_dict()
        )

        logger = runner.logger
        self.assertIsInstance(logger, EffortLogger)
        logger.init_logging_writer()
        assert logger.writer is not None
        logger.log(
          it=7,
          start_it=0,
          total_it=10,
          collect_time=1.0,
          learn_time=1.0,
          loss_dict=losses,
          learning_rate=runner.alg.learning_rate,
          action_std=actor.output_std,
          rnd_weight=None,
        )
        logger.writer.close()
        events = EventAccumulator(tmp).Reload()
        tags = {key for key in events.Tags()["scalars"] if key.startswith("ChronoAttn")}
        expected = actor.diagnostics()
        if not privileged:
          critic_metrics = critic.diagnostics()
          self.assertEqual(
            set(critic_metrics),
            {key.replace("ChronoAttn/", "ChronoAttnCritic/") for key in expected},
          )
          expected.update(critic_metrics)
        self.assertEqual(tags, set(expected))
        for tag, value in expected.items():
          (event,) = events.Scalars(tag)
          self.assertEqual(event.step, 7)
          self.assertAlmostEqual(event.value, value, places=6)

  def test_chrono_runner_initialization_and_policy_exports(self) -> None:
    batch_size, output_dim = 8, 29
    task_id = G1_FLAT_MLP.replace("-H5-MLP-", "-H6-ChronoAttn-")
    cfg = load_env_cfg(task_id, play=True)
    cfg.scene.num_envs = batch_size
    env = ManagerBasedRlEnv(cfg, device="cpu")
    self.addCleanup(env.close)
    runner = EffortOnPolicyRunner(RslRlVecEnvWrapper(env), asdict(load_rl_cfg(task_id)))
    actor = runner.alg.get_policy()
    self.assertIsInstance(actor, ChronoActorModel)
    actor_output_layer = _last_linear(actor.mlp)
    torch.testing.assert_close(
      actor_output_layer.weight @ actor_output_layer.weight.T,
      torch.eye(output_dim) * 0.01**2,
      atol=1.0e-9,
      rtol=1.0e-5,
    )
    torch.testing.assert_close(
      actor_output_layer.bias, torch.zeros_like(actor_output_layer.bias)
    )

    gen = torch.Generator().manual_seed(0)
    sequence = torch.randn(batch_size, 6, 98, generator=gen) * 2.5 + 1.25
    obs = TensorDict(
      {"actor": sequence[:, :, :69], "actions": sequence[:, :, 69:]},
      batch_size=[batch_size],
    )
    actor.update_normalization(obs)
    torch.testing.assert_close(actor.obs_normalizer.mean, sequence.mean((0, 1)))
    actor.eval()
    with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
      expected = actor(obs)
      self.assertEqual(expected.shape, (batch_size, output_dim))
      torch.testing.assert_close(actor.as_onnx()(sequence), expected)
      runner.export_policy_to_jit(tmp)
      scripted = torch.jit.load(str(Path(tmp) / "policy.pt"))
      scripted.reset()
      torch.testing.assert_close(scripted(sequence), expected)

      runner.save(str(Path(tmp) / "model_1.pt"))
      onnx_path = Path(tmp) / f"{Path(tmp).name}.onnx"
      session = onnxruntime.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
      )
      metadata = session.get_modelmeta().custom_metadata_map
      self.assertEqual(
        metadata["observation_names"].split(","),
        [*env.observation_manager.active_terms["actor"], "actions"],
      )
      self.assertEqual(session.get_inputs()[0].shape, [1, 6, 69 + 29])
      # mjlab exports a static batch of one for deployment.
      for frame, action in zip(sequence, expected, strict=True):
        (actual,) = session.run(["actions"], {"obs": frame[None].numpy()})
        torch.testing.assert_close(
          torch.from_numpy(actual[0]), action, atol=1e-5, rtol=0
        )


class TrainingMetricsFileTest(unittest.TestCase):
  def test_max_iterations_are_split_into_two_hundred_points(self) -> None:
    points = [step for step in range(50_000) if is_metrics_iteration(step, 50_000)]
    self.assertEqual(len(points), 200)
    self.assertEqual(points[0], 249)
    self.assertEqual(points[-1], 49_999)
    self.assertEqual(points[1] - points[0], 250)

    uneven = [step for step in range(10_001) if is_metrics_iteration(step, 10_001)]
    self.assertEqual(len(uneven), 200)
    self.assertEqual(uneven[-1], 10_000)
    self.assertEqual(
      [step for step in range(4) if is_metrics_iteration(step, 4)],
      [0, 1, 2, 3],
    )

  def test_csv_samples_resume_relative_steps_with_absolute_iteration_numbers(
    self,
  ) -> None:
    """Resuming at the requested run length previously skipped every sample."""
    with tempfile.TemporaryDirectory() as tmp:
      logger = EffortLogger(
        log_dir=tmp,
        cfg={"algorithm": {"rnd_cfg": None}},
        env_cfg={},
        num_envs=1,
        is_distributed=False,
        gpu_world_size=1,
        gpu_global_rank=0,
        device="cpu",
      )
      logger.lenbuffer.extend([10.0, 30.0])
      logger.rewbuffer.extend([-2.0, 4.0])
      for it in (10_048, 10_049, 10_049, 10_050, 19_999):
        if it == 19_999:
          logger.lenbuffer.clear()
          logger.rewbuffer.clear()
        logger.log(
          it=it,
          start_it=10_000,
          total_it=20_000,
          collect_time=1.0,
          learn_time=1.0,
          loss_dict={},
          learning_rate=1e-3,
          action_std=torch.ones(1),
          rnd_weight=None,
        )
      lines = (
        (Path(tmp) / "training_metrics.csv").read_text(encoding="utf-8").splitlines()
      )
    self.assertEqual(
      lines,
      [
        "iteration,episode_length,cumulative_reward",
        "10049,20.000000,1.000000",
        "19999,,",
      ],
    )

  def test_append_training_metrics_starts_a_new_file(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      append_training_metrics(tmp, 0, 12.5, -3.25)
      text = (Path(tmp) / "training_metrics.csv").read_text(encoding="utf-8")
    self.assertTrue(text.startswith("iteration,episode_length,cumulative_reward\n"))
    self.assertIn("0,12.500000,-3.250000", text)

  def test_effort_ppo_adaptive_learning_rate_respects_custom_bounds(self) -> None:
    task_id = G1EffortTask(
      actor_obs="imu_jpos", encoder="ChronoAttn", command_curriculum=False
    ).task_id
    cfg = load_env_cfg(task_id)
    cfg.scene.num_envs = 2
    rl_cfg = load_rl_cfg(task_id)
    rl_cfg.num_steps_per_env = 4
    rl_cfg.algorithm.num_learning_epochs = 4
    rl_cfg.algorithm.num_mini_batches = 2
    rl_cfg.algorithm.learning_rate = 1e-5
    rl_cfg.algorithm.min_learning_rate = 1e-6
    rl_cfg.algorithm.max_learning_rate = 5e-5
    rl_cfg.algorithm.desired_kl = 1e-12

    env = ManagerBasedRlEnv(cfg, device="cpu")
    self.addCleanup(env.close)
    runner = EffortOnPolicyRunner(RslRlVecEnvWrapper(env), asdict(rl_cfg), log_dir=None)
    alg = runner.alg
    self.assertIsInstance(alg, EffortPPO)
    self.assertEqual(alg.min_learning_rate, 1e-6)
    self.assertEqual(alg.max_learning_rate, 5e-5)

    def _collect_and_update() -> None:
      obs = runner.env.get_observations()
      for _ in range(rl_cfg.num_steps_per_env):
        with torch.inference_mode():
          actions = alg.act(obs)
          obs, rewards, dones, extras = runner.env.step(actions)
          alg.process_env_step(obs, rewards, dones, extras)
      with torch.inference_mode():
        alg.compute_returns(obs)
      losses = alg.update()
      self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in losses.values()))

    # High KL relative to tiny desired_kl drives lr smoothly below 1e-5 to 1e-6.
    _collect_and_update()
    self.assertLess(alg.learning_rate, 1e-5)
    self.assertGreaterEqual(alg.learning_rate, 1e-6)
    _collect_and_update()
    self.assertAlmostEqual(alg.learning_rate, 1e-6)
    self.assertAlmostEqual(alg.optimizer.param_groups[0]["lr"], 1e-6)

    # Low KL relative to large desired_kl recovers lr up to max_learning_rate.
    alg.desired_kl = 10.0
    _collect_and_update()
    self.assertGreater(alg.learning_rate, 1e-6)
    _collect_and_update()
    self.assertAlmostEqual(alg.learning_rate, 5e-5)
    self.assertAlmostEqual(alg.optimizer.param_groups[0]["lr"], 5e-5)


if __name__ == "__main__":
  unittest.main()
