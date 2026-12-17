"""Contracts for residual-effort velocity tasks."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import torch
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointEffortActionCfg, JointPositionActionCfg
from mjlab.rl.exporter_utils import get_base_metadata
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.string import resolve_matching_names_values
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict

import src.tasks  # noqa: F401
import src.tasks.effort.mdp as mdp
from src.assets.robots.unitree_g1.g1_constants import (
  ARMATURE_4010,
  ARMATURE_5020,
  ARMATURE_7520_14,
  ARMATURE_7520_22,
)
from src.tasks.effort.config.g1.action_cfg import (
  EFFORT_ACTION_CLIP,
  EFFORT_ACTION_LIMIT,
  EFFORT_ACTION_SCALE,
  g1_effort_action_cfg,
)
from src.tasks.effort.config.g1.env_cfgs import (
  unitree_g1_flat_env_cfg,
  unitree_g1_flat_mha_env_cfg,
  unitree_g1_flat_noimu_nojvel_nophase_env_cfg,
  unitree_g1_flat_noimu_nojvel_nophase_mha_env_cfg,
  unitree_g1_flat_noankle_nojvel_nophase_env_cfg,
  unitree_g1_flat_noankle_nojvel_nophase_mha_env_cfg,
  unitree_g1_rough_env_cfg,
  unitree_g1_rough_mha_env_cfg,
)
from src.tasks.effort.config.g1.rl_cfg import (
  unitree_g1_ppo_mha_runner_cfg,
  unitree_g1_ppo_runner_cfg,
)
from src.tasks.effort.config.g1.robot_cfg import (
  EFFORT_STANDING_JOINT_POSITION,
  EFFORT_STANDING_ROOT_HEIGHT,
  get_g1_effort_robot_cfg,
)
from src.tasks.effort.rl.models import (
  ResidualMhaModel,
  ResidualMlpModel,
)
from src.tasks.effort.rl.runner import (
  EffortOnPolicyRunner,
  append_training_metrics,
  get_effort_metadata,
  is_metrics_iteration,
  metrics_log_hook,
)
from src.tasks.effort.zero_pd import EFFORT_ACTION_SCALE_FRACTION

G1_EFFORT_TASK_IDS = (
  "Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-MLP-L1Pose-CmdCurr-TerrainCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-L1Pose-CmdCurr",
  "Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-NoCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H1-MLP-L1Pose-NoCurr",
  "Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-TimeMHA-L1Pose-NoCurr",
  "Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-TimeMHA-L1Pose-CmdCurr-TerrainCurr",
  "Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-TimeMHA-L1Pose-CmdCurr",
)

# Every effort task id must spell out its actor observations, history, encoder,
# reward, and curriculum in this order; see doc/effort_task_names.md.
_EFFORT_TASK_ID = re.compile(
  r"Unitree-G1-Effort-0PD-(?P<terrain>Flat|Rough)"
  r"-(?P<imu>IMU|NoIMU)-(?P<jpos>JPos|JPosNoAnkle)-(?P<jvel>JVel|NoJVel)"
  r"-(?P<phase>Phase|NoPhase)(?P<scan>-HeightScan)?"
  r"-(?P<history>H1|H5)-(?P<encoder>MLP|TimeMHA)"
  r"-(?P<reward>L1Pose|SpeedPose)-(?P<cmd>CmdCurr|NoCurr)(?P<terrain_curr>-TerrainCurr)?"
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
  def __init__(self, term, term_name="joint_effort"):
    self._term = term
    self.active_terms = [term_name]
    self.action_term_dim = [term.action_dim]
    self.prev_action = torch.zeros(term.num_envs, term.action_dim)

  def get_term(self, name):
    return self._term


class EffortTaskTest(unittest.TestCase):
  def test_effort_loads_without_sibling_tasks(self) -> None:
    """Register and load every effort configuration with only its own task package."""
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

  def test_effort_task_ids_describe_their_configs(self) -> None:
    effort_task_ids = {task_id for task_id in list_tasks() if "-Effort-" in task_id}
    self.assertEqual(effort_task_ids, set(G1_EFFORT_TASK_IDS))
    robot = Entity(get_g1_effort_robot_cfg())
    encoder_models = {
      "MLP": ":ResidualMlpModel",
      "TimeMHA": ":ResidualMhaModel",
    }

    for task_id in sorted(effort_task_ids):
      with self.subTest(task_id=task_id):
        match = _EFFORT_TASK_ID.fullmatch(task_id)
        assert match is not None, task_id
        cfg = load_env_cfg(task_id)
        rl_cfg = load_rl_cfg(task_id)
        actor_obs = cfg.observations["actor"]
        terms = set(actor_obs.terms)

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
        self.assertEqual(actor_obs.history_length, int(match["history"][1:]))
        self.assertTrue(
          rl_cfg.actor.class_name.endswith(encoder_models[match["encoder"]])
        )

        posture_terms = {name for name in cfg.rewards if name.startswith("posture_")}
        if match["reward"] == "SpeedPose":
          self.assertTrue(posture_terms)
          self.assertNotIn("stand_still", cfg.rewards)
        else:
          self.assertFalse(posture_terms)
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
        0.1
        if joint_name.endswith(("wrist_pitch_joint", "wrist_yaw_joint"))
        else 0.2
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
    action_cfg = g1_effort_action_cfg()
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
    env = ManagerBasedRlEnv(load_env_cfg("Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-L1Pose-CmdCurr"), device="cpu")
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
      for actual, expected in zip(
        metadata["action_clip"], expected_clip, strict=True
      ):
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
    cfg = load_env_cfg("Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-L1Pose-CmdCurr")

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
    action = g1_effort_action_cfg().build(env)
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
    action = g1_effort_action_cfg().build(action_env)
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
        root_link_pos_w=torch.tensor(
          [[0.0, 0.0, 0.789733], [0.0, 0.0, 0.789733]]
        ),
      )
    )
    action_env.scene = {"robot": asset}

    torch.testing.assert_close(
      mdp.energy(action_env), torch.zeros(2)
    )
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
      mdp.base_height_l2(
        action_env, target_height=0.789733
      ),
      torch.zeros(2),
    )
    torch.testing.assert_close(
      mdp.base_height_l2(action_env, target_height=0.7),
      torch.full((2,), (0.789733 - 0.7) ** 2),
    )
    asset.data.root_link_pos_w[:, 2] = 0.80
    torch.testing.assert_close(
      mdp.base_height_l2(
        action_env, target_height=0.78, deadzone=0.02
      ),
      torch.zeros(2),
    )
    asset.data.root_link_pos_w[:, 2] = 0.82
    torch.testing.assert_close(
      mdp.base_height_l2(
        action_env, target_height=0.78, deadzone=0.02
      ),
      torch.full((2,), 0.02**2),
    )

  def test_mha_variants_only_add_observation_history(self) -> None:
    pairs = (
      (unitree_g1_rough_env_cfg(), unitree_g1_rough_mha_env_cfg()),
      (unitree_g1_flat_env_cfg(), unitree_g1_flat_mha_env_cfg()),
      (unitree_g1_flat_noimu_nojvel_nophase_env_cfg(), unitree_g1_flat_noimu_nojvel_nophase_mha_env_cfg()),
      (
        unitree_g1_flat_noankle_nojvel_nophase_env_cfg(),
        unitree_g1_flat_noankle_nojvel_nophase_mha_env_cfg(),
      ),
    )
    for base_cfg, mha_cfg in pairs:
      self.assertEqual(base_cfg.rewards, mha_cfg.rewards)
      self.assertEqual(base_cfg.curriculum, mha_cfg.curriculum)
      self.assertEqual(
        base_cfg.observations["actor"].terms, mha_cfg.observations["actor"].terms
      )
      self.assertEqual(
        base_cfg.observations["critic"].terms, mha_cfg.observations["critic"].terms
      )
      self.assertEqual(base_cfg.observations["actor"].history_length, 5)
      self.assertTrue(base_cfg.observations["actor"].flatten_history_dim)
      self.assertEqual(base_cfg.observations["critic"].history_length, 5)
      self.assertTrue(base_cfg.observations["critic"].flatten_history_dim)
      self.assertEqual(mha_cfg.observations["actor"].history_length, 5)
      self.assertFalse(mha_cfg.observations["actor"].flatten_history_dim)
      self.assertEqual(mha_cfg.observations["critic"].history_length, 5)
      self.assertTrue(mha_cfg.observations["critic"].flatten_history_dim)

  def test_noimu_actor_keeps_joint_command_action_and_privileged_critic(self) -> None:
    cfg = load_env_cfg("Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr")
    play_cfg = unitree_g1_flat_noimu_nojvel_nophase_env_cfg(play=True)

    self.assertEqual(
      set(cfg.observations["actor"].terms),
      {"joint_pos", "command", "actions"},
    )
    self.assertEqual(
      set(play_cfg.observations["actor"].terms),
      {"joint_pos", "command", "actions"},
    )
    self.assertFalse(play_cfg.observations["actor"].enable_corruption)

    critic_terms = cfg.observations["critic"].terms
    for term_name in (
      "base_ang_vel",
      "projected_gravity",
      "joint_vel",
      "phase",
      "foot_contact",
      "foot_contact_forces",
      "base_lin_vel",
    ):
      self.assertIn(term_name, critic_terms)
    self.assertNotIn("height_scan", critic_terms)
    self.assertEqual(cfg.observations["actor"].history_length, 5)
    self.assertTrue(cfg.observations["actor"].flatten_history_dim)

    mha_cfg = load_env_cfg("Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr")
    self.assertEqual(
      set(mha_cfg.observations["actor"].terms),
      {"joint_pos", "command", "actions"},
    )
    self.assertFalse(mha_cfg.observations["actor"].flatten_history_dim)
    self.assertTrue(
      load_rl_cfg("Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr").actor.class_name.endswith(
        ":ResidualMhaModel"
      )
    )

  def test_imu_noankle_actor_keeps_imu_and_drops_ankle_encoders(
    self,
  ) -> None:
    cfg = load_env_cfg("Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr")
    play_cfg = unitree_g1_flat_noankle_nojvel_nophase_env_cfg(play=True)
    mha_cfg = load_env_cfg("Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr")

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
    flat_cfg = unitree_g1_flat_env_cfg()
    self.assertEqual(cfg.curriculum, flat_cfg.curriculum)
    self.assertIn("command_vel", cfg.curriculum)
    self.assertEqual(play_cfg.curriculum, {})
    self.assertEqual(mha_cfg.curriculum, cfg.curriculum)
    stages = cfg.curriculum["command_vel"].params["velocity_stages"]
    self.assertEqual(stages[1]["step"], 20000 * 24)
    self.assertEqual(stages[2]["step"], 30000 * 24)

    robot = Entity(get_g1_effort_robot_cfg())
    keep_names = cfg.observations["actor"].terms["joint_pos"].params[
      "asset_cfg"
    ].joint_names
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
      set(mha_cfg.observations["actor"].terms),
      {
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "command",
        "actions",
      },
    )
    self.assertFalse(mha_cfg.observations["actor"].flatten_history_dim)
    self.assertTrue(
      load_rl_cfg("Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr").actor.class_name.endswith(
        ":ResidualMlpModel"
      )
    )
    self.assertTrue(
      load_rl_cfg("Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr").actor.class_name.endswith(
        ":ResidualMhaModel"
      )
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
    no_curr_mha = load_env_cfg(
      "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-TimeMHA-L1Pose-NoCurr"
    )
    self.assertNotIn("command_vel", no_curr_mha.curriculum)
    self.assertNotIn("terrain_levels", no_curr_mha.curriculum)
    self.assertEqual(no_curr_mha.commands["twist"].ranges.lin_vel_x, (-2.0, 2.0))
    self.assertEqual(no_curr_mha.commands["twist"].ranges.lin_vel_y, (-1.0, 1.0))
    self.assertEqual(no_curr_mha.commands["twist"].ranges.ang_vel_z, (-1.0, 1.0))
    self.assertEqual(
      set(no_curr_mha.observations["actor"].terms),
      set(mha_cfg.observations["actor"].terms),
    )
    self.assertEqual(no_curr_mha.observations["actor"].history_length, 5)
    self.assertFalse(no_curr_mha.observations["actor"].flatten_history_dim)
    self.assertTrue(
      load_rl_cfg(
        "Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-TimeMHA-L1Pose-NoCurr"
      ).actor.class_name.endswith(":ResidualMhaModel")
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

  def test_ppo_configs_use_effort_initialization_and_mha_model(self) -> None:
    ppo_cfg = unitree_g1_ppo_runner_cfg()
    mha_cfg = unitree_g1_ppo_mha_runner_cfg()
    expected_distribution = {
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
      "std_range": (1e-3, 2.0),
    }

    self.assertTrue(ppo_cfg.actor.class_name.endswith(":ResidualMlpModel"))
    self.assertTrue(mha_cfg.actor.class_name.endswith(":ResidualMhaModel"))
    self.assertIs(resolve_callable(ppo_cfg.actor.class_name), ResidualMlpModel)
    self.assertIs(resolve_callable(mha_cfg.actor.class_name), ResidualMhaModel)
    self.assertEqual(ppo_cfg.actor.distribution_cfg, expected_distribution)
    self.assertEqual(mha_cfg.actor.distribution_cfg, expected_distribution)
    self.assertTrue(ppo_cfg.actor.obs_normalization)
    self.assertTrue(mha_cfg.actor.obs_normalization)
    self.assertTrue(ppo_cfg.critic.obs_normalization)
    self.assertTrue(mha_cfg.critic.obs_normalization)
    self.assertIsNone(ppo_cfg.clip_actions)
    self.assertIsNone(mha_cfg.clip_actions)
    self.assertEqual(ppo_cfg.algorithm.entropy_coef, 0.001)
    self.assertEqual(mha_cfg.algorithm.entropy_coef, 0.001)
    self.assertEqual(ppo_cfg.max_iterations, 50_000)
    self.assertEqual(mha_cfg.max_iterations, 10_000)

    serialized_mha_cfg = asdict(mha_cfg)
    self.assertEqual(serialized_mha_cfg["actor"]["history_length"], 5)
    self.assertEqual(serialized_mha_cfg["actor"]["num_heads"], 4)

    for task_id in G1_EFFORT_TASK_IDS:
      registered_cfg = load_rl_cfg(task_id)
      self.assertTrue(
        registered_cfg.actor.obs_normalization,
        task_id,
      )
      self.assertTrue(
        registered_cfg.critic.obs_normalization,
        task_id,
      )

  def test_residual_models_center_actor_output_and_export_mha(self) -> None:
    batch_size = 8
    output_dim = 29
    distribution_cfg = {
      "class_name": "GaussianDistribution",
      "init_std": 1,
      "std_type": "scalar",
    }

    mlp_obs = TensorDict({"actor": torch.zeros(batch_size, 64)}, batch_size=[batch_size])
    mlp = ResidualMlpModel(
      mlp_obs,
      {"actor": ["actor"]},
      "actor",
      output_dim,
      hidden_dims=(64, 32),
      distribution_cfg=distribution_cfg.copy(),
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

    mha_obs = TensorDict(
      {"actor": torch.zeros(batch_size, 5, 64)}, batch_size=[batch_size]
    )
    mha = ResidualMhaModel(
      mha_obs,
      {"actor": ["actor"]},
      "actor",
      output_dim,
      hidden_dims=(64, 32),
      distribution_cfg=distribution_cfg.copy(),
      encoder_hidden_dim=32,
      num_heads=4,
    )
    mha_output_layer = _last_linear(mha.mlp)
    torch.testing.assert_close(
      mha_output_layer.weight.norm(dim=1),
      torch.full((output_dim,), 0.01),
      atol=1.0e-6,
      rtol=1.0e-5,
    )
    torch.testing.assert_close(
      mha_output_layer.bias, torch.zeros_like(mha_output_layer.bias)
    )

    expected = mha(mha_obs)
    exported = mha.as_onnx()(mha_obs["actor"])
    self.assertEqual(expected.shape, (batch_size, output_dim))
    torch.testing.assert_close(exported, expected)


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

  def test_log_hook_appends_only_sampled_iterations(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      logger = SimpleNamespace(
        disable_logs=False,
        log_dir=tmp,
        lenbuffer=[8.0],
        rewbuffer=[3.0],
        log=lambda **_kwargs: None,
      )
      runner = SimpleNamespace(
        logger=logger,
        current_learning_iteration=0,
      )
      runner._record_training_metrics = lambda: (  # type: ignore[attr-defined]
        EffortOnPolicyRunner._record_training_metrics(runner)  # type: ignore[arg-type]
      )
      hooked = metrics_log_hook(runner, logger.log, 50_000)  # type: ignore[arg-type]
      hooked(it=248)
      hooked(it=249)
      hooked(it=250)
      lines = (Path(tmp) / "training_metrics.csv").read_text(encoding="utf-8").splitlines()

    self.assertEqual(
      lines,
      [
        "iteration,episode_length,cumulative_reward",
        "249,8.000000,3.000000",
      ],
    )

  def test_checkpoint_appends_iteration_length_and_return(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      logger = SimpleNamespace(
        disable_logs=False,
        log_dir=tmp,
        lenbuffer=[10.0, 30.0],
        rewbuffer=[-2.0, 4.0],
      )
      runner = SimpleNamespace(
        logger=logger,
        current_learning_iteration=1000,
      )
      EffortOnPolicyRunner._record_training_metrics(runner)  # type: ignore[arg-type]
      runner.current_learning_iteration = 1000
      EffortOnPolicyRunner._record_training_metrics(runner)  # type: ignore[arg-type]
      runner.current_learning_iteration = 2000
      logger.lenbuffer = []
      logger.rewbuffer = []
      EffortOnPolicyRunner._record_training_metrics(runner)  # type: ignore[arg-type]

      lines = (Path(tmp) / "training_metrics.csv").read_text(encoding="utf-8").splitlines()

    self.assertEqual(
      lines,
      [
        "iteration,episode_length,cumulative_reward",
        "1000,20.000000,1.000000",
        "2000,,",
      ],
    )

  def test_append_training_metrics_starts_a_new_file(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      append_training_metrics(tmp, 0, 12.5, -3.25)
      text = (Path(tmp) / "training_metrics.csv").read_text(encoding="utf-8")
    self.assertTrue(text.startswith("iteration,episode_length,cumulative_reward\n"))
    self.assertIn("0,12.500000,-3.250000", text)


if __name__ == "__main__":
  unittest.main()
