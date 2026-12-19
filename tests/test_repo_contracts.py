"""Executable contracts replacing prose rules from docs and handoffs."""

from __future__ import annotations

import ast
import math
import re
import shlex
import unittest
from pathlib import Path

import mjlab
import tyro
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

import src.tasks  # noqa: F401
from scripts.train import TrainConfig
from src.assets.robots.tiangong3.tk3_constants import (
  TK3_COMMAND_DELAY_MAX_LAG,
  TK3_COMMAND_DELAY_MIN_LAG,
  get_tk3_robot_cfg,
)
from src.tasks.effort.config.g1.env_cfgs import G1EffortTask

REPO_ROOT = Path(__file__).resolve().parents[1]
EFFORT_ROOT = REPO_ROOT / "src" / "tasks" / "effort"
FORBIDDEN_EFFORT_IMPORTS = ("src.tasks.velocity", "src.tasks.tracking")

_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_CLI_TASK_RE = re.compile(r"scripts/(?:train|play)\.py\s+([A-Za-z0-9_-]+)")
_TASK_TOKEN_RE = re.compile(r"\b(?:Unitree|Mjlab|TK3)-[A-Za-z0-9_-]+\b")


def _imported_modules(path: Path) -> set[str]:
  tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
  modules: set[str] = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      for alias in node.names:
        modules.add(alias.name)
    elif isinstance(node, ast.ImportFrom) and node.module:
      modules.add(node.module)
  return modules


def _parse_launcher_invocation(script_path: Path) -> tuple[str, list[str]]:
  logical_lines: list[str] = []
  buf = ""
  for raw in script_path.read_text(encoding="utf-8").splitlines():
    stripped = raw.strip()
    if not stripped or stripped.startswith("#"):
      continue
    if stripped.endswith("\\"):
      buf += stripped[:-1] + " "
    else:
      logical_lines.append((buf + stripped).strip())
      buf = ""
  if buf:
    logical_lines.append(buf.strip())

  for line in logical_lines:
    tokens = shlex.split(line)
    for idx, token in enumerate(tokens):
      if token.endswith("scripts/train.py"):
        if idx + 1 >= len(tokens):
          raise AssertionError(f"{script_path.name} invokes train.py without a task ID")
        return tokens[idx + 1], tokens[idx + 2 :]
  raise AssertionError(f"{script_path.name} does not invoke scripts/train.py")


class RepoContractsTest(unittest.TestCase):
  def test_effort_package_never_imports_sibling_tasks(self) -> None:
    """Enforce effort isolation statically across all Python modules."""
    violations: list[str] = []
    for py_file in sorted(EFFORT_ROOT.rglob("*.py")):
      for mod in sorted(_imported_modules(py_file)):
        if any(
          mod == prefix or mod.startswith(f"{prefix}.")
          for prefix in FORBIDDEN_EFFORT_IMPORTS
        ):
          rel = py_file.relative_to(REPO_ROOT)
          violations.append(f"{rel}: imports {mod}")
    self.assertEqual(violations, [], "\n".join(violations))

  def test_effort_tasks_have_no_zero_weight_disabled_rewards(self) -> None:
    """Disabled rewards must be removed rather than left at weight=0.0 or non-finite."""
    effort_ids = sorted(t for t in list_tasks() if "-Effort-" in t)
    self.assertTrue(effort_ids)
    for task_id in effort_ids:
      for play in (False, True):
        cfg = load_env_cfg(task_id, play=play)
        bad_terms = [
          (name, term.weight)
          for name, term in cfg.rewards.items()
          if not math.isfinite(term.weight) or term.weight == 0.0
        ]
        self.assertEqual(
          bad_terms,
          [],
          f"{task_id} (play={play}) has invalid/zero reward weights: {bad_terms}",
        )

  def test_g1_effort_task_rejects_invalid_combinations(self) -> None:
    with self.assertRaises(ValueError):
      G1EffortTask(terrain="Rough", actor_obs="no_imu")
    with self.assertRaises(ValueError):
      G1EffortTask(terrain="Rough", actor_obs="imu_jpos")
    with self.assertRaises(ValueError):
      G1EffortTask(terrain="Rough", actor_obs="no_ankle")
    with self.assertRaises(ValueError):
      G1EffortTask(encoder="ChronoAttn", history_length=1)

  def test_all_effort_tasks_play_and_nocurr_contracts(self) -> None:
    effort_ids = sorted(t for t in list_tasks() if "-Effort-" in t)
    for task_id in effort_ids:
      with self.subTest(task_id=task_id):
        train_cfg = load_env_cfg(task_id)
        play_cfg = load_env_cfg(task_id, play=True)
        rl_cfg = load_rl_cfg(task_id)

        self.assertEqual(play_cfg.curriculum, {})
        self.assertFalse(play_cfg.observations["actor"].enable_corruption)
        self.assertTrue(rl_cfg.actor.obs_normalization)
        self.assertTrue(rl_cfg.critic.obs_normalization)

        if "-NoCurr" in task_id:
          self.assertNotIn("command_vel", train_cfg.curriculum)
          twist = train_cfg.commands["twist"]
          self.assertEqual(twist.ranges.lin_vel_x, (-2.0, 2.0))
          self.assertEqual(twist.ranges.lin_vel_y, (-1.0, 1.0))
          self.assertEqual(twist.ranges.ang_vel_z, (-1.0, 1.0))

  def test_effort_launcher_scripts_match_registered_tasks_and_cli(self) -> None:
    """Launcher shell scripts must reference registered tasks and valid tyro flags."""
    registered = set(list_tasks())
    scripts = sorted(REPO_ROOT.glob("train_effort*.sh"))
    self.assertTrue(scripts, "Expected at least one train_effort*.sh launcher script")
    for script in scripts:
      with self.subTest(script=script.name):
        task_id, cli_args = _parse_launcher_invocation(script)
        self.assertIn(task_id, registered)
        parsed = tyro.cli(
          TrainConfig,
          default=TrainConfig.from_task(task_id),
          args=cli_args,
          config=mjlab.TYRO_FLAGS,
        )
        self.assertIsInstance(parsed, TrainConfig)

  def test_tk3_actuator_delay_and_play_contracts(self) -> None:
    robot_cfg = get_tk3_robot_cfg()
    assert robot_cfg.articulation is not None
    for actuator in robot_cfg.articulation.actuators:
      self.assertEqual(actuator.delay_min_lag, TK3_COMMAND_DELAY_MIN_LAG)
      self.assertEqual(actuator.delay_max_lag, TK3_COMMAND_DELAY_MAX_LAG)
      self.assertEqual(actuator.delay_update_period, 0)

    tk3_ids = [t for t in list_tasks() if "TK3" in t]
    self.assertTrue(tk3_ids)
    for task_id in tk3_ids:
      play_cfg = load_env_cfg(task_id, play=True)
      self.assertFalse(play_cfg.observations["actor"].enable_corruption)
      self.assertEqual(play_cfg.terminations, {})

  def test_root_docs_links_and_task_ids_are_valid(self) -> None:
    """Verify local links and task IDs in root markdown docs stay accurate."""
    registered = set(list_tasks())
    for doc_name in ("README.md", "AGENTS.md"):
      doc_path = REPO_ROOT / doc_name
      if not doc_path.exists():
        continue
      text = doc_path.read_text(encoding="utf-8")
      for target in _MD_LINK_RE.findall(text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
          continue
        rel_target = target.split("#", 1)[0]
        if not rel_target:
          continue
        resolved = (doc_path.parent / rel_target).resolve()
        self.assertTrue(
          resolved.exists(),
          f"Broken local link in {doc_name}: {target}",
        )
      for task_id in _CLI_TASK_RE.findall(text):
        self.assertIn(task_id, registered, f"Unknown task in {doc_name}: {task_id}")
      for token in _TASK_TOKEN_RE.findall(text):
        self.assertIn(token, registered, f"Unknown task ID in {doc_name}: {token}")

  def test_no_stale_pruned_doc_references_in_code(self) -> None:
    """Prevent code and tests from pointing agents at removed docs or skills."""
    pruned_tokens = (
      "doc/effort_task_names.md",
      "doc/handoff-",
      ".agents/skills/",
    )
    hits: list[str] = []
    for root_name in ("src", "scripts", "tests"):
      for py_file in sorted((REPO_ROOT / root_name).rglob("*.py")):
        if py_file == Path(__file__).resolve():
          continue
        text = py_file.read_text(encoding="utf-8")
        for token in pruned_tokens:
          if token in text:
            hits.append(f"{py_file.relative_to(REPO_ROOT)} references {token}")
    self.assertEqual(hits, [], "\n".join(hits))


if __name__ == "__main__":
  unittest.main()
