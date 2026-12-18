"""G1 effort boundaries, episode logging and offline evaluation."""

import json
import re
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import mjlab
import pytest
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointEffortAction
from mjlab.envs.types import VecEnvStepReturn
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml

from scripts.eval_action_saturation import EvalConfig
from src.tasks.effort.mdp import metrics
from src.tasks.effort.rl.action_saturation import (
  DEFAULT_EVAL_MODES,
  Report,
  collect_run_saturation,
  parse_run_spec,
  render_action_saturation_html,
  summarize,
)
from src.tasks.effort.rl.runner import EffortOnPolicyRunner

MLP = "Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-L1Pose-CmdCurr"
CHRONO = MLP.replace("H5-MLP", "H6-ChronoAttn") + "-NoPrivCritic"


def test_per_env_boundaries() -> None:
  limits = torch.tensor([111.0, 71.0, 24.8, 4.8])
  term = Mock(spec=JointEffortAction)
  term.cfg = Mock()
  term._clip = torch.stack((-limits, limits), dim=-1).unsqueeze(0)
  term.scale = limits / 4
  term.offset = 0.0
  term.raw_action = torch.tensor(
    [[-4.0, 0, 4, 8], [0, -8, -4, -4], [4, 4, 0, 0], [-3, 1, 0, -2]]
  )
  env = Mock()
  env.action_manager.get_term.return_value = term
  for func, expected in (
    (metrics.action_saturation_rate, [0.75, 0.75, 0.5, 0.0]),
    (metrics.action_saturation_neg_rate, [0.25, 0.75, 0.0, 0.0]),
    (metrics.action_saturation_pos_rate, [0.5, 0.0, 0.5, 0.0]),
    (metrics.action_any_saturated, [1.0, 1.0, 1.0, 0.0]),
    (metrics.action_preclip_ratio_abs_mean, [1.0, 1.0, 0.5, 0.375]),
    (metrics.action_preclip_ratio_abs_max, [2.0, 2.0, 1.0, 0.75]),
  ):
    torch.testing.assert_close(func(env), torch.tensor(expected))
  summary = summarize(metrics.effort_command(env, "joint_effort"))
  assert sum(summary["bin_pct"][:4]) == summary["neg_sat_pct"] == 25
  assert sum(summary["bin_pct"][8:]) == summary["pos_sat_pct"] == 25
  assert summary["any_sat_pct"] == 75

  term._clip = torch.tensor([[[-2.0, 4.0], [-4.0, 2.0]]])
  term.raw_action = torch.tensor([[-1.5, 0.5]])
  term.scale = 2.0
  term.offset = 1.0
  assert metrics.action_saturation_rate(env).item() == 1
  assert metrics.action_preclip_ratio_abs_max(env).item() == 0.5
  term.cfg.clip = None
  with pytest.raises(ValueError, match="clip.*custom"):
    metrics.action_saturation_rate(env, "custom")


def test_episode_metrics() -> None:
  tasks = [name for name in list_tasks() if name.startswith("Unitree-G1-Effort-")]
  assert len(tasks) == 19
  for task in tasks:
    terms = load_env_cfg(task).metrics
    assert terms["action_preclip_ratio_abs_max"].reduce == "max"
    for name in (
      "mean_action_acc",
      "action_saturation_rate",
      "action_saturation_neg_rate",
      "action_saturation_pos_rate",
      "action_any_saturated",
      "action_preclip_ratio_abs_mean",
    ):
      assert terms[name].reduce == "mean"

  cfg = load_env_cfg(MLP, play=True)
  cfg.scene.num_envs = 1
  cfg.terminations = {}
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    env.reset()
    env.step(torch.full((1, 29), -8.0))
    env.step(torch.zeros(1, 29))
    log = env.metrics_manager.reset()
    assert log["Episode_Metrics/action_preclip_ratio_abs_max"].item() == 2
    assert log["Episode_Metrics/action_preclip_ratio_abs_mean"].item() == 1
    assert log["Episode_Metrics/action_saturation_rate"].item() == 0.5
    assert log["Episode_Metrics/action_any_saturated"].item() == 0.5
  finally:
    env.close()


def test_checkpoint_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  path = tmp_path / "model_123.pt"
  cfg = load_env_cfg(CHRONO, play=True)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    agent = load_rl_cfg(CHRONO)
    agent.actor.hidden_dims = (32, 16)
    agent.upload_model = False
    dump_yaml(tmp_path / "params" / "agent.yaml", asdict(agent))
    runner = EffortOnPolicyRunner(RslRlVecEnvWrapper(env), asdict(agent))
    head = runner.alg.get_policy().mlp[-1]
    with torch.no_grad():
      head.weight.zero_()
      head.bias.copy_(torch.arange(-14, 15))
    MjlabOnPolicyRunner.save(runner, str(path))
  finally:
    env.close()

  commands: list[list[float]] = []
  step = ManagerBasedRlEnv.step

  def record_step(self: ManagerBasedRlEnv, action: torch.Tensor) -> VecEnvStepReturn:
    commands.append(self.command_manager.get_command("twist")[0].tolist())
    return step(self, action)

  monkeypatch.setattr(ManagerBasedRlEnv, "step", record_step)
  modes = ("walk_bwd", "turn_left")
  steps = 3
  runs = [
    collect_run_saturation(spec, modes=modes, steps=steps, device="cpu")
    for spec in (
      f"MLP={MLP}::random",
      f"Chrono</script>={CHRONO}::{path}",
      f"{MLP}::zero",
    )
  ]
  torch.testing.assert_close(
    torch.tensor(commands),
    torch.tensor(
      [DEFAULT_EVAL_MODES[m] for _ in runs for m in modes for _ in range(steps)]
    ),
  )
  sampled = collect_run_saturation(
    f"{CHRONO}::{path}",
    steps=2,
    modes=("stand",),
    device="cpu",
    stochastic=True,
    no_terminations=False,
  )
  a, b = sampled["modes"]["stand"]["raw_action"]
  assert a != b
  assert runs[2]["summary"]["ratio_abs_max"] == 0
  assert runs[1]["summary"]["total_sat_pct"] == pytest.approx(2200 / 29)
  assert runs[1]["modes"]["walk_bwd"]["raw_action"][0] == list(range(-14, 15))
  for run in runs:
    assert len(set(run["joint_names"])) == 29
    assert set(run["torque_limits"]) == {4.8, 24.8, 71, 111}
    assert list(run["modes"]) == list(modes)
    for trajectory in run["modes"].values():
      raw = torch.tensor(trajectory["raw_action"])
      ratio = torch.tensor(trajectory["ratio"])
      torque = torch.tensor(trajectory["torque_nm"])
      clipped = torch.tensor(trajectory["clipped_ratio"])
      assert raw.shape == ratio.shape == torque.shape == clipped.shape == (steps, 29)
      torch.testing.assert_close(ratio, raw / 4)
      torch.testing.assert_close(clipped, ratio.clamp(-1, 1))
      torch.testing.assert_close(torque, clipped * torch.tensor(run["torque_limits"]))
      s = trajectory["summary"]
      assert len(s["bin_pct"]) == 12
      assert sum(s["bin_pct"]) == pytest.approx(100)
      assert s["neg_sat_pct"] == pytest.approx(sum(s["bin_pct"][:4]))
      assert s["pos_sat_pct"] == pytest.approx(sum(s["bin_pct"][8:]))
      assert s["total_sat_pct"] == pytest.approx(
        100 * (raw.abs() >= 4).float().mean().item()
      )
      assert s["any_sat_pct"] == pytest.approx(
        100 * (raw.abs() >= 4).any(-1).float().mean().item()
      )

  report = Report(
    runs=runs, steps=steps, seed=42, stochastic=False, no_terminations=True
  )
  html = render_action_saturation_html(report)
  assert html.startswith("<!doctype html>")
  assert "https://" not in html and "http://" not in html
  for title in (
    "有符号截断前超限比分布",
    "恰好到达边界",
    "29 个动作分量",
    "归一化力矩",
  ):
    assert title in html
  assert all(name in html for name in runs[0]["joint_names"])
  payload = re.search(
    r'<script id="report" type="application/json">(.*?)</script>', html, re.S
  )
  assert payload and json.loads(payload[1]) == report


def test_cli() -> None:
  args = [
    "--runs",
    repr((f"a={MLP}::zero", f"{CHRONO}::dir/a=b.pt")),
    "--modes",
    repr(("walk_fwd", "stand")),
    "--steps",
    "5",
    "--no-terminations",
    "False",
    "--stochastic",
    "True",
    "--device",
    "cpu",
  ]
  cfg = tyro.cli(EvalConfig, args=args, config=mjlab.TYRO_FLAGS)
  assert cfg.stochastic and not cfg.no_terminations
  assert cfg.steps == 5 and cfg.modes == ("walk_fwd", "stand")
  assert parse_run_spec(cfg.runs[0]).label == "a"
  assert parse_run_spec(cfg.runs[1]).checkpoint == "dir/a=b.pt"
  with pytest.raises(ValueError, match="task_id"):
    parse_run_spec(MLP)
