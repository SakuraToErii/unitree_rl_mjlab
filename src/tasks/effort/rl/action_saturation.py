"""Evaluate G1 effort policies at fixed body-frame commands."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointEffortAction
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from src.agent_config import load_saved_agent_config
from src.tasks.effort.mdp.metrics import EffortCommand, effort_command
from src.tasks.effort.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)
from src.tasks.effort.rl.runner import EffortOnPolicyRunner

DEFAULT_EVAL_MODES = {
  "stand": (0.0, 0.0, 0.0),
  "walk_fwd": (1.0, 0.0, 0.0),
  "walk_bwd": (-0.8, 0.0, 0.0),
  "strafe_left": (0.0, 0.5, 0.0),
  "turn_left": (0.0, 0.0, 0.8),
  "fast_fwd": (1.8, 0.0, 0.0),
}
DEFAULT_EVAL_MODE_NAMES = tuple(DEFAULT_EVAL_MODES)
BIN_EDGES = (-10.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 10.0)


@dataclass(frozen=True)
class RunSpec:
  label: str
  task_id: str
  checkpoint: str


def parse_run_spec(value: str) -> RunSpec:
  model, _, checkpoint = value.partition("::")
  label, sep, task_id = model.rpartition("=")
  if not task_id or not checkpoint or (sep and not label):
    raise ValueError(f"Expected [label=]task_id::checkpoint_path, got {value!r}")
  return RunSpec(label or Path(checkpoint).stem, task_id, checkpoint)


class Summary(TypedDict):
  bin_pct: list[float]
  neg_sat_pct: float
  pos_sat_pct: float
  total_sat_pct: float
  any_sat_pct: float
  ratio_abs_mean: float
  ratio_abs_max: float


class Trajectory(TypedDict):
  command: list[float]
  raw_action: list[list[float]]
  ratio: list[list[float]]
  clipped_ratio: list[list[float]]
  torque_nm: list[list[float]]
  summary: Summary


class RunResult(TypedDict):
  label: str
  task_id: str
  checkpoint: str
  joint_names: list[str]
  torque_limits: list[float]
  modes: dict[str, Trajectory]
  summary: Summary


class Report(TypedDict):
  runs: list[RunResult]
  seed: int
  stochastic: bool
  no_terminations: bool
  steps: int


def summarize(command: EffortCommand) -> Summary:
  """Count exact torque boundaries independently of histogram rounding."""
  ratio = command.ratio
  if not torch.isfinite(ratio).all():
    raise ValueError("Non-finite effort ratio in rollout")
  bins = torch.bucketize(ratio, ratio.new_tensor(BIN_EDGES), right=True)
  # Include -1 in the negative saturation bin, just as +1 starts the positive one.
  bins[ratio == -1] = BIN_EDGES.index(-1.0)
  counts = torch.bincount(bins.flatten(), minlength=len(BIN_EDGES) + 1)
  saturated = command.saturated
  return Summary(
    bin_pct=(counts.double() * (100 / ratio.numel())).tolist(),
    neg_sat_pct=100 * command.negative.sum().item() / ratio.numel(),
    pos_sat_pct=100 * command.positive.sum().item() / ratio.numel(),
    total_sat_pct=100 * saturated.sum().item() / ratio.numel(),
    any_sat_pct=100 * saturated.any(dim=-1).sum().item() / len(ratio),
    ratio_abs_mean=ratio.abs().mean().item(),
    ratio_abs_max=ratio.abs().max().item(),
  )


@torch.inference_mode()
def collect_run_saturation(
  run: RunSpec | str,
  *,
  steps: int = 128,
  modes: tuple[str, ...] = DEFAULT_EVAL_MODE_NAMES,
  stochastic: bool = False,
  no_terminations: bool = True,
  seed: int = 42,
  device: str | None = None,
) -> RunResult:
  if isinstance(run, str):
    run = parse_run_spec(run)
  if steps < 1:
    raise ValueError("steps must be positive")
  if (
    not modes or len(set(modes)) != len(modes) or set(modes) - DEFAULT_EVAL_MODES.keys()
  ):
    raise ValueError(f"Choose distinct modes from {DEFAULT_EVAL_MODE_NAMES}")
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  cfg = load_env_cfg(run.task_id, play=True)
  if "joint_effort" not in cfg.actions:
    raise ValueError(f"Expected a G1 effort task, got {run.task_id}")
  cfg.scene.num_envs = 1
  cfg.seed = seed
  if no_terminations:
    cfg.terminations = {}
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.resampling_time_range = (1e9, 1e9)
  twist.rel_standing_envs = twist.rel_forward_envs = twist.rel_world_envs = 0.0
  twist.heading_command = False
  twist.ranges.heading = None

  runner_cfg = asdict(load_rl_cfg(run.task_id))
  checkpoint = None
  if run.checkpoint not in ("zero", "random"):
    checkpoint = Path(run.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
      raise FileNotFoundError(checkpoint)
    if checkpoint.suffix != ".pt":
      raise ValueError(f"Expected a .pt checkpoint, got {checkpoint}")
    runner_cfg = load_saved_agent_config(checkpoint, runner_cfg)

  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    wrapped = RslRlVecEnvWrapper(env, clip_actions=runner_cfg["clip_actions"])
    actor = None
    if checkpoint:
      runner = EffortOnPolicyRunner(wrapped, runner_cfg, device=device)
      runner.load(
        str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
      )
      actor = runner.get_inference_policy(device=device)

    term = env.action_manager.get_term("joint_effort")
    assert isinstance(term, JointEffortAction)
    twist_term = env.command_manager.get_term("twist")
    assert isinstance(twist_term, UniformVelocityCommand)
    trajectories: dict[str, Trajectory] = {}
    actions = torch.zeros(len(modes), steps, term.action_dim, device=device)
    for mode, history in zip(modes, actions, strict=True):
      # Set the live ranges before reset so the initial observation history and
      # any auto-reset frames contain the same command as every subsequent step.
      vx, vy, wz = DEFAULT_EVAL_MODES[mode]
      ranges = twist_term.cfg.ranges
      ranges.lin_vel_x = (vx, vx)
      ranges.lin_vel_y = (vy, vy)
      ranges.ang_vel_z = (wz, wz)
      target = actions.new_tensor([vx, vy, wz])
      wrapped.seed(seed)
      obs, _ = wrapped.reset()
      for row in history:
        twist_term.command.copy_(target)
        if actor is not None:
          output = actor(obs, stochastic_output=True) if stochastic else actor(obs)
          row.copy_(output[0])
        elif run.checkpoint == "random":
          # Exercise both clip boundaries with a one-limit standard deviation.
          row.normal_(std=4.0)
        if wrapped.clip_actions is not None:
          row.clamp_(-wrapped.clip_actions, wrapped.clip_actions)
        obs, _, _, _ = wrapped.step(row.unsqueeze(0))

      command = effort_command(env, "joint_effort", history)
      torque = command.unclipped.clamp(command.lo, command.hi)
      trajectories[mode] = Trajectory(
        command=[vx, vy, wz],
        raw_action=history.tolist(),
        ratio=command.ratio.tolist(),
        clipped_ratio=(torque / command.limit).tolist(),
        torque_nm=torque.tolist(),
        summary=summarize(command),
      )

    # Each mode contributes the same number of steps.
    overall = effort_command(env, "joint_effort", actions.flatten(0, 1))
    return RunResult(
      label=run.label,
      task_id=run.task_id,
      checkpoint=run.checkpoint,
      joint_names=term.target_names,
      torque_limits=[round(value, 1) for value in overall.limit[0].tolist()],
      modes=trajectories,
      summary=summarize(overall),
    )
  finally:
    env.close()


def render_action_saturation_html(report: Report) -> str:
  """Embed strict JSON as inert script data, including untrusted run labels."""
  template = (
    Path(__file__).with_name("action_saturation.html").read_text(encoding="utf-8")
  )
  payload = json.dumps(report, ensure_ascii=False, allow_nan=False).replace(
    "<", r"\u003c"
  )
  return template.replace("{{REPORT}}", payload)
