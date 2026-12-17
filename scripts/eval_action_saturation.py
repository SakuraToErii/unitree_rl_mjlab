"""Compare G1 effort checkpoints at fixed velocity commands."""

import json
from dataclasses import dataclass
from pathlib import Path

import mjlab
import tyro
from mjlab.utils.torch import configure_torch_backends
from prettytable import PrettyTable

from src.tasks.effort.rl.action_saturation import (
  DEFAULT_EVAL_MODE_NAMES,
  Report,
  collect_run_saturation,
  parse_run_spec,
  render_action_saturation_html,
)


@dataclass(frozen=True)
class EvalConfig:
  """Evaluate one or more checkpoints, using Python tuple syntax.

  Example: --runs "('Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-L1Pose-CmdCurr::random',)"
  --modes "('stand', 'walk_fwd')" --steps 16 --no-terminations True
  """

  runs: tuple[str, ...]
  """One or more [label=]task_id::checkpoint.pt specs. Smoke inputs: zero or random (Gaussian, std=4)."""
  output: str = "action_saturation_report.html"
  save_json: str | None = None
  steps: int = 128
  modes: tuple[str, ...] = DEFAULT_EVAL_MODE_NAMES
  stochastic: bool = False
  no_terminations: bool = True
  seed: int = 42
  device: str | None = None


def main() -> None:
  cfg = tyro.cli(EvalConfig, config=mjlab.TYRO_FLAGS)
  specs = [parse_run_spec(value) for value in cfg.runs]
  if not specs:
    raise ValueError("Pass at least one run with --runs")
  configure_torch_backends()
  report = Report(
    runs=[
      collect_run_saturation(
        spec,
        steps=cfg.steps,
        modes=cfg.modes,
        stochastic=cfg.stochastic,
        no_terminations=cfg.no_terminations,
        seed=cfg.seed,
        device=cfg.device,
      )
      for spec in specs
    ],
    seed=cfg.seed,
    stochastic=cfg.stochastic,
    no_terminations=cfg.no_terminations,
    steps=cfg.steps,
  )
  output = Path(cfg.output).expanduser()
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(render_action_saturation_html(report), encoding="utf-8")
  if cfg.save_json:
    data = Path(cfg.save_json).expanduser()
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text(
      json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
  table = PrettyTable(
    ["Model", "Neg %", "Pos %", "Total %", "Any step %", "Mean |r|", "Max |r|"]
  )
  table.float_format = ".3"
  for run in report["runs"]:
    s = run["summary"]
    table.add_row(
      [
        run["label"],
        s["neg_sat_pct"],
        s["pos_sat_pct"],
        s["total_sat_pct"],
        s["any_sat_pct"],
        s["ratio_abs_mean"],
        s["ratio_abs_max"],
      ]
    )
  print(table)
  print(output.resolve())


if __name__ == "__main__":
  main()
