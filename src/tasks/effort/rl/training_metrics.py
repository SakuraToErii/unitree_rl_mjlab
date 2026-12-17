"""Sample episode statistics over each call to the RSL-RL training loop."""

import csv
import statistics
from pathlib import Path
from typing import Any

import torch
from rsl_rl.models import MLPModel
from rsl_rl.utils.logger import Logger

METRICS_POINT_COUNT = 200


def is_metrics_iteration(
  iteration: int, max_iterations: int, num_points: int = METRICS_POINT_COUNT
) -> bool:
  """Return whether this learning step is one of the stored metric samples.

  Samples are spread across ``max_iterations``. A 50000-step run stores 200
  rows, at iterations 249, 499, ..., 49999. Model checkpoints stay on
  ``save_interval``.
  """
  if max_iterations <= 0 or iteration < 0 or iteration >= max_iterations:
    return False
  if max_iterations <= num_points:
    return True
  current = (iteration + 1) * num_points // max_iterations
  previous = iteration * num_points // max_iterations
  return current != previous


def append_training_metrics(
  log_dir: str,
  iteration: int,
  episode_length: float | None,
  cumulative_reward: float | None,
) -> None:
  """Append one sampled row to the run's training metrics file.

  The iteration is the absolute step reported by RSL-RL, including resumed steps.
  Episode length and cumulative reward are the means already printed for that
  step. A repeated call for the same iteration does not add another row.
  """
  path = Path(log_dir) / "training_metrics.csv"
  if path.exists() and path.stat().st_size > 0:
    last_line = path.read_text(encoding="utf-8").splitlines()[-1]
    if last_line.split(",", 1)[0] == str(iteration):
      return
    new_file = False
  else:
    new_file = True
  length = "" if episode_length is None else f"{episode_length:.6f}"
  reward = "" if cumulative_reward is None else f"{cumulative_reward:.6f}"
  with path.open("a", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    if new_file:
      writer.writerow(("iteration", "episode_length", "cumulative_reward"))
    writer.writerow((iteration, length, reward))


class EffortLogger(Logger):
  """Write CSV samples and optional model diagnostics alongside RSL-RL logs."""

  def __init__(
    self,
    *args: Any,
    policy: MLPModel | None = None,
    critic: MLPModel | None = None,
    **kwargs: Any,
  ) -> None:
    super().__init__(*args, **kwargs)
    self._diagnostics = tuple(
      diagnostics
      for model in (policy, critic)
      if callable(diagnostics := getattr(model, "diagnostics", None))
    )

  def log(
    self,
    it: int,
    start_it: int,
    total_it: int,
    collect_time: float,
    learn_time: float,
    loss_dict: dict[str, float],
    learning_rate: float,
    action_std: torch.Tensor,
    rnd_weight: float | None,
    print_minimal: bool = False,
    width: int = 80,
    pad: int = 40,
  ) -> None:
    super().log(
      it,
      start_it,
      total_it,
      collect_time,
      learn_time,
      loss_dict,
      learning_rate,
      action_std,
      rnd_weight,
      print_minimal,
      width,
      pad,
    )
    if self.writer is not None:
      for diagnostics in self._diagnostics:
        for tag, value in diagnostics().items():
          self.writer.add_scalar(tag, value, it)
    if self.disable_logs or not self.log_dir:
      return
    if is_metrics_iteration(it - start_it, total_it - start_it):
      append_training_metrics(
        self.log_dir,
        it,
        statistics.mean(self.lenbuffer) if self.lenbuffer else None,
        statistics.mean(self.rewbuffer) if self.rewbuffer else None,
      )
