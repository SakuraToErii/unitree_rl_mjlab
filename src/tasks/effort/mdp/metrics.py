"""Pre-clip effort diagnostics in the action term's resolved joint order."""

from typing import NamedTuple

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointEffortAction


class EffortCommand(NamedTuple):
  unclipped: torch.Tensor
  lo: torch.Tensor
  hi: torch.Tensor

  @property
  def limit(self) -> torch.Tensor:
    return torch.maximum(self.lo.abs(), self.hi.abs()).clamp_min(1e-6)

  @property
  def ratio(self) -> torch.Tensor:
    return self.unclipped / self.limit

  @property
  def negative(self) -> torch.Tensor:
    return self.unclipped <= self.lo

  @property
  def positive(self) -> torch.Tensor:
    return self.unclipped >= self.hi

  @property
  def saturated(self) -> torch.Tensor:
    return self.negative | self.positive


def effort_command(
  env: ManagerBasedRlEnv, action_term_name: str, raw_action: torch.Tensor | None = None
) -> EffortCommand:
  """Use live actions or a trajectory collected from a single environment."""
  term = env.action_manager.get_term(action_term_name)
  if term.cfg.clip is None:
    raise ValueError(f"Action saturation requires clip bounds for {action_term_name!r}")
  assert isinstance(term, JointEffortAction)
  raw = term.raw_action if raw_action is None else raw_action
  lo, hi = term._clip.unbind(dim=-1)
  return EffortCommand(raw * term.scale + term.offset, lo, hi)


def action_saturation_rate(
  env: ManagerBasedRlEnv, action_term_name: str = "joint_effort"
) -> torch.Tensor:
  return effort_command(env, action_term_name).saturated.float().mean(dim=-1)


def action_saturation_neg_rate(
  env: ManagerBasedRlEnv, action_term_name: str = "joint_effort"
) -> torch.Tensor:
  return effort_command(env, action_term_name).negative.float().mean(dim=-1)


def action_saturation_pos_rate(
  env: ManagerBasedRlEnv, action_term_name: str = "joint_effort"
) -> torch.Tensor:
  return effort_command(env, action_term_name).positive.float().mean(dim=-1)


def action_any_saturated(
  env: ManagerBasedRlEnv, action_term_name: str = "joint_effort"
) -> torch.Tensor:
  return effort_command(env, action_term_name).saturated.any(dim=-1).float()


def action_preclip_ratio_abs_mean(
  env: ManagerBasedRlEnv, action_term_name: str = "joint_effort"
) -> torch.Tensor:
  return effort_command(env, action_term_name).ratio.abs().mean(dim=-1)


def action_preclip_ratio_abs_max(
  env: ManagerBasedRlEnv, action_term_name: str = "joint_effort"
) -> torch.Tensor:
  return effort_command(env, action_term_name).ratio.abs().max(dim=-1).values
