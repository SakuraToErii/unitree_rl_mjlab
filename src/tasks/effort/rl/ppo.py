"""PPO variant with configurable adaptive learning-rate bounds."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO


class EffortPPO(PPO):
  """RSL-RL PPO allowing adaptive learning rates below the default ``1e-5`` floor.

  Deeper ``ChronoAttn`` policies have a larger per-step mean shift ``|dmu|/lr``
  under Adam than shallow MLPs. When per-joint ``std`` shrinks during training,
  RSL-RL's hard-coded ``1e-5`` floor can overshoot ``desired_kl`` across every
  minibatch; relaxing the lower bound lets the KL controller stay inside the
  trust region without altering the network architecture or ``std_range``.
  """

  def __init__(
    self,
    *args: Any,
    min_learning_rate: float = 1e-5,
    max_learning_rate: float = 1e-2,
    **kwargs: Any,
  ) -> None:
    if min_learning_rate <= 0.0:
      raise ValueError("min_learning_rate must be positive.")
    if max_learning_rate < min_learning_rate:
      raise ValueError("max_learning_rate must be >= min_learning_rate.")
    self.min_learning_rate = min_learning_rate
    self.max_learning_rate = max_learning_rate
    super().__init__(*args, **kwargs)

  def _adapt_learning_rate(self, kl_mean: torch.Tensor) -> None:
    if self.is_multi_gpu:
      torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
      kl_mean /= self.gpu_world_size

    if self.gpu_global_rank == 0:
      if kl_mean > self.desired_kl * 2.0:
        self.learning_rate = max(self.min_learning_rate, self.learning_rate / 1.5)
      elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
        self.learning_rate = min(self.max_learning_rate, self.learning_rate * 1.5)

    if self.is_multi_gpu:
      lr_tensor = torch.tensor(self.learning_rate, device=self.device)
      torch.distributed.broadcast(lr_tensor, src=0)
      self.learning_rate = lr_tensor.item()

    for param_group in self.optimizer.param_groups:
      param_group["lr"] = self.learning_rate

  def update(self) -> dict[str, float]:
    """Run optimization epochs over stored batches and return mean losses."""
    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    mean_rnd_loss = 0.0 if self.rnd else None
    mean_symmetry_loss = 0.0 if self.symmetry else None

    if self.actor.is_recurrent or self.critic.is_recurrent:
      generator = self.storage.recurrent_mini_batch_generator(
        self.num_mini_batches, self.num_learning_epochs
      )
    else:
      generator = self.storage.mini_batch_generator(
        self.num_mini_batches, self.num_learning_epochs
      )

    for batch in generator:
      original_batch_size = batch.observations.batch_size[0]

      if self.normalize_advantage_per_mini_batch:
        with torch.no_grad():
          batch.advantages = (batch.advantages - batch.advantages.mean()) / (
            batch.advantages.std() + 1e-8
          )  # type: ignore

      if self.symmetry:
        self.symmetry.augment_batch(batch, original_batch_size)

      self.actor(
        batch.observations,
        masks=batch.masks,
        hidden_state=batch.hidden_states[0],
        stochastic_output=True,
      )
      actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
      values = self.critic(
        batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1]
      )
      distribution_params = tuple(
        p[:original_batch_size] for p in self.actor.output_distribution_params
      )
      entropy = self.actor.output_entropy[:original_batch_size]

      if self.desired_kl is not None and self.schedule == "adaptive":
        with torch.inference_mode():
          kl = self.actor.get_kl_divergence(
            batch.old_distribution_params, distribution_params
          )  # type: ignore
          self._adapt_learning_rate(torch.mean(kl))

      ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
      surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
      surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
        ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
      )
      surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

      if self.use_clipped_value_loss:
        value_clipped = batch.values + (values - batch.values).clamp(
          -self.clip_param, self.clip_param
        )
        value_losses = (values - batch.returns).pow(2)
        value_losses_clipped = (value_clipped - batch.returns).pow(2)
        value_loss = torch.max(value_losses, value_losses_clipped).mean()
      else:
        value_loss = (batch.returns - values).pow(2).mean()

      loss = (
        surrogate_loss
        + self.value_loss_coef * value_loss
        - self.entropy_coef * entropy.mean()
      )

      rnd_loss = (
        self.rnd.compute_loss(batch.observations[:original_batch_size])
        if self.rnd
        else None
      )  # type: ignore

      if self.symmetry:
        symmetry_loss = self.symmetry.compute_loss(
          self.actor, batch, original_batch_size
        )
        if self.symmetry.use_mirror_loss:
          loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

      self.optimizer.zero_grad()
      loss.backward()
      if self.rnd:
        self.rnd.optimizer.zero_grad()
        rnd_loss.backward()  # type: ignore

      if self.is_multi_gpu:
        self.reduce_parameters()

      nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.optimizer.step()
      if self.rnd:
        self.rnd.optimizer.step()

      mean_value_loss += value_loss.item()
      mean_surrogate_loss += surrogate_loss.item()
      mean_entropy += entropy.mean().item()
      if mean_rnd_loss is not None and rnd_loss is not None:
        mean_rnd_loss += rnd_loss.item()
      if mean_symmetry_loss is not None:
        mean_symmetry_loss += symmetry_loss.item()  # type: ignore

    num_updates = self.num_learning_epochs * self.num_mini_batches
    mean_value_loss /= num_updates
    mean_surrogate_loss /= num_updates
    mean_entropy /= num_updates
    if mean_rnd_loss is not None:
      mean_rnd_loss /= num_updates
    if mean_symmetry_loss is not None:
      mean_symmetry_loss /= num_updates

    loss_dict = {
      "value": mean_value_loss,
      "surrogate": mean_surrogate_loss,
      "entropy": mean_entropy,
    }
    if mean_rnd_loss is not None:
      loss_dict["rnd"] = mean_rnd_loss
    if mean_symmetry_loss is not None:
      loss_dict["symmetry"] = mean_symmetry_loss

    self.storage.clear()
    return loss_dict
