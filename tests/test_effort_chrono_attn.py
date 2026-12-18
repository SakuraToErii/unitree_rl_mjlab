"""Numerical and observation contracts for ChronoAttn effort models."""

from __future__ import annotations

import math
import tempfile
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization
from tensordict import TensorDict

from src.tasks.effort.rl.chrono_attn import ChronoEncoder, avg_l1, initial_decay_raw
from src.tasks.effort.rl.model_cfg import ChronoActorModelCfg, ChronoCriticModelCfg
from src.tasks.effort.rl.models import ChronoActorModel, ChronoCriticModel
from src.tasks.effort.rl.training_metrics import EffortLogger


def _policy(
  obs: TensorDict,
  cfg: ChronoActorModelCfg,
  groups: tuple[str, ...] = ("state", "actions"),
) -> ChronoActorModel:
  return ChronoActorModel(
    obs,
    {"actor": list(groups)},
    "actor",
    output_dim=3,
    hidden_dims=(32, 16),
    activation=cfg.activation,
    obs_normalization=cfg.obs_normalization,
    distribution_cfg={"class_name": "GaussianDistribution"},
    output_gain=cfg.output_gain,
    history_length=cfg.history_length,
    action_obs_group=cfg.action_obs_group,
    encoder_hidden_dim=cfg.encoder_hidden_dim,
    token_hidden_dim=cfg.token_hidden_dim,
    num_heads=cfg.num_heads,
  )


def _critic(obs: TensorDict, cfg: ChronoCriticModelCfg) -> ChronoCriticModel:
  return ChronoCriticModel(
    obs,
    {"critic": ["state", "actions"]},
    "critic",
    output_dim=1,
    hidden_dims=cfg.hidden_dims,
    activation=cfg.activation,
    obs_normalization=cfg.obs_normalization,
    history_length=cfg.history_length,
    action_obs_group=cfg.action_obs_group,
    encoder_hidden_dim=cfg.encoder_hidden_dim,
    token_hidden_dim=cfg.token_hidden_dim,
    num_heads=cfg.num_heads,
    amp_bf16=cfg.amp_bf16,
  )


def _observations(sequence: torch.Tensor) -> TensorDict:
  # TensorDict insertion order must not determine feature order.
  return TensorDict(
    {"actions": sequence[:, :, 3:], "state": sequence[:, :, :3]},
    batch_size=[sequence.size(0)],
  )


def test_avg_l1_floor_and_zero_subgradient() -> None:
  x = torch.tensor([[0.0, -2.0, 1.0], [1e-10, 0.0, -1e-10]], requires_grad=True)
  y = avg_l1(x)
  torch.testing.assert_close(y, torch.tensor([[0.0, -2.0, 1.0], [0.01, 0.0, -0.01]]))
  y[0].sum().backward()
  assert x.grad is not None
  torch.testing.assert_close(x.grad[0], torch.tensor([1.0, 2 / 3, 4 / 3]))


@pytest.mark.parametrize("critic", [False, True], ids=["actor", "critic"])
@torch.no_grad()
def test_chrono_attn_matches_jax_reference_inputs(critic: bool) -> None:
  """FP32 outputs from ouralg a36bfe1 with three valid (3-state, 2-action) pairs."""
  rng = np.random.default_rng(47)
  sequence = torch.from_numpy(rng.standard_normal((2, 4, 5)).astype(np.float32))
  obs = _observations(sequence)
  dimensions = {
    "history_length": 4,
    "encoder_hidden_dim": 6,
    "token_hidden_dim": 12,
    "num_heads": 2,
  }
  if critic:
    model = _critic(obs, ChronoCriticModelCfg(**dimensions, obs_normalization=False))
    assert isinstance(model.encoder.current, torch.nn.Sequential)
    current_layers = (model.encoder.current[0], model.encoder.current[2])
    # ouralg jax-main q_head observation embedding before action concatenation.
    expected_current = torch.tensor(
      [
        [0.80047244, -0.7207272, 0.82352537, -1.6244568, -1.2107983, -0.82001996],
        [0.49783185, 0.5707756, 2.1380103, -0.96201354, 0.40362462, -1.427744],
      ]
    )
  else:
    model = _policy(obs, ChronoActorModelCfg(**dimensions, obs_normalization=False))
    assert isinstance(model.encoder.current, torch.nn.Linear)
    current_layers = (model.encoder.current,)
    expected_current = torch.tensor(
      [
        [-0.26810852, -1.8241012, 0.7269579, -1.0004063, 1.8705486, -0.30987683],
        [-0.43721846, 0.13609798, 1.1258518, -1.2322881, -1.5811516, 1.4873916],
      ]
    )
  encoder = model.encoder
  temporal, readout = encoder.temporal, encoder.readout
  for layer in (
    encoder.token[0],
    encoder.token[2],
    temporal.qkv_proj,
    temporal.out_proj,
    encoder.query,
    readout.q_proj,
    readout.kv_proj,
    readout.out_proj,
    *current_layers,
  ):
    for parameter in (layer.weight, layer.bias):
      parameter.copy_(torch.from_numpy(rng.uniform(-0.5, 0.5, parameter.shape)))

  temporal.q_norm.weight.copy_(torch.tensor([1.0, 0.5, 2.0]))
  temporal.k_norm.weight.copy_(torch.tensor([0.75, 1.0, 1.25]))
  readout.q_norm.weight.copy_(torch.tensor([1.0, 1.25, 1.5]))
  readout.k_norm.weight.copy_(torch.tensor([1.5, 0.75, 1.0]))
  # Unit RMS before epsilon, with a second row sensitive to the epsilon itself.
  x = torch.tensor([[1.0, -1.0, 1.0], [0.0, 0.003, -0.006]])
  torch.testing.assert_close(
    temporal.q_norm(x),
    torch.tensor([[0.999995, -0.4999975, 1.99999], [0.0, 0.3, -2.4]]),
    atol=1e-5,
    rtol=0,
  )

  temporal.decay_past_raw.copy_(torch.tensor([0.5, 1.0]).expm1().log())
  temporal.decay_fut_raw.copy_(torch.tensor([0.25, 0.75]).expm1().log())
  readout.decay_raw.copy_(torch.tensor([1.0, 0.25]).expm1().log())
  torch.testing.assert_close(
    temporal.bias(),
    torch.tensor(
      [
        [
          [[0.0, -0.25, -0.5], [-0.5, 0.0, -0.25], [-1.0, -0.5, 0.0]],
          [[0.0, -0.75, -1.5], [-1.0, 0.0, -0.75], [-2.0, -1.0, 0.0]],
        ]
      ]
    ),
  )
  torch.testing.assert_close(
    readout.bias(), torch.tensor([[[[-2.0, -1.0, 0.0]], [[-0.5, -0.25, 0.0]]]])
  )

  # encode(Window) uses states 0..2, actions from frames 1..3 and current state 3.
  expected_history = torch.tensor(
    [
      [-1.9462848, -0.31692672, -0.23981473, 1.1429737, 0.35139957, -2.0026007],
      [-2.2453573, -0.7471643, -0.15734074, -0.14549863, -1.3540806, -1.350558],
    ]
  )
  current, history = model.get_latent(obs).chunk(2, dim=-1)
  torch.testing.assert_close(current, expected_current, atol=1e-5, rtol=0)
  torch.testing.assert_close(history, expected_history, atol=1e-5, rtol=0)


@pytest.mark.parametrize("critic", [False, True], ids=["actor", "critic"])
def test_action_window_boundaries(critic: bool) -> None:
  """The oldest previous action is outside the window. The latest belongs to history."""
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(47)
    encoder = ChronoEncoder(3, 2, 4, 8, 16, 2, critic=critic)
    sequence = torch.randn(2, 5, 5)
    upstream = torch.randn(2, 16)

  def evaluate(frames: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    features = encoder(frames.requires_grad_())
    grads = torch.autograd.grad(features, (frames, *encoder.parameters()), upstream)
    return features, grads

  oldest_changed = sequence.clone()
  oldest_changed[:, 0, 3:] += 10
  features, grads = evaluate(sequence)
  changed_features, changed_grads = evaluate(oldest_changed)
  torch.testing.assert_close(changed_features, features, rtol=0, atol=0)
  torch.testing.assert_close(changed_grads, grads, rtol=0, atol=0)
  assert torch.count_nonzero(grads[0][:, 0, 3:]) == 0
  assert torch.count_nonzero(grads[0][:, -1, 3:]) > 0

  latest_changed = sequence.detach().clone()
  latest_changed[:, -1, 3:] += 10
  current, history = features.chunk(2, dim=-1)
  changed_current, changed_history = encoder(latest_changed).chunk(2, dim=-1)
  assert torch.equal(changed_current, current)
  assert not torch.equal(changed_history, history)


@pytest.mark.parametrize(
  ("groups", "match"),
  [
    (("state",), "actions.*exactly once"),
    (("state", "actions", "actions"), "actions.*exactly once"),
    (("actions",), "state observation group"),
  ],
)
def test_invalid_observation_groups(groups: tuple[str, ...], match: str) -> None:
  obs = _observations(torch.zeros(2, 5, 5))
  with pytest.raises(ValueError, match=match):
    _policy(obs, ChronoActorModelCfg(history_length=5), groups)


@pytest.mark.parametrize("action_group", ["actions", "previous_control"])
def test_action_group_is_always_last(action_group: str) -> None:
  sequence = torch.randn(2, 5, 5, generator=torch.Generator().manual_seed(41))
  obs = TensorDict({"state": sequence[:, :, :3], action_group: sequence[:, :, 3:]}, [2])
  cfg = ChronoActorModelCfg(history_length=5, action_obs_group=action_group)
  policy = _policy(obs, cfg, ("state", action_group))
  reversed_policy = _policy(obs, cfg, (action_group, "state"))
  reversed_policy.load_state_dict(policy.state_dict())
  assert reversed_policy.obs_groups == ["state", action_group]
  assert torch.equal(reversed_policy(obs), policy(obs))


@pytest.mark.parametrize(("history", "heads"), [(6, 8), (5, 8), (5, 1), (2, 8)])
def test_chrono_attn_initialization(history: int, heads: int) -> None:
  assert ChronoActorModelCfg().history_length == 6
  assert ChronoCriticModelCfg().history_length == 6
  cfg = ChronoActorModelCfg(history_length=history, num_heads=heads)
  obs = _observations(torch.zeros(2, history, 9))
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(73)
    policy = _policy(obs, cfg)
  encoder = policy.encoder
  temporal, readout = encoder.temporal, encoder.readout
  rates = np.geomspace(1, 1 / (history - 1), heads) if heads > 1 else np.array([0.5])
  expected = torch.from_numpy((rates + np.log(-np.expm1(-rates))).astype(np.float32))
  for raw in (temporal.decay_past_raw, temporal.decay_fut_raw, readout.decay_raw):
    assert isinstance(raw, torch.nn.Parameter)
    torch.testing.assert_close(raw, expected, atol=1e-7, rtol=0)
  for attention in (temporal, readout):
    for norm in (attention.q_norm, attention.k_norm):
      assert isinstance(norm.weight, torch.nn.Parameter)
      torch.testing.assert_close(
        norm.weight, torch.ones(cfg.encoder_hidden_dim // heads)
      )
  for layer in (
    temporal.qkv_proj,
    temporal.out_proj,
    readout.q_proj,
    readout.kv_proj,
    readout.out_proj,
  ):
    torch.testing.assert_close(layer.bias, torch.zeros_like(layer.bias))
    # Fused projections retain the Xavier range of each square matrix.
    bound = math.sqrt(3 / layer.in_features)
    for block in layer.weight.split(layer.in_features):
      assert 0.95 * bound < block.abs().max() <= bound
  assert isinstance(encoder.current, torch.nn.Linear)
  for layer in (
    encoder.token[0],
    encoder.token[2],
    encoder.query,
    encoder.current,
  ):
    bound = 1 / math.sqrt(layer.in_features)
    assert layer.weight.abs().max() <= bound
    assert 0 < layer.bias.abs().max() <= bound
  assert policy.get_latent(obs).shape == (2, 2 * cfg.encoder_hidden_dim)
  assert torch.isfinite(policy(obs)).all()


def test_multi_group_normalization_and_policy_gradients() -> None:
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(19)
    sequence = torch.randn(8, 5, 9) * 2.5 + 3
    obs = _observations(sequence)
    policy = _policy(obs, ChronoActorModelCfg(history_length=5))
    policy.update_normalization(obs)
    mean = sequence.mean((0, 1))
    std = sequence.std((0, 1), correction=0)
    torch.testing.assert_close(policy.obs_normalizer.mean, mean)
    torch.testing.assert_close(policy.obs_normalizer.std, std)
    normalized = (sequence - mean) / (std + policy.obs_normalizer.eps)
    torch.testing.assert_close(policy.get_latent(obs), policy.encoder(normalized))
    torch.testing.assert_close(policy.as_jit()(sequence), policy(obs))

    actions = policy(obs, stochastic_output=True)
    loss = -policy.get_output_log_prob(actions).mean()
    loss.backward()
  for name, parameter in policy.named_parameters():
    grad = parameter.grad
    assert grad is not None and torch.isfinite(grad).all(), name
    assert grad.abs().max() > 0, name
    if "decay_" in name or "_norm.weight" in name:
      assert (grad != 0).all(), name


def test_critic_keeps_rsl_rl_value_head_initialization() -> None:
  cfg = ChronoCriticModelCfg(
    history_length=5, hidden_dims=(512, 256, 128), obs_normalization=True
  )
  obs = _observations(torch.zeros(2, 5, 9))
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(73)
    critic = _critic(obs, cfg)
    torch.manual_seed(73)
    reference = MLPModel(
      TensorDict({"latent": torch.zeros(2, 256)}, [2]),
      {"critic": ["latent"]},
      "critic",
      output_dim=1,
      hidden_dims=cfg.hidden_dims,
      activation=cfg.activation,
      obs_normalization=True,
    )
  assert critic.distribution is None
  torch.testing.assert_close(
    critic.mlp.state_dict(), reference.mlp.state_dict(), rtol=0, atol=0
  )
  assert isinstance(critic.encoder.current, torch.nn.Sequential)
  for layer in (critic.encoder.current[0], critic.encoder.current[2]):
    bound = 1 / math.sqrt(layer.in_features)
    assert 0.95 * bound < layer.weight.abs().max() <= bound
    assert 0 < layer.bias.abs().max() <= bound


def test_critic_tracks_its_own_statistics_and_backpropagates_value_loss() -> None:
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(29)
    sequence = torch.randn(8, 5, 9) * 2.5 + 3
    obs = _observations(sequence)
    actor = _policy(obs, ChronoActorModelCfg(history_length=5))
    critic = _critic(
      obs, ChronoCriticModelCfg(history_length=5, obs_normalization=True)
    )

  assert actor.encoder is not critic.encoder
  assert {p.data_ptr() for p in actor.parameters()}.isdisjoint(
    p.data_ptr() for p in critic.parameters()
  )
  assert not torch.equal(actor.encoder.query.weight, critic.encoder.query.weight)
  assert isinstance(actor.obs_normalizer, EmpiricalNormalization)
  assert isinstance(critic.obs_normalizer, EmpiricalNormalization)
  actor.update_normalization(_observations(-sequence))
  critic.update_normalization(obs)
  mean = sequence.mean((0, 1))
  std = sequence.std((0, 1), correction=0)
  torch.testing.assert_close(actor.obs_normalizer.mean, -mean)
  torch.testing.assert_close(critic.obs_normalizer.mean, mean)
  torch.testing.assert_close(critic.obs_normalizer.std, std)
  normalized = (sequence - mean) / (std + critic.obs_normalizer.eps)
  torch.testing.assert_close(critic.get_latent(obs), critic.encoder(normalized))
  torch.testing.assert_close(torch.jit.script(critic.as_jit())(sequence), critic(obs))

  values = critic(obs)
  assert values.shape == (8, 1)
  values.square().mean().backward()
  assert all(p.grad is None for p in actor.parameters())
  for name, parameter in critic.named_parameters():
    grad = parameter.grad
    assert grad is not None and torch.isfinite(grad).all(), name
    assert grad.abs().max() > 0, name
    if "decay_" in name or "_norm.weight" in name:
      assert (grad != 0).all(), name


@pytest.mark.parametrize(
  ("field", "value"),
  [
    ("history_length", 1),
    ("num_heads", 0),
    ("encoder_hidden_dim", 0),
    ("token_hidden_dim", -1),
    ("encoder_hidden_dim", 15),
    ("action_obs_group", ""),
    ("action_obs_group", "  "),
    ("action_obs_group", 1),
  ],
)
def test_invalid_config_and_direct_model_arguments(
  field: str, value: int | str
) -> None:
  cfg = ChronoActorModelCfg(history_length=5)
  with pytest.raises(ValueError, match=field):
    replace(cfg, **{field: value})
  setattr(cfg, field, value)
  with pytest.raises(ValueError, match=field):
    _policy(_observations(torch.zeros(2, 5, 9)), cfg)
  critic_cfg = ChronoCriticModelCfg(history_length=5)
  with pytest.raises(ValueError, match=field):
    replace(critic_cfg, **{field: value})
  setattr(critic_cfg, field, value)
  with pytest.raises(ValueError, match=field):
    _critic(_observations(torch.zeros(2, 5, 9)), critic_cfg)


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({"obs_dim": 0}, "obs_dim"),
    ({"action_dim": 0}, "action_dim"),
    ({"past_length": 0}, "past_length"),
    ({"embed_dim": 0}, "embed_dim"),
    ({"token_hidden_dim": 0}, "token_hidden_dim"),
    ({"num_heads": 0}, "num_heads"),
    ({"embed_dim": 15}, "embed_dim"),
  ],
)
def test_direct_chrono_encoder_rejects_invalid_dimensions(
  kwargs: dict[str, int], match: str
) -> None:
  base = {
    "obs_dim": 3,
    "action_dim": 6,
    "past_length": 4,
    "embed_dim": 16,
    "token_hidden_dim": 32,
    "num_heads": 4,
  }
  with pytest.raises(ValueError, match=match):
    ChronoEncoder(**(base | kwargs))
  with pytest.raises(ValueError, match="num_heads"):
    initial_decay_raw(0, 4)
  with pytest.raises(ValueError, match="past_length"):
    initial_decay_raw(4, 0)


@pytest.mark.parametrize("critic", [False, True], ids=["actor", "critic"])
@pytest.mark.parametrize("shape", [(2, 5), (2, 4, 6), (2, 5, 0)])
def test_invalid_group_shape(critic: bool, shape: tuple[int, ...]) -> None:
  obs = _observations(torch.zeros(2, 5, 9))
  if critic:
    cfg = ChronoCriticModelCfg(history_length=5, obs_normalization=True)
    model = _critic(obs, cfg)
  else:
    cfg = ChronoActorModelCfg(history_length=5)
    model = _policy(obs, cfg)
  obs["actions"] = torch.zeros(shape)
  with pytest.raises(ValueError, match="actions"):
    _critic(obs, cfg) if critic else _policy(obs, cfg)
  for consume in (model.get_latent, model.update_normalization):
    with pytest.raises(ValueError, match="actions"):
      consume(obs)


@pytest.mark.parametrize("critic", [False, True], ids=["actor", "critic"])
def test_group_widths_cannot_shift_within_a_fixed_total(critic: bool) -> None:
  sequence = torch.zeros(2, 5, 9)
  obs0 = _observations(sequence)
  model = (
    _critic(obs0, ChronoCriticModelCfg(history_length=5, obs_normalization=True))
    if critic
    else _policy(obs0, ChronoActorModelCfg(history_length=5))
  )
  obs = TensorDict({"state": sequence[:, :, :4], "actions": sequence[:, :, 4:]}, [2])
  for consume in (model.get_latent, model.update_normalization):
    with pytest.raises(ValueError, match="state"):
      consume(obs)


def test_chrono_attn_diagnostics_and_effort_logger_scalars() -> None:
  cfg = ChronoActorModelCfg()
  policy = _policy(_observations(torch.zeros(2, cfg.history_length, 9)), cfg)
  expected_decay = float(np.geomspace(1.0, 0.2, cfg.num_heads).mean())
  metrics = policy.diagnostics()
  assert set(metrics) == {
    "ChronoAttn/decay_past_mean",
    "ChronoAttn/decay_future_mean",
    "ChronoAttn/decay_readout_mean",
    "ChronoAttn/temporal_q_norm_weight_mean",
    "ChronoAttn/temporal_k_norm_weight_mean",
    "ChronoAttn/readout_q_norm_weight_mean",
    "ChronoAttn/readout_k_norm_weight_mean",
  }
  for key in (
    "ChronoAttn/decay_past_mean",
    "ChronoAttn/decay_future_mean",
    "ChronoAttn/decay_readout_mean",
  ):
    assert metrics[key] == pytest.approx(expected_decay, abs=1e-6)
  for key in (
    "ChronoAttn/temporal_q_norm_weight_mean",
    "ChronoAttn/temporal_k_norm_weight_mean",
    "ChronoAttn/readout_q_norm_weight_mean",
    "ChronoAttn/readout_k_norm_weight_mean",
  ):
    assert metrics[key] == pytest.approx(1.0, abs=1e-6)

  with tempfile.TemporaryDirectory() as tmp:
    logger = EffortLogger(
      log_dir=tmp,
      cfg={"num_steps_per_env": 24, "algorithm": {"rnd_cfg": None}},
      env_cfg={},
      num_envs=2,
      is_distributed=False,
      gpu_world_size=1,
      gpu_global_rank=0,
      device="cpu",
      policy=policy,
    )
    logger.writer = Mock()
    logger.log(
      it=7,
      start_it=0,
      total_it=10,
      collect_time=1.0,
      learn_time=1.0,
      loss_dict={},
      learning_rate=1e-3,
      action_std=torch.ones(1),
      rnd_weight=None,
    )
    logged = {
      call.args[0]: (call.args[1], call.args[2])
      for call in logger.writer.add_scalar.call_args_list
    }
  for key, value in metrics.items():
    assert key in logged
    assert logged[key][0] == pytest.approx(value, abs=1e-6)
    assert logged[key][1] == 7


def test_chrono_attn_bf16_amp_dtypes_gradients_and_compile_graph() -> None:
  actor_cfg = ChronoActorModelCfg(history_length=6)
  assert not hasattr(actor_cfg, "amp_bf16")
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(31)
    sequence = torch.randn(4, 6, 9)
    obs = _observations(sequence)
    actor = _policy(obs, actor_cfg)
    critic = _critic(
      obs, ChronoCriticModelCfg(history_length=6, obs_normalization=True, amp_bf16=True)
    )
  assert not actor.amp_bf16
  assert critic.amp_bf16

  # Inside BF16 autocast, QK-RMSNorm and avg_l1 preserve BF16 dtype so SDPA gets
  # matching Q/K/V/bias dtypes without mixed-precision errors on CUDA.
  with torch.amp.autocast("cpu", dtype=torch.bfloat16):
    q, k, v = critic.encoder.temporal.qkv_proj(
      critic.encoder.token(sequence[:, :-1])
    ).chunk(3, dim=-1)
    assert critic.encoder.temporal.q_norm(critic.encoder.temporal._heads(q)).dtype is (
      torch.bfloat16
    )
    assert critic.encoder.temporal._heads(v).dtype is torch.bfloat16
    assert avg_l1(q).dtype is torch.bfloat16

  # Zero Dynamo graph breaks for FP32 actor and BF16 critic.
  assert (
    torch._dynamo.explain(actor)(obs, stochastic_output=True).graph_break_count == 0
  )
  assert torch._dynamo.explain(critic)(obs).graph_break_count == 0

  # Public outputs stay FP32 for distribution math and PPO loss stability.
  actions = actor(obs, stochastic_output=True)
  values = critic(obs)
  assert actions.dtype is torch.float32
  assert values.dtype is torch.float32
  (-actor.get_output_log_prob(actions).mean() + values.square().mean()).backward()
  for model in (actor, critic):
    for name, parameter in model.named_parameters():
      grad = parameter.grad
      assert grad is not None and grad.dtype is torch.float32, name
      assert torch.isfinite(grad).all() and grad.abs().max() > 0, name
      if "decay_" in name or "_norm.weight" in name:
        assert (grad != 0).all(), name
