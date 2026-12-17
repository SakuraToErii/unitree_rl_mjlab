"""ChronoAttn observation-history attention for fixed-length mjlab windows."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def avg_l1(x: torch.Tensor) -> torch.Tensor:
  y = x.float()
  return (y / y.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)).to(dtype=x.dtype)


class _HeadRMSNorm(nn.Module):
  """Share one scale vector across heads. ONNX opset 18 needs primitive ops."""

  def __init__(self, head_dim: int) -> None:
    super().__init__()
    self.weight = nn.Parameter(torch.ones(head_dim))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y = x.float()
    normed = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + 1e-5)
    return (normed * self.weight.float()).to(dtype=x.dtype)


def initial_decay_raw(num_heads: int, past_length: int) -> torch.Tensor:
  """Inverse softplus of geometric rates spanning one step to the full past."""
  if num_heads <= 0:
    raise ValueError("num_heads must be positive.")
  if past_length <= 0:
    raise ValueError("past_length must be positive.")
  if num_heads == 1:
    rates = torch.tensor([0.5], dtype=torch.float64)
  else:
    rates = torch.logspace(0, -math.log10(past_length), num_heads, dtype=torch.float64)
  return rates.expm1().log().float()


def _attention_projection(embed_dim: int, projections: int = 1) -> nn.Linear:
  layer = nn.Linear(embed_dim, projections * embed_dim)
  # Each fused block has the fan-out of a single Q, K or V projection.
  for block in layer.weight.chunk(projections):
    nn.init.xavier_uniform_(block)
  nn.init.zeros_(layer.bias)
  return layer


class _Attention(nn.Module):
  def __init__(self, embed_dim: int, num_heads: int) -> None:
    super().__init__()
    self.num_heads = num_heads
    self.head_dim = embed_dim // num_heads
    self.q_norm = _HeadRMSNorm(self.head_dim)
    self.k_norm = _HeadRMSNorm(self.head_dim)
    self.out_proj = _attention_projection(embed_dim)

  def _heads(self, x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(
      1, 2
    )

  def _attend(
    self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor
  ) -> torch.Tensor:
    query = self.q_norm(self._heads(q))
    key = self.k_norm(self._heads(k))
    value = self._heads(v).to(dtype=query.dtype)
    output = F.scaled_dot_product_attention(
      query, key, value, attn_mask=bias.to(dtype=query.dtype)
    )
    return self.out_proj(output.transpose(1, 2).flatten(2))


class _TemporalSelfAttention(_Attention):
  def __init__(self, embed_dim: int, num_heads: int, past_length: int) -> None:
    super().__init__(embed_dim, num_heads)
    self.qkv_proj = _attention_projection(embed_dim, 3)
    decay = initial_decay_raw(num_heads, past_length)
    self.decay_past_raw = nn.Parameter(decay)
    self.decay_fut_raw = nn.Parameter(decay.clone())
    positions = torch.arange(past_length, dtype=torch.float32)
    offsets = positions[:, None] - positions[None, :]
    self.register_buffer("past_dist", offsets.clamp_min(0), persistent=False)
    self.register_buffer("future_dist", (-offsets).clamp_min(0), persistent=False)

  def bias(self) -> torch.Tensor:
    past = F.softplus(self.decay_past_raw)[:, None, None] * self.past_dist
    future = F.softplus(self.decay_fut_raw)[:, None, None] * self.future_dist
    return -(past + future).unsqueeze(0)

  def forward(self, tokens: torch.Tensor) -> torch.Tensor:
    q, k, v = self.qkv_proj(tokens).chunk(3, dim=-1)
    return self._attend(q, k, v, self.bias())


class _CrossAttentionReadout(_Attention):
  def __init__(self, embed_dim: int, num_heads: int, past_length: int) -> None:
    super().__init__(embed_dim, num_heads)
    self.q_proj = _attention_projection(embed_dim)
    self.kv_proj = _attention_projection(embed_dim, 2)
    self.decay_raw = nn.Parameter(initial_decay_raw(num_heads, past_length))
    self.register_buffer(
      "readout_dist",
      torch.arange(past_length - 1, -1, -1, dtype=torch.float32),
      persistent=False,
    )

  def bias(self) -> torch.Tensor:
    return -F.softplus(self.decay_raw)[None, :, None, None] * self.readout_dist

  def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
    k, v = self.kv_proj(memory).chunk(2, dim=-1)
    return self._attend(self.q_proj(query), k, v, self.bias())


def _frame_mlp(input_dim: int, hidden_dim: int, embed_dim: int) -> nn.Sequential:
  return nn.Sequential(
    nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, embed_dim)
  )


class ChronoEncoder(nn.Module):
  """Fuse the current-frame embedding with a current-conditioned readout."""

  def __init__(
    self,
    obs_dim: int,
    action_dim: int,
    past_length: int,
    embed_dim: int,
    token_hidden_dim: int,
    num_heads: int,
    *,
    critic: bool = False,
  ) -> None:
    super().__init__()
    if obs_dim <= 0:
      raise ValueError("obs_dim must be positive.")
    if action_dim <= 0:
      raise ValueError("action_dim must be positive.")
    if past_length <= 0:
      raise ValueError("past_length must be positive.")
    if embed_dim <= 0:
      raise ValueError("embed_dim must be positive.")
    if token_hidden_dim <= 0:
      raise ValueError("token_hidden_dim must be positive.")
    if num_heads <= 0:
      raise ValueError("num_heads must be positive.")
    if embed_dim % num_heads:
      raise ValueError("embed_dim must be divisible by num_heads.")
    self.obs_dim = obs_dim
    self.token = _frame_mlp(obs_dim + action_dim, token_hidden_dim, embed_dim)
    self.temporal = _TemporalSelfAttention(embed_dim, num_heads, past_length)
    self.query = nn.Linear(obs_dim, embed_dim)
    self.readout = _CrossAttentionReadout(embed_dim, num_heads, past_length)
    self.current: nn.Module = (
      _frame_mlp(obs_dim, token_hidden_dim, embed_dim)
      if critic
      else nn.Linear(obs_dim, embed_dim)
    )

  def forward(self, sequence: torch.Tensor) -> torch.Tensor:
    # mjlab records a_k alongside o_{k+1}. Pair each past state with its own action.
    obs = sequence[:, :, : self.obs_dim]
    past = torch.cat((obs[:, :-1], sequence[:, 1:, self.obs_dim :]), dim=-1)
    current = obs[:, -1]
    tokens = self.token(past)
    memory = avg_l1(tokens + self.temporal(tokens))
    query = self.query(current).unsqueeze(1)
    history = avg_l1(query[:, 0] + self.readout(query, memory)[:, 0])
    return torch.cat((avg_l1(self.current(current)), history), dim=-1)

  @torch.jit.unused
  @torch.no_grad()
  def diagnostics(self, prefix: str = "ChronoAttn") -> dict[str, float]:
    """Return ChronoAttn decay rates and QK-RMSNorm weight means for training logs."""
    return {
      f"{prefix}/decay_past_mean": F.softplus(self.temporal.decay_past_raw)
      .mean()
      .item(),
      f"{prefix}/decay_future_mean": F.softplus(self.temporal.decay_fut_raw)
      .mean()
      .item(),
      f"{prefix}/decay_readout_mean": F.softplus(self.readout.decay_raw).mean().item(),
      f"{prefix}/temporal_q_norm_weight_mean": self.temporal.q_norm.weight.mean().item(),
      f"{prefix}/temporal_k_norm_weight_mean": self.temporal.k_norm.weight.mean().item(),
      f"{prefix}/readout_q_norm_weight_mean": self.readout.q_norm.weight.mean().item(),
      f"{prefix}/readout_k_norm_weight_mean": self.readout.k_norm.weight.mean().item(),
    }
