"""Train effort policies with RSL-RL and export torque-aware ONNX models."""

import logging
from typing import Any

import wandb
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.rl.runner import MjlabOnPolicyRunner

from src.tasks.effort.rl.exporter import get_effort_metadata
from src.tasks.effort.rl.training_metrics import EffortLogger

logger = logging.getLogger(__name__)


class EffortOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    train_cfg: dict[str, Any],
    log_dir: str | None = None,
    device: str = "cpu",
  ) -> None:
    resolved_cfg = dict(train_cfg)
    if resolved_cfg.get("torch_compile_mode") == "auto":
      resolved_cfg["torch_compile_mode"] = (
        "default" if str(device).startswith("cuda") else None
      )
    if resolved_cfg.get("amp_bf16"):
      for key in ("actor", "critic"):
        model_cfg = resolved_cfg.get(key)
        if isinstance(model_cfg, dict) and "amp_bf16" in model_cfg:
          resolved_cfg[key] = {**model_cfg, "amp_bf16": True}
    super().__init__(env, resolved_cfg, log_dir, device)
    if log_dir and not self.logger.disable_logs:
      self.logger = EffortLogger(
        log_dir=log_dir,
        cfg=self.cfg,
        env_cfg=env.cfg,
        num_envs=env.num_envs,
        is_distributed=self.is_distributed,
        gpu_world_size=self.gpu_world_size,
        gpu_global_rank=self.gpu_global_rank,
        device=device,
        policy=self.alg.get_policy(),
        critic=getattr(self.alg, "_raw_critic", self.alg.critic),
      )

  def save(self, path: str, infos: dict[str, Any] | None = None) -> None:
    super().save(path, infos)
    policy_dir, filename, onnx_path = self._get_export_paths(path)
    try:
      self.export_policy_to_onnx(str(policy_dir), filename)
      use_wandb = self.logger.logger_type in ("wandb", "WandbLogWriter")
      run_name = wandb.run.name if use_wandb and wandb.run else "local"
      metadata = get_effort_metadata(
        self.env.unwrapped,
        run_name or "local",
        obs_groups=tuple(self.alg.get_policy().obs_groups),
      )
      attach_metadata_to_onnx(str(onnx_path), metadata)
      if use_wandb and self.cfg["upload_model"]:
        wandb.save(str(onnx_path), base_path=str(policy_dir))
    except Exception:
      logger.exception("ONNX export failed for %s", path)
