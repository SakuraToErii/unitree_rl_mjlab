"""Restore RSL-RL agent settings shared by playback and evaluation."""

from pathlib import Path
from typing import Any

import yaml


def load_saved_agent_config(
  checkpoint: Path, defaults: dict[str, Any]
) -> dict[str, Any]:
  """Restore the network and action clipping used to train this checkpoint."""
  config_path = checkpoint.parent / "params" / "agent.yaml"
  if not config_path.is_file():
    return defaults

  # mjlab.dump_yaml emits tuples. Allow only that tag in addition to safe YAML.
  class ConfigLoader(yaml.SafeLoader):
    pass

  ConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
  )
  saved = yaml.load(config_path.read_text(), Loader=ConfigLoader)
  if not isinstance(saved, dict):
    raise ValueError(f"Invalid agent configuration: {config_path}")

  def merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = base.copy()
    for key, value in overrides.items():
      if isinstance(value, dict) and isinstance(result.get(key), dict):
        result[key] = merge(result[key], value)
      else:
        result[key] = value
    return result

  return merge(defaults, saved)
