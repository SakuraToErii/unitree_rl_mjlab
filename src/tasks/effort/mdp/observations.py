"""Locomotion observations shared with position-controlled tasks."""

from src.tasks.velocity.mdp.observations import (
  foot_air_time,
  foot_contact,
  foot_contact_forces,
  foot_height,
  phase,
)

__all__ = ["foot_air_time", "foot_contact", "foot_contact_forces", "foot_height", "phase"]
