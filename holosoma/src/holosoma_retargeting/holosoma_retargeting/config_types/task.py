"""Configuration types for retargeting task settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskConfig:
    """Task-specific configuration parameters.

    These parameters control task-specific behavior like ground meshgrid generation,
    object sampling, augmentation, and scaling. Can be overridden via CLI.
    """

    # Object name
    # Auto-determined based on task_type if None: "largebox" for object_interaction,
    # "multi_boxes" for climbing, "ground" for robot_only
    object_name: str | None = None

    # Ground meshgrid (robot_only task)
    ground_size: int = 15
    ground_range: tuple[float, float] = (-1.0, 1.0)

    # Climbing ground meshgrid (climbing task)
    climbing_ground_size: int = 8
    climbing_ground_range: tuple[float, float] = (-2.0, 2.0)

    # Surface weight parameters for climbing object sampling (climbing task)
    # Used in weighted_surface_sampling: points with z-coordinate > threshold get high weight
    # This biases sampling toward top surfaces (important for climbing contact points)
    surface_weight_threshold: float = 0.9  # z-coordinate threshold for high-weight points
    surface_weight_high: int = 20  # Weight for top surface points (z > threshold)
    surface_weight_low: int = 1  # Weight for other points

    # Points sampled off the object surface to form the interaction mesh's object side.
    # `sample_surface_even` spreads them uniformly by AREA, so a compact object like
    # largebox (0.64 m^2 over a 0.47 m box) gets dense coverage everywhere the hands go,
    # while a floorlamp (0.37 m^2 spread over 1.72 m, most of it shade and base) gets
    # only ~4 points within 10 cm of the grip against largebox's 9.
    #
    # 300 rather than the upstream 100: measured on the hand-object residual (robot hand
    # gap minus the human's own wrist gap, since the human grips with fingers and their
    # wrist is 3-12 cm off the surface to begin with), clothesstand goes +7.24 -> +6.60 cm
    # at 300 and +6.35 at 800, floorlamp barely moves. 300 buys most of the available gain
    # for ~1.5x the solve time; 800 costs ~2.5x for another 0.25 cm.
    object_sample_count: int = 300

    # Object directory (for climbing tasks)
    # Auto-determined from data_path / task_name if None
    object_dir: Path | None = None
