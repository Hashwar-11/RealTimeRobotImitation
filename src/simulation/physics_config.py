"""Documented physics, contact, and tabletop workspace parameters for dynamic MuJoCo simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ManipulableObjectSpec:
    """Physical and geometric specification for a dynamic free-body object on the tabletop."""

    name: str
    object_class: str
    color: str
    shape: str  # "cylinder" | "box"
    size_m: tuple[float, float, float]  # cylinder: (radius, half_height, 0); box: (hx, hy, hz)
    mass_kg: float
    initial_pos_world_m: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    support_surface: str = "table"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PhysicsConfig:
    """Explicit physics & solver assumptions for the Unitree G1 + Revo tabletop simulation.

    Notes:
    - Pelvis is welded at standing height (`z=0.79m`) to isolate upper-body manipulation
      from lower-body bipedal balancing until a full whole-body WBC controller is added.
    - Revo palm and finger collision geoms are enabled dynamically on top of
      `assets/unitree_g1/g1_with_revo_hands.xml` without altering the source asset file.
    """

    timestep_s: float = 0.002
    control_dt_s: float = 0.02
    substeps_per_control: int = 10
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    pelvis_weld_pos_m: tuple[float, float, float] = (0.0, 0.0, 0.79)
    hand_friction: tuple[float, float, float] = (1.8, 0.03, 0.005)
    object_friction: tuple[float, float, float] = (1.6, 0.03, 0.005)
    table_friction: tuple[float, float, float] = (0.85, 0.01, 0.002)
    contact_solref: tuple[float, float] = (0.015, 1.0)
    contact_solimp: tuple[float, float, float, float, float] = (0.95, 0.99, 0.001, 0.5, 2.0)
    table_pos_world_m: tuple[float, float, float] = (0.46, 0.0, 0.76)  # top surface z = 0.78m
    table_half_sizes_m: tuple[float, float, float] = (0.24, 0.36, 0.02)
    camera_name: str = "table_rgbd_cam"
    objects: tuple[ManipulableObjectSpec, ...] = field(
        default_factory=lambda: (
            ManipulableObjectSpec(
                name="red_bottle",
                object_class="bottle",
                color="red",
                shape="cylinder",
                size_m=(0.030, 0.080, 0.0),
                mass_kg=0.12,
                initial_pos_world_m=(0.38, -0.11, 0.860),
                rgba=(0.90, 0.08, 0.08, 1.0),
            ),
            ManipulableObjectSpec(
                name="blue_cup",
                object_class="cup",
                color="blue",
                shape="cylinder",
                size_m=(0.028, 0.052, 0.0),
                mass_kg=0.10,
                initial_pos_world_m=(0.38, 0.14, 0.832),
                rgba=(0.08, 0.25, 0.92, 1.0),
            ),
            ManipulableObjectSpec(
                name="green_box",
                object_class="box",
                color="green",
                shape="box",
                size_m=(0.030, 0.030, 0.022),
                mass_kg=0.12,
                initial_pos_world_m=(0.45, 0.02, 0.802),
                rgba=(0.08, 0.78, 0.16, 1.0),
            ),
        )
    )

    @property
    def table_top_z_m(self) -> float:
        return float(self.table_pos_world_m[2] + self.table_half_sizes_m[2])
