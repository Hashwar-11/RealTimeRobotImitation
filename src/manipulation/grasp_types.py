"""Typed schemas for Phase 6 five-finger Revo grasp planning and simulated contact verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ObjectGeometry:
    """Estimated 3D manipulation geometry decoupled from visual class labels."""

    shape_type: str  # "cylinder" | "box"
    diameter_m: float
    height_m: float
    width_x_m: float
    width_y_m: float
    center_world_m: tuple[float, float, float]
    confidence: float = 0.85
    principal_axis_world: tuple[float, float, float] = (0.0, 0.0, 1.0)
    tilt_rad: float = 0.0
    is_lying: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GraspCandidate:
    """Single candidate pre-grasp/grasp/lift wrist pose plus asymmetric 11-DoF hand targets."""

    candidate_id: int
    arm: str  # "left" | "right"
    grasp_type: str  # "cylindrical_power" | "box_pinch"
    pre_grasp_wrist_world_m: tuple[float, float, float]
    grasp_wrist_world_m: tuple[float, float, float]
    lift_wrist_world_m: tuple[float, float, float]
    wrist_rot_world: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    open_hand_joints: dict[str, float]
    close_hand_joints: dict[str, float]
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": int(self.candidate_id),
            "arm": self.arm,
            "grasp_type": self.grasp_type,
            "pre_grasp_wrist_world_m": [round(float(v), 4) for v in self.pre_grasp_wrist_world_m],
            "grasp_wrist_world_m": [round(float(v), 4) for v in self.grasp_wrist_world_m],
            "lift_wrist_world_m": [round(float(v), 4) for v in self.lift_wrist_world_m],
            "open_hand_joints": {k: round(float(v), 4) for k, v in self.open_hand_joints.items()},
            "close_hand_joints": {k: round(float(v), 4) for k, v in self.close_hand_joints.items()},
            "score": round(float(self.score), 4),
        }


@dataclass
class GraspPlan:
    """Validated grasp plan containing feasible IK solutions or explicit rejection reason."""

    feasible: bool
    object_name: str
    geometry: ObjectGeometry
    selected_candidate: GraspCandidate | None = None
    q_pre_grasp: np.ndarray | None = None
    q_grasp: np.ndarray | None = None
    q_close: np.ndarray | None = None
    q_lift: np.ndarray | None = None
    rejected_candidates: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": bool(self.feasible),
            "object_name": self.object_name,
            "geometry": self.geometry.to_dict(),
            "selected_candidate": (
                self.selected_candidate.to_dict() if self.selected_candidate is not None else None
            ),
            "rejected_candidates": list(self.rejected_candidates),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GraspVerificationResult:
    """Honest contact + kinematics verification result (explicitly marks simulated MuJoCo contacts)."""

    success: bool
    contact_detected: bool
    thumb_and_finger_contact: bool
    contact_count: int
    normal_force_n: float
    lift_height_m: float
    dropped: bool
    verification_source: str = "mujoco_simulated_contact"
    has_physical_tactile_sensors: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
