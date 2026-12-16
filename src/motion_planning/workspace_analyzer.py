"""Cartesian workspace feasibility analysis and best-arm selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np

from spatial.spatial_types import WorkspaceBounds


@dataclass(frozen=True)
class ReachabilityReport:
    """Explicit kinematic & obstacle-clearance reachability verdict."""

    reachable: bool
    chosen_arm: str
    shoulder_distance_m: float
    margin_to_max_reach_m: float
    table_clearance_m: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class WorkspaceAnalyzer:
    """Evaluates wrist-target reachability against G1 shoulder kinematics & tabletop clearance."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        workspace: WorkspaceBounds | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.workspace = workspace or WorkspaceBounds()
        self._l_sh_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_shoulder_pitch_link"))
        self._r_sh_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_pitch_link"))

    def shoulder_position(self, arm: str) -> np.ndarray:
        bid = self._l_sh_id if arm == "left" else self._r_sh_id
        return self.data.xpos[bid].copy()

    def choose_arm(self, target_world_m: np.ndarray, *, requested_arm: str = "auto") -> str:
        req = requested_arm.lower().strip()
        if req in ("left", "right"):
            return req
        d_l = float(np.linalg.norm(target_world_m - self.shoulder_position("left")))
        d_r = float(np.linalg.norm(target_world_m - self.shoulder_position("right")))
        return "left" if d_l < d_r else "right"

    def evaluate_wrist_target(
        self,
        wrist_target_world_m: np.ndarray,
        *,
        arm: str = "right",
    ) -> ReachabilityReport:
        p = np.asarray(wrist_target_world_m, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p)):
            return ReachabilityReport(False, arm, float("inf"), -1.0, -1.0, "non_finite_target")

        sh = self.shoulder_position(arm)
        dist = float(np.linalg.norm(p - sh))
        min_r = self.workspace.min_reach_from_shoulder_m
        max_r = self.workspace.max_reach_from_shoulder_m
        margin = max_r - dist

        table_top = self.workspace.table_center_world_m[2]
        table_clr = float(p[2] - table_top)

        if dist < min_r:
            return ReachabilityReport(False, arm, dist, margin, table_clr, f"target_too_close_to_shoulder:{dist:.3f}m")
        if dist > max_r:
            return ReachabilityReport(False, arm, dist, margin, table_clr, f"target_beyond_arm_reach:{dist:.3f}m>{max_r:.3f}m")
        if float(p[0]) < 0.08:
            return ReachabilityReport(False, arm, dist, margin, table_clr, f"target_behind_torso_x:{float(p[0]):.3f}m")
        if table_clr < 0.025 and float(p[0]) > 0.20:
            return ReachabilityReport(False, arm, dist, margin, table_clr, f"target_too_close_or_below_tabletop:{table_clr:.3f}m")

        return ReachabilityReport(True, arm, dist, margin, table_clr, "reachable")
