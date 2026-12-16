"""Reachability facade checking both Cartesian workspace limits and IK convergence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from motion_planning.inverse_kinematics import ArmIKSolver, IKResult
from motion_planning.target_generator import ReachTarget
from motion_planning.workspace_analyzer import ReachabilityReport, WorkspaceAnalyzer


@dataclass(frozen=True)
class FullReachabilityCheck:
    """Combined Cartesian workspace + inverse-kinematics feasibility verdict."""

    feasible: bool
    arm: str
    workspace_report: ReachabilityReport
    ik_result: IKResult | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": bool(self.feasible),
            "arm": self.arm,
            "workspace_report": self.workspace_report.to_dict(),
            "ik_result": self.ik_result.to_dict() if self.ik_result is not None else None,
            "reason": self.reason,
        }


class ReachabilityChecker:
    """Validates whether a ReachTarget is reachable in workspace AND converges in IK."""

    def __init__(self, workspace_analyzer: WorkspaceAnalyzer, ik_solver: ArmIKSolver) -> None:
        self.workspace_analyzer = workspace_analyzer
        self.ik_solver = ik_solver

    def check_target(
        self,
        target: ReachTarget,
        q_seed: np.ndarray,
        *,
        wrist_point: str = "grasp",  # "grasp" | "pre_grasp" | "lift"
        ori_weight: float = 0.25,
    ) -> FullReachabilityCheck:
        p = (
            target.pre_grasp_wrist_world_m
            if wrist_point == "pre_grasp"
            else target.lift_wrist_world_m
            if wrist_point == "lift"
            else target.grasp_wrist_world_m
        )
        ws = self.workspace_analyzer.evaluate_wrist_target(p, arm=target.arm)
        if not ws.reachable:
            return FullReachabilityCheck(
                feasible=False,
                arm=target.arm,
                workspace_report=ws,
                ik_result=None,
                reason=ws.reason,
            )

        ik = self.ik_solver.solve_wrist_pose(
            arm=target.arm,
            target_pos_world_m=p,
            target_rot_world=target.target_wrist_rot_world,
            q_seed=q_seed,
            ori_weight=ori_weight,
        )
        if not ik.success:
            return FullReachabilityCheck(
                feasible=False,
                arm=target.arm,
                workspace_report=ws,
                ik_result=ik,
                reason=ik.reason,
            )
        return FullReachabilityCheck(
            feasible=True,
            arm=target.arm,
            workspace_report=ws,
            ik_result=ik,
            reason="reachable_and_ik_converged",
        )
