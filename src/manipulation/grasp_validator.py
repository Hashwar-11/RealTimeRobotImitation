"""Grasp feasibility validator checking workspace reach, IK convergence, collision safety & quality."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from manipulation.grasp_types import GraspCandidate
from motion_planning.collision_checker import MotionCollisionChecker
from motion_planning.inverse_kinematics import ArmIKSolver
from motion_planning.workspace_analyzer import WorkspaceAnalyzer


@dataclass(frozen=True)
class CandidateEvaluation:
    """Full feasibility & quality metrics for a single evaluated grasp candidate."""

    feasible: bool
    q_pre: np.ndarray | None
    q_grasp: np.ndarray | None
    q_close: np.ndarray | None
    q_lift: np.ndarray | None
    composite_score: float
    mean_ik_pos_err_m: float
    min_sigma_min: float
    table_clearance_m: float
    reason: str


class GraspValidator:
    """Validates candidate grasp poses against actual robot limits, IK, and tabletop collisions."""

    def __init__(
        self,
        workspace: WorkspaceAnalyzer,
        ik_solver: ArmIKSolver,
        collision_checker: MotionCollisionChecker,
        joint_names: tuple[str, ...],
    ) -> None:
        self.workspace = workspace
        self.ik_solver = ik_solver
        self.collision_checker = collision_checker
        self._name_to_idx = {n: i for i, n in enumerate(joint_names)}

    def _apply_hand(self, q_base: np.ndarray, hand_joints: dict[str, float]) -> np.ndarray:
        q = q_base.copy()
        for jn, v in hand_joints.items():
            q[self._name_to_idx[jn]] = v
        return q

    def evaluate_candidate(
        self,
        candidate: GraspCandidate,
        q_seed: np.ndarray,
        *,
        target_object_name: str,
    ) -> CandidateEvaluation:
        pre_p = np.asarray(candidate.pre_grasp_wrist_world_m, dtype=np.float64)
        grasp_p = np.asarray(candidate.grasp_wrist_world_m, dtype=np.float64)
        lift_p = np.asarray(candidate.lift_wrist_world_m, dtype=np.float64)
        rot = np.asarray(candidate.wrist_rot_world, dtype=np.float64)

        min_clr = float("inf")
        for label, wp in (("pre_grasp", pre_p), ("grasp", grasp_p), ("lift", lift_p)):
            ws = self.workspace.evaluate_wrist_target(wp, arm=candidate.arm)
            min_clr = min(min_clr, float(ws.table_clearance_m))
            if not ws.reachable:
                return CandidateEvaluation(False, None, None, None, None, -1e6, float("inf"), 0.0, min_clr, f"{label}_{ws.reason}")

        ik_pre = self.ik_solver.solve_wrist_pose(
            arm=candidate.arm,
            target_pos_world_m=pre_p,
            target_rot_world=rot,
            q_seed=q_seed,
        )
        if not ik_pre.success:
            return CandidateEvaluation(False, None, None, None, None, -1e6, ik_pre.pos_error_m, ik_pre.sigma_min, min_clr, f"pre_grasp_{ik_pre.reason}")
        q_pre = self._apply_hand(ik_pre.q_solution, candidate.open_hand_joints)
        c_pre = self.collision_checker.check_configuration(q_pre)
        if not c_pre.collision_free:
            return CandidateEvaluation(False, None, None, None, None, -1e6, ik_pre.pos_error_m, ik_pre.sigma_min, min_clr, f"pre_grasp_collision:{c_pre.reason}")

        ik_grasp = self.ik_solver.solve_wrist_pose(
            arm=candidate.arm,
            target_pos_world_m=grasp_p,
            target_rot_world=rot,
            q_seed=q_pre,
        )
        if not ik_grasp.success:
            return CandidateEvaluation(False, None, None, None, None, -1e6, ik_grasp.pos_error_m, ik_grasp.sigma_min, min_clr, f"grasp_{ik_grasp.reason}")
        q_grasp = self._apply_hand(ik_grasp.q_solution, candidate.open_hand_joints)
        c_grasp = self.collision_checker.check_configuration(
            q_grasp,
            allowed_object_names={target_object_name},
        )
        if not c_grasp.collision_free:
            return CandidateEvaluation(False, None, None, None, None, -1e6, ik_grasp.pos_error_m, ik_grasp.sigma_min, min_clr, f"grasp_collision:{c_grasp.reason}")

        # Verify direct pre_grasp -> grasp approach segment is clear of tabletop & non-target obstacles.
        seg_app = self.collision_checker.check_segment(
            q_pre,
            q_grasp,
            num_samples=8,
            allowed_object_names={target_object_name},
        )
        if not seg_app.collision_free:
            return CandidateEvaluation(False, None, None, None, None, -1e6, ik_grasp.pos_error_m, ik_grasp.sigma_min, min_clr, f"approach_collision:{seg_app.reason}")

        q_close = self._apply_hand(q_grasp, candidate.close_hand_joints)

        ik_lift = self.ik_solver.solve_wrist_pose(
            arm=candidate.arm,
            target_pos_world_m=lift_p,
            target_rot_world=rot,
            q_seed=q_close,
        )
        if not ik_lift.success:
            return CandidateEvaluation(False, None, None, None, None, -1e6, ik_lift.pos_error_m, ik_lift.sigma_min, min_clr, f"lift_{ik_lift.reason}")
        q_lift = self._apply_hand(ik_lift.q_solution, candidate.close_hand_joints)

        mean_err = float((ik_pre.pos_error_m + ik_grasp.pos_error_m + ik_lift.pos_error_m) / 3.0)
        min_sigma = float(min(ik_pre.sigma_min, ik_grasp.sigma_min, ik_lift.sigma_min))
        composite = (
            float(candidate.score)
            - 10.0 * mean_err
            + 2.0 * min(min_sigma, 0.15)
            + 0.4 * min(max(min_clr, 0.0), 0.15)
        )
        return CandidateEvaluation(
            feasible=True,
            q_pre=q_pre,
            q_grasp=q_grasp,
            q_close=q_close,
            q_lift=q_lift,
            composite_score=float(composite),
            mean_ik_pos_err_m=mean_err,
            min_sigma_min=min_sigma,
            table_clearance_m=min_clr,
            reason="feasible",
        )

    def validate_candidate(
        self,
        candidate: GraspCandidate,
        q_seed: np.ndarray,
        *,
        target_object_name: str,
    ) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, str]:
        ev = self.evaluate_candidate(candidate, q_seed, target_object_name=target_object_name)
        return ev.feasible, ev.q_pre, ev.q_grasp, ev.q_close, ev.q_lift, ev.reason
