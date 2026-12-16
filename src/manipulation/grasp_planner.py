"""High-level multi-orientation Revo 5-finger GraspPlanner scoring all feasible candidates."""

from __future__ import annotations

import numpy as np

from manipulation.grasp_candidates import GraspCandidateGenerator
from manipulation.grasp_types import GraspCandidate, GraspPlan
from manipulation.grasp_validator import CandidateEvaluation, GraspValidator
from manipulation.object_geometry import estimate_object_geometry
from motion_planning.collision_checker import MotionCollisionChecker
from motion_planning.inverse_kinematics import ArmIKSolver
from motion_planning.workspace_analyzer import WorkspaceAnalyzer
from spatial.spatial_types import LocalizedObject


class GraspPlanner:
    """Generates, evaluates, and ranks Revo five-finger grasps across orientations & arms."""

    def __init__(
        self,
        workspace: WorkspaceAnalyzer,
        ik_solver: ArmIKSolver,
        collision_checker: MotionCollisionChecker,
        joint_names: tuple[str, ...],
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
    ) -> None:
        self.workspace = workspace
        self.joint_names = tuple(joint_names)
        self.lower_limits = np.asarray(lower_limits, dtype=np.float64)
        self.upper_limits = np.asarray(upper_limits, dtype=np.float64)
        self.generator = GraspCandidateGenerator()
        self.validator = GraspValidator(workspace, ik_solver, collision_checker, self.joint_names)

    def plan_grasp(
        self,
        obj: LocalizedObject,
        q_seed: np.ndarray,
        *,
        object_name: str,
        requested_arm: str = "auto",
    ) -> GraspPlan:
        geom = estimate_object_geometry(obj)
        primary_arm = self.workspace.choose_arm(obj.world_vector(), requested_arm=requested_arm)
        arms_to_try = [primary_arm]
        if requested_arm.lower().strip() == "auto":
            secondary = "left" if primary_arm == "right" else "right"
            # Near workspace midline or fallback if primary fails, also evaluate secondary arm.
            arms_to_try.append(secondary)

        best_pair: tuple[GraspCandidate, CandidateEvaluation] | None = None
        rejected: list[str] = []
        last_gen_reason = "no_feasible_grasp_candidate"

        for arm_idx, arm in enumerate(arms_to_try):
            sh_pos = tuple(float(v) for v in self.workspace.shoulder_position(arm))
            cands, gen_reason = self.generator.generate(
                geom,
                self.joint_names,
                self.lower_limits,
                self.upper_limits,
                arm=arm,
                shoulder_pos_world_m=sh_pos,
            )
            if not cands:
                last_gen_reason = gen_reason
                continue

            arm_feasible: list[tuple[GraspCandidate, CandidateEvaluation]] = []
            for cand in sorted(cands, key=lambda c: c.score, reverse=True):
                ev = self.validator.evaluate_candidate(
                    cand,
                    q_seed,
                    target_object_name=object_name,
                )
                if ev.feasible:
                    arm_feasible.append((cand, ev))
                else:
                    rejected.append(f"cand_{arm}_{cand.candidate_id}:{ev.reason}")

            if arm_feasible:
                # Pick highest composite quality candidate for this arm.
                cand_best, ev_best = max(arm_feasible, key=lambda pair: pair[1].composite_score)
                # Prefer primary arm unless secondary is tried only when primary failed or clearly near midline.
                if arm_idx == 0 or best_pair is None or abs(float(obj.position_world_m[1])) < 0.05:
                    if best_pair is None or ev_best.composite_score > best_pair[1].composite_score + 0.04:
                        best_pair = (cand_best, ev_best)
                if arm_idx == 0 and abs(float(obj.position_world_m[1])) >= 0.06:
                    # Clear lateral side already has a strong feasible grasp on primary arm.
                    break

        if best_pair is not None:
            sel_cand, sel_ev = best_pair
            return GraspPlan(
                feasible=True,
                object_name=object_name,
                geometry=geom,
                selected_candidate=sel_cand,
                q_pre_grasp=sel_ev.q_pre,
                q_grasp=sel_ev.q_grasp,
                q_close=sel_ev.q_close,
                q_lift=sel_ev.q_lift,
                rejected_candidates=rejected,
                reason="valid_revo_grasp_plan",
            )

        return GraspPlan(
            feasible=False,
            object_name=object_name,
            geometry=geom,
            rejected_candidates=rejected,
            reason=";".join(rejected[:6]) if rejected else last_gen_reason,
        )
