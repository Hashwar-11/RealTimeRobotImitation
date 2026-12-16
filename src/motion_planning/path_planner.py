"""Collision-aware joint-space path planner (direct check + lifted/abduct via + RRT-Connect)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from motion_planning.collision_checker import MotionCollisionChecker


@dataclass(frozen=True)
class PlannedPathResult:
    """Joint-space path planning outcome and obstacle/self-collision verification."""

    success: bool
    waypoints_q: list[np.ndarray]
    planner_strategy: str
    reason: str


class CollisionAwarePathPlanner:
    """Plans collision-free piecewise-linear paths between verified start & goal configurations."""

    def __init__(
        self,
        collision_checker: MotionCollisionChecker,
        *,
        seed: int = 7,
    ) -> None:
        self.collision_checker = collision_checker
        self._rng = np.random.default_rng(seed)

    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        *,
        active_indices: list[int] | None = None,
        allowed_object_names: set[str] | None = None,
        carried_object: tuple[str, str, np.ndarray, np.ndarray] | None = None,
        allow_carried_table_contact: bool = False,
    ) -> PlannedPathResult:
        start_c = self.collision_checker.check_configuration(
            q_start,
            allowed_object_names=allowed_object_names,
            carried_object=carried_object,
            allow_carried_table_contact=allow_carried_table_contact,
        )
        if not start_c.collision_free or not start_c.joint_limit_ok:
            return PlannedPathResult(False, [], "failed_start", f"start_infeasible:{start_c.reason}")

        goal_c = self.collision_checker.check_configuration(
            q_goal,
            allowed_object_names=allowed_object_names,
            carried_object=carried_object,
            allow_carried_table_contact=allow_carried_table_contact,
        )
        if not goal_c.collision_free or not goal_c.joint_limit_ok:
            return PlannedPathResult(False, [], "failed_goal", f"goal_infeasible:{goal_c.reason}")

        # Strategy 1: Direct segment check
        direct = self.collision_checker.check_segment(
            q_start,
            q_goal,
            num_samples=18,
            allowed_object_names=allowed_object_names,
            carried_object=carried_object,
            allow_carried_table_contact=allow_carried_table_contact,
        )
        if direct.collision_free:
            return PlannedPathResult(True, [q_start.copy(), q_goal.copy()], "direct", "ok")

        # Identify moving arm(s) so via-points only clear the arm actually in motion.
        left_active = bool(np.max(np.abs(q_goal[3:10] - q_start[3:10])) > 0.05)
        right_active = bool(np.max(np.abs(q_goal[21:28] - q_start[21:28])) > 0.05)
        arm_specs: list[tuple[float, int, int, int]] = []
        if left_active:
            arm_specs.append((1.0, 3, 4, 6))
        if right_active:
            arm_specs.append((-1.0, 21, 22, 24))
        if not arm_specs:
            arm_specs = [(1.0, 3, 4, 6), (-1.0, 21, 22, 24)]

        # Strategy 2a: Symmetric abduct-clear (elbow kept tucked) -> high-side approach above goal
        for sign, sh_p_idx, sh_r_idx, elb_idx in arm_specs:
            if float(abs(q_goal[sh_p_idx] - q_start[sh_p_idx])) < 0.12 and float(abs(q_goal[sh_r_idx] - q_start[sh_r_idx])) < 0.12:
                continue
            for roll_mag in (0.76, 0.95):
                q_abd = q_start.copy()
                q_abd[sh_r_idx] = float(
                    np.clip(
                        sign * roll_mag,
                        self.collision_checker.lower[sh_r_idx] + 0.02,
                        self.collision_checker.upper[sh_r_idx] - 0.02,
                    )
                )
                q_lift = q_abd.copy()
                q_lift[sh_p_idx] = -0.95
                q_lift[elb_idx] = float(
                    np.clip(
                        max(float(q_start[elb_idx]), 1.15),
                        self.collision_checker.lower[elb_idx] + 0.02,
                        self.collision_checker.upper[elb_idx] - 0.02,
                    )
                )
                q_g_above = q_goal.copy()
                q_g_above[sh_p_idx] = max(
                    float(self.collision_checker.lower[sh_p_idx]) + 0.04,
                    min(float(q_goal[sh_p_idx]) - 0.42, -0.68),
                )
                q_g_above[sh_r_idx] = float(
                    np.clip(
                        sign * max(abs(float(q_goal[sh_r_idx])), 0.62),
                        self.collision_checker.lower[sh_r_idx] + 0.02,
                        self.collision_checker.upper[sh_r_idx] - 0.02,
                    )
                )
                q_above_plain = q_goal.copy()
                q_above_plain[sh_p_idx] = max(
                    float(self.collision_checker.lower[sh_p_idx]) + 0.04,
                    min(float(q_goal[sh_p_idx]) - 0.35, -0.78),
                )

                candidate_paths = [
                    [q_start.copy(), q_abd, q_lift, q_g_above, q_goal.copy()],
                    [q_start.copy(), q_lift, q_g_above, q_goal.copy()],
                    [q_start.copy(), q_abd, q_g_above, q_goal.copy()],
                    [q_start.copy(), q_abd, q_lift, q_above_plain, q_goal.copy()],
                    [q_start.copy(), q_abd, q_lift, q_goal.copy()],
                ]
                for c_path in candidate_paths:
                    res = self.collision_checker.check_path(
                        c_path,
                        allowed_object_names=allowed_object_names,
                        carried_object=carried_object,
                        allow_carried_table_contact=allow_carried_table_contact,
                    )
                    if res.collision_free:
                        return PlannedPathResult(True, c_path, "abduct_elevated_via", "ok")

        # Strategy 2b: High-arc tabletop obstacle clearance (lift start -> translate high -> clear descend)
        for sign, sh_p_idx, sh_r_idx, _elb_idx in arm_specs:
            for lift_delta in (-0.30, -0.48, -0.65):
                q_hi_1 = q_start.copy()
                q_hi_1[sh_p_idx] = max(float(self.collision_checker.lower[sh_p_idx]) + 0.04, float(q_start[sh_p_idx]) + lift_delta)
                q_hi_2 = q_goal.copy()
                q_hi_2[sh_p_idx] = max(float(self.collision_checker.lower[sh_p_idx]) + 0.04, float(q_goal[sh_p_idx]) + lift_delta)
                q_hi_2_abd = q_hi_2.copy()
                q_hi_2_abd[sh_r_idx] = float(
                    np.clip(
                        sign * max(abs(float(q_goal[sh_r_idx])), 0.58),
                        self.collision_checker.lower[sh_r_idx] + 0.02,
                        self.collision_checker.upper[sh_r_idx] - 0.02,
                    )
                )
                for arc_path in (
                    [q_start.copy(), q_hi_1, q_hi_2, q_goal.copy()],
                    [q_start.copy(), q_hi_1, q_hi_2_abd, q_goal.copy()],
                ):
                    if self.collision_checker.check_path(
                        arc_path,
                        allowed_object_names=allowed_object_names,
                        carried_object=carried_object,
                        allow_carried_table_contact=allow_carried_table_contact,
                    ).collision_free:
                        return PlannedPathResult(True, arc_path, "elevated_arc_via", "ok")

        # Strategy 2c: Midpoint pitch elevation for minor tabletop hops
        q_mid = 0.5 * (q_start + q_goal)
        for pitch_delta in (-0.35, -0.55):
            q_via = q_mid.copy()
            for _sign, sh_p_idx, _sh_r_idx, _elb_idx in arm_specs:
                q_via[sh_p_idx] = max(
                    float(self.collision_checker.lower[sh_p_idx]) + 0.05,
                    float(q_via[sh_p_idx] + pitch_delta),
                )
            if self.collision_checker.check_path(
                [q_start.copy(), q_via, q_goal.copy()],
                allowed_object_names=allowed_object_names,
                carried_object=carried_object,
                allow_carried_table_contact=allow_carried_table_contact,
            ).collision_free:
                return PlannedPathResult(True, [q_start.copy(), q_via, q_goal.copy()], "elevated_via", "ok")

        # Strategy 3: Lightweight active-joint RRT-Connect fallback
        if active_indices is not None:
            sub_idx = list(active_indices)
        else:
            sub_idx = []
            if left_active:
                sub_idx.extend([3, 4, 5, 6])
            if right_active:
                sub_idx.extend([21, 22, 23, 24])
            if not sub_idx:
                sub_idx = [3, 4, 5, 6, 21, 22, 23, 24]
            if float(abs(q_goal[0] - q_start[0])) > 0.02:
                sub_idx.append(0)
            if float(abs(q_goal[2] - q_start[2])) > 0.02:
                sub_idx.append(2)
        lo_s = self.collision_checker.lower[sub_idx]
        hi_s = self.collision_checker.upper[sub_idx]
        nodes: list[tuple[np.ndarray, int]] = [(q_start.copy(), -1)]

        for _ in range(120):
            target = q_goal.copy() if self._rng.random() < 0.25 else q_mid.copy()
            if target is q_mid:
                target[sub_idx] = self._rng.uniform(lo_s, hi_s)
            dists = [float(np.linalg.norm(n[sub_idx] - target[sub_idx])) for n, _ in nodes]
            near_i = int(np.argmin(dists))
            q_near = nodes[near_i][0]
            diff = target[sub_idx] - q_near[sub_idx]
            d = float(np.linalg.norm(diff))
            step_q = q_near.copy()
            if d > 1e-4:
                step_q[sub_idx] += (diff / d) * min(d, 0.35)
            seg_ok = self.collision_checker.check_segment(
                q_near,
                step_q,
                num_samples=8,
                allowed_object_names=allowed_object_names,
                carried_object=carried_object,
                allow_carried_table_contact=allow_carried_table_contact,
            )
            if not seg_ok.collision_free:
                continue
            new_i = len(nodes)
            nodes.append((step_q, near_i))
            conn_ok = self.collision_checker.check_segment(
                step_q,
                q_goal,
                num_samples=12,
                allowed_object_names=allowed_object_names,
                carried_object=carried_object,
                allow_carried_table_contact=allow_carried_table_contact,
            )
            if conn_ok.collision_free:
                chain: list[np.ndarray] = []
                cur = new_i
                while cur >= 0:
                    chain.append(nodes[cur][0].copy())
                    cur = nodes[cur][1]
                chain.reverse()
                chain.append(q_goal.copy())
                return PlannedPathResult(True, chain, "rrt_connect", "ok")

        return PlannedPathResult(
            False,
            [],
            "failed_no_collision_free_path",
            f"collision_blocked:{direct.reason}",
        )
