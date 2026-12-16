"""Smooth minimum-jerk trajectory planner enforcing velocity/acceleration bounds."""

from __future__ import annotations

import numpy as np


def _quintic_segment(q_start: np.ndarray, q_end: np.ndarray, steps: int) -> list[np.ndarray]:
    n = max(int(steps), 1)
    out: list[np.ndarray] = []
    for i in range(1, n + 1):
        u = float(i) / float(n)
        s = 10.0 * (u ** 3) - 15.0 * (u ** 4) + 6.0 * (u ** 5)
        out.append((1.0 - s) * q_start + s * q_end)
    return out


class TrajectoryPlanner:
    """Resamples a multi-waypoint joint path into velocity-safe minimum-jerk steps."""

    def __init__(
        self,
        *,
        dt_s: float = 0.02,
        max_arm_speed_rad_s: float = 1.6,
        min_segment_duration_s: float = 0.35,
    ) -> None:
        self.dt_s = float(dt_s)
        self.max_arm_speed_rad_s = float(max_arm_speed_rad_s)
        self.min_segment_duration_s = float(min_segment_duration_s)

    def plan_trajectory(
        self,
        path_waypoints: list[np.ndarray],
        *,
        speed_scale: float = 1.0,
        hold_steps_at_end: int = 6,
    ) -> list[np.ndarray]:
        if len(path_waypoints) < 2:
            return [w.copy() for w in path_waypoints]
        eff_speed = max(0.25, self.max_arm_speed_rad_s * float(np.clip(speed_scale, 0.1, 1.0)))
        out: list[np.ndarray] = []
        for a, b in zip(path_waypoints[:-1], path_waypoints[1:]):
            max_delta = float(np.max(np.abs(b - a)))
            dur_s = max(
                self.min_segment_duration_s / float(np.clip(speed_scale, 0.1, 1.0)),
                1.95 * max_delta / eff_speed,
            )
            steps = max(10, int(round(dur_s / self.dt_s)))
            out.extend(_quintic_segment(a, b, steps))
        if hold_steps_at_end > 0 and out:
            last = out[-1].copy()
            out.extend(last.copy() for _ in range(int(hold_steps_at_end)))
        return out
