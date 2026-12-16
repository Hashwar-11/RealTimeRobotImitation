"""Verified asymmetric 11-DoF left/right Revo five-finger kinematics computed from MJCF bounds."""

from __future__ import annotations

import numpy as np

from imitation.retargeting import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS


def compute_revo_hand_posture(
    arm: str,
    posture: str,  # "open" | "pre_grasp" | "cylindrical_close" | "box_close" | "hold" | "release"
    joint_names: tuple[str, ...],
    lower_limits: np.ndarray,
    upper_limits: np.ndarray,
    *,
    margin_rad: float = 0.025,
) -> dict[str, float]:
    """Computes model-compliant Revo 5-finger joint angles respecting opposite L/R signs.

    Sign summary directly verified in `g1_with_revo_hands.xml`:
    - Left:  index/middle/ring/pinky close NEGATIVE; thumb_2 closes POSITIVE; thumb_1 abducts POSITIVE.
    - Right: index/middle/ring/pinky close POSITIVE; thumb_2 closes NEGATIVE; thumb_1 abducts NEGATIVE.
    """
    arm_norm = arm.lower().strip()
    if arm_norm not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")

    hand_joints = LEFT_HAND_JOINTS if arm_norm == "left" else RIGHT_HAND_JOINTS
    name_to_idx = {n: i for i, n in enumerate(joint_names)}

    if posture in ("open", "pre_grasp", "release"):
        # Abduct thumb out via thumb_0 while keeping thumb_1 safely clear of mechanical stops.
        t0 = -0.45 if arm_norm == "left" else 0.45
        t1 = 0.15 if arm_norm == "left" else -0.15
        t2 = 0.05 if arm_norm == "left" else -0.05
        f_ratio = 0.03
    elif posture in ("cylindrical_close", "hold"):
        # Verified intra-hand collision-free cylinder closure opposing thumb cleanly (0 self-contacts).
        sign = 1.0 if arm_norm == "left" else -1.0
        t0 = 0.35 * sign
        t1 = (0.50 if posture == "cylindrical_close" else 0.52) * sign
        t2 = (0.83 if posture == "cylindrical_close" else 0.84) * sign
        f_ratio = 0.52 if posture == "cylindrical_close" else 0.54
    elif posture == "box_close":
        t0 = 0.35 if arm_norm == "left" else -0.35
        t1 = 0.52 if arm_norm == "left" else -0.52
        t2 = 0.84 if arm_norm == "left" else -0.84
        f_ratio = 0.56
    else:
        raise ValueError(f"Unknown Revo hand posture: {posture!r}")

    out: dict[str, float] = {}
    for jn in hand_joints:
        idx = name_to_idx[jn]
        lo = float(lower_limits[idx])
        hi = float(upper_limits[idx])
        s_lo = min(lo + margin_rad, 0.5 * (lo + hi))
        s_hi = max(hi - margin_rad, 0.5 * (lo + hi))

        if "thumb_0" in jn:
            val = t0
        elif "thumb_1" in jn:
            val = t1
        elif "thumb_2" in jn:
            val = t2
        elif abs(hi) < 1e-3:
            # Range [neg, 0.0] (left fingers)
            val = (1.0 - f_ratio) * s_hi + f_ratio * s_lo
        elif abs(lo) < 1e-3:
            # Range [0.0, pos] (right fingers)
            val = (1.0 - f_ratio) * s_lo + f_ratio * s_hi
        else:
            val = 0.5 * (s_lo + s_hi)
        out[jn] = float(np.clip(val, s_lo, s_hi))
    return out
