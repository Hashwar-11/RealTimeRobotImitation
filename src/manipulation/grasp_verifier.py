"""Honest simulated grasp & lift verification (never equates finger closing with grasp success)."""

from __future__ import annotations

from manipulation.grasp_types import GraspVerificationResult
from simulation.contact_monitor import ContactMonitor
from simulation.object_manager import SimulatedObjectManager


class GraspVerifier:
    """Verifies contact establishment and object retention via MuJoCo physics telemetry."""

    def __init__(
        self,
        contact_monitor: ContactMonitor,
        object_manager: SimulatedObjectManager,
    ) -> None:
        self.contact_monitor = contact_monitor
        self.object_manager = object_manager

    def verify_contact_grasp(
        self,
        *,
        arm: str,
        object_name: str,
    ) -> GraspVerificationResult:
        cs = self.contact_monitor.read_summary(target_object=object_name)
        st = self.object_manager.get_state(object_name)
        if arm == "left":
            cnt = cs.left_hand_object_contacts
            force_n = cs.left_object_force_n
            both = bool(cs.left_thumb_object_contact and cs.left_finger_object_contact)
        else:
            cnt = cs.right_hand_object_contacts
            force_n = cs.right_object_force_n
            both = bool(cs.right_thumb_object_contact and cs.right_finger_object_contact)

        contact_ok = bool(cnt >= 2 and force_n >= 0.5)
        ok = bool(contact_ok and not st.dropped_below_table)
        reason = (
            f"verified_simulated_contacts={cnt}_force={force_n:.1f}N_thumb_and_finger={both}"
            if ok
            else f"grasp_verification_failed:contacts={cnt},force={force_n:.2f}N,dropped={st.dropped_below_table}"
        )
        return GraspVerificationResult(
            success=ok,
            contact_detected=contact_ok,
            thumb_and_finger_contact=both,
            contact_count=cnt,
            normal_force_n=force_n,
            lift_height_m=st.lift_above_initial_m,
            dropped=st.dropped_below_table,
            verification_source="mujoco_simulated_contact",
            has_physical_tactile_sensors=False,
            reason=reason,
        )

    def verify_lift(
        self,
        *,
        arm: str,
        object_name: str,
        min_lift_m: float = 0.06,
    ) -> GraspVerificationResult:
        res = self.verify_contact_grasp(arm=arm, object_name=object_name)
        lift_ok = bool(
            res.contact_detected
            and not res.dropped
            and res.lift_height_m >= float(min_lift_m)
        )
        reason = (
            f"verified_lift={res.lift_height_m:.3f}m_contacts={res.contact_count}"
            if lift_ok
            else f"lift_failed:lift={res.lift_height_m:.3f}m,contacts={res.contact_count},dropped={res.dropped}"
        )
        return GraspVerificationResult(
            success=lift_ok,
            contact_detected=res.contact_detected,
            thumb_and_finger_contact=res.thumb_and_finger_contact,
            contact_count=res.contact_count,
            normal_force_n=res.normal_force_n,
            lift_height_m=res.lift_height_m,
            dropped=res.dropped,
            verification_source="mujoco_simulated_contact",
            has_physical_tactile_sensors=False,
            reason=reason,
        )
