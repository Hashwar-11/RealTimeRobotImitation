"""Joint-limit, self-collision, carried-object, and environment collision checker on MuJoCo MjData."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import mujoco
import numpy as np


@dataclass(frozen=True)
class CollisionCheckResult:
    """Explicit collision & joint-limit verdict for a configuration, carried object, or path."""

    collision_free: bool
    joint_limit_ok: bool
    self_collision: bool
    environment_collision: bool
    carried_object_collision: bool = False
    contact_details: tuple[str, ...] = ()
    reason: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rotmat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Converts a 3x3 SO(3) rotation matrix to MuJoCo quaternion `(w, x, y, z)`."""
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(rot, dtype=np.float64).reshape(9))
    return quat


class MotionCollisionChecker:
    """Checks candidate configurations against MJCF bounds, self-collision, table/obstacles & carried objects."""

    def __init__(
        self,
        model: mujoco.MjModel,
        base_qpos: np.ndarray,
        qpos_indices: np.ndarray,
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        object_qpos_snapshot: np.ndarray | None = None,
        *,
        limit_margin_rad: float = 0.015,
    ) -> None:
        self.model = model
        self._data = mujoco.MjData(model)
        base_arr = np.asarray(base_qpos, dtype=np.float64)
        self._base_qpos = np.zeros(model.nq, dtype=np.float64)
        self._base_qpos[: min(len(base_arr), model.nq)] = base_arr[: min(len(base_arr), model.nq)]
        self._obj_qpos_snapshot = (
            np.asarray(object_qpos_snapshot, dtype=np.float64).copy()
            if object_qpos_snapshot is not None
            else None
        )
        self.qpos_indices = np.asarray(qpos_indices, dtype=int)
        self.lower = np.asarray(lower_limits, dtype=np.float64) + float(limit_margin_rad)
        self.upper = np.asarray(upper_limits, dtype=np.float64) - float(limit_margin_rad)
        invalid = self.lower > self.upper
        self.lower[invalid] = lower_limits[invalid]
        self.upper[invalid] = upper_limits[invalid]

        self._arm_bodies: set[int] = set()
        self._torso_and_lower_bodies: set[int] = set()
        self._env_bodies: dict[int, str] = {}
        self._object_bodies: dict[int, str] = {}
        self._object_name_to_bid: dict[str, int] = {}
        self._object_qpos_adr: dict[str, int] = {}

        # Auto-discover every free-joint manipulable body in the compiled scene.
        free_body_ids: set[int] = set()
        for jid in range(model.njnt):
            if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                bid = int(model.jnt_bodyid[jid])
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                if bname and bname != "pelvis":
                    free_body_ids.add(bid)
                    self._object_bodies[bid] = bname
                    self._object_name_to_bid[bname] = bid
                    self._object_qpos_adr[bname] = int(model.jnt_qposadr[jid])

        for bid in range(1, model.nbody):
            if bid in free_body_ids:
                continue
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname in ("work_table", "chair_prop"):
                self._env_bodies[bid] = bname
            elif any(t in bname for t in ("shoulder", "elbow", "wrist", "hand")):
                self._arm_bodies.add(bid)
            elif bname in ("pelvis", "torso_link", "waist_yaw_link", "waist_roll_link") or any(
                t in bname for t in ("hip", "knee", "ankle", "foot", "leg")
            ):
                self._torso_and_lower_bodies.add(bid)

        self._wrist_body_id = {
            "left": int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")),
            "right": int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")),
        }

    def sync_scene_qpos(self, current_full_qpos: np.ndarray) -> None:
        """Updates non-robot free-body object positions for obstacle checking."""
        self._obj_qpos_snapshot = np.asarray(current_full_qpos, dtype=np.float64).copy()

    def compute_carried_attachment(
        self,
        *,
        object_name: str,
        arm: str,
        current_full_qpos: np.ndarray,
    ) -> tuple[str, str, np.ndarray, np.ndarray] | None:
        """Captures current relative `(pos_in_wrist, rot_in_wrist)` of a held object."""
        if object_name not in self._object_qpos_adr or arm not in self._wrist_body_id:
            return None
        self._data.qpos[:] = np.asarray(current_full_qpos, dtype=np.float64)
        mujoco.mj_kinematics(self.model, self._data)
        wbid = self._wrist_body_id[arm]
        obid = self._object_name_to_bid[object_name]
        w_pos = self._data.xpos[wbid].copy()
        w_rot = self._data.xmat[wbid].reshape(3, 3).copy()
        o_pos = self._data.xpos[obid].copy()
        o_rot = self._data.xmat[obid].reshape(3, 3).copy()
        rel_p = w_rot.T @ (o_pos - w_pos)
        rel_r = w_rot.T @ o_rot
        return (object_name, arm, rel_p, rel_r)

    def check_object_placement_free(
        self,
        object_name: str,
        target_pos_world_m: tuple[float, float, float] | np.ndarray,
        target_quat_wxyz: tuple[float, float, float, float] | None = None,
        *,
        clearance_thresh_m: float = 0.015,
    ) -> CollisionCheckResult:
        """Checks whether placing `object_name` at `target_pos_world_m` collides with or crowds other objects."""
        if object_name not in self._object_qpos_adr:
            return CollisionCheckResult(False, True, False, True, True, (f"unknown_object:{object_name}",), f"unknown_object:{object_name}")

        if self._obj_qpos_snapshot is not None and len(self._obj_qpos_snapshot) == self.model.nq:
            self._data.qpos[:] = self._obj_qpos_snapshot
        else:
            self._data.qpos[:] = self._base_qpos
        qa = self._object_qpos_adr[object_name]
        self._data.qpos[qa : qa + 3] = np.asarray(target_pos_world_m, dtype=np.float64).reshape(3)
        if target_quat_wxyz is not None:
            self._data.qpos[qa + 3 : qa + 7] = np.asarray(target_quat_wxyz, dtype=np.float64).reshape(4)
        mujoco.mj_kinematics(self.model, self._data)
        mujoco.mj_comPos(self.model, self._data)
        mujoco.mj_collision(self.model, self._data)

        obj_bid = self._object_name_to_bid[object_name]
        details: list[str] = []
        # Check MuJoCo geom collisions against other objects / robot / chair
        for ci in range(int(self._data.ncon)):
            con = self._data.contact[ci]
            if con.dist >= float(clearance_thresh_m):
                continue
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if obj_bid not in (b1, b2):
                continue
            other = b2 if b1 == obj_bid else b1
            if other == 0:
                continue
            if other in self._env_bodies and self._env_bodies[other] == "work_table":
                # Penetration deeper than 4mm into table is invalid; light resting >= -0.003m is normal.
                if con.dist < -0.004:
                    details.append("placement_penetrates_table")
                continue
            oname = self._object_bodies.get(other) or self._env_bodies.get(other) or "robot"
            details.append(f"destination_blocked_by_{oname}")

        # Also check pairwise XY bounding separation against all other manipulable objects
        p_new = np.asarray(target_pos_world_m, dtype=np.float64).reshape(3)
        for other_name, other_bid in self._object_name_to_bid.items():
            if other_name == object_name:
                continue
            p_other = self._data.xpos[other_bid]
            if abs(float(p_other[2] - p_new[2])) < 0.14:
                d_xy = float(np.linalg.norm(p_new[:2] - p_other[:2]))
                # Include Revo 5-finger opening envelope (~2cm around object) so release doesn't bump neighbors.
                if d_xy < 0.092:
                    details.append(f"destination_too_close_to_{other_name}")

        free = len(details) == 0
        reason = ";".join(sorted(set(details))) if details else "ok"
        return CollisionCheckResult(free, True, False, not free, not free, tuple(sorted(set(details))), reason)

    def check_configuration(
        self,
        q: np.ndarray,
        *,
        allowed_object_names: set[str] | None = None,
        carried_object: tuple[str, str, np.ndarray, np.ndarray] | None = None,
        allow_carried_table_contact: bool = False,
    ) -> CollisionCheckResult:
        arr = np.asarray(q, dtype=np.float64)
        if arr.shape != self.qpos_indices.shape or not np.all(np.isfinite(arr)):
            return CollisionCheckResult(False, False, False, False, False, ("non_finite",), "non_finite_joint_target")

        viol = (arr < self.lower - 1e-4) | (arr > self.upper + 1e-4)
        if np.any(viol):
            return CollisionCheckResult(False, False, False, False, False, ("joint_limit",), "joint_limit_violation")

        if self._obj_qpos_snapshot is not None and len(self._obj_qpos_snapshot) == self.model.nq:
            self._data.qpos[:] = self._obj_qpos_snapshot
        else:
            self._data.qpos[:] = self._base_qpos
        self._data.qpos[self.qpos_indices] = arr
        mujoco.mj_kinematics(self.model, self._data)

        carried_bid = -1
        if carried_object is not None:
            c_name, c_arm, rel_p, rel_r = carried_object
            if c_name in self._object_qpos_adr and c_arm in self._wrist_body_id:
                wbid = self._wrist_body_id[c_arm]
                carried_bid = self._object_name_to_bid[c_name]
                w_pos = self._data.xpos[wbid]
                w_rot = self._data.xmat[wbid].reshape(3, 3)
                o_pos = w_pos + w_rot @ rel_p
                o_rot = w_rot @ rel_r
                qa = self._object_qpos_adr[c_name]
                self._data.qpos[qa : qa + 3] = o_pos
                self._data.qpos[qa + 3 : qa + 7] = _rotmat_to_quat_wxyz(o_rot)
                mujoco.mj_kinematics(self.model, self._data)

        mujoco.mj_comPos(self.model, self._data)
        mujoco.mj_collision(self.model, self._data)

        self_col = False
        env_col = False
        carried_col = False
        details: list[str] = []
        allowed = set(allowed_object_names) if allowed_object_names else set()
        if carried_object is not None:
            allowed.add(carried_object[0])

        for ci in range(int(self._data.ncon)):
            con = self._data.contact[ci]
            if con.dist >= -0.002:
                continue
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if b1 <= 0 or b2 <= 0:
                continue
            if self.model.body_parentid[b1] == b2 or self.model.body_parentid[b2] == b1:
                continue

            # Carried object collisions against table, chair, non-carried objects, or non-hand robot links
            if carried_bid >= 0 and (b1 == carried_bid or b2 == carried_bid):
                other_b = b2 if b1 == carried_bid else b1
                if other_b in self._env_bodies:
                    if allow_carried_table_contact and self._env_bodies[other_b] == "work_table" and con.dist > -0.004:
                        continue
                    carried_col = True
                    env_col = True
                    details.append(f"carried_vs_{self._env_bodies[other_b]}")
                elif other_b in self._object_bodies and other_b != carried_bid:
                    carried_col = True
                    env_col = True
                    details.append(f"carried_vs_{self._object_bodies[other_b]}")
                elif other_b in self._torso_and_lower_bodies:
                    carried_col = True
                    self_col = True
                    details.append("carried_vs_robot_body")
                continue

            # Ignore static object-table or object-object resting contacts.
            if (b1 in self._object_bodies and b2 in self._env_bodies) or (
                b2 in self._object_bodies and b1 in self._env_bodies
            ):
                continue

            arm_b = b1 if b1 in self._arm_bodies else (b2 if b2 in self._arm_bodies else -1)
            other_b = b2 if arm_b == b1 else b1
            if arm_b < 0:
                continue

            if other_b in self._env_bodies:
                env_col = True
                details.append(f"arm_vs_{self._env_bodies[other_b]}")
            elif other_b in self._object_bodies and self._object_bodies[other_b] not in allowed:
                env_col = True
                details.append(f"arm_vs_{self._object_bodies[other_b]}")
            elif other_b in (self._arm_bodies | self._torso_and_lower_bodies):
                thresh = -0.002 if other_b in self._torso_and_lower_bodies else -0.005
                if con.dist < thresh:
                    self_col = True
                    details.append("robot_self_collision")

        free = (not self_col) and (not env_col) and (not carried_col)
        reason = ";".join(sorted(set(details))) if details else "ok"
        return CollisionCheckResult(
            collision_free=free,
            joint_limit_ok=True,
            self_collision=self_col,
            environment_collision=env_col,
            carried_object_collision=carried_col,
            contact_details=tuple(sorted(set(details))),
            reason=reason,
        )

    def check_segment(
        self,
        q_start: np.ndarray,
        q_end: np.ndarray,
        *,
        num_samples: int = 16,
        allowed_object_names: set[str] | None = None,
        carried_object: tuple[str, str, np.ndarray, np.ndarray] | None = None,
        allow_carried_table_contact: bool = False,
    ) -> CollisionCheckResult:
        for i in range(1, max(int(num_samples), 2) + 1):
            u = float(i) / float(max(int(num_samples), 2))
            q_i = (1.0 - u) * q_start + u * q_end
            res = self.check_configuration(
                q_i,
                allowed_object_names=allowed_object_names,
                carried_object=carried_object,
                allow_carried_table_contact=allow_carried_table_contact,
            )
            if not res.collision_free or not res.joint_limit_ok:
                return res
        return CollisionCheckResult(True, True, False, False, False, (), "ok")

    def check_path(
        self,
        path: Sequence[np.ndarray],
        *,
        allowed_object_names: set[str] | None = None,
        carried_object: tuple[str, str, np.ndarray, np.ndarray] | None = None,
        allow_carried_table_contact: bool = False,
    ) -> CollisionCheckResult:
        pts = list(path)
        if len(pts) < 1:
            return CollisionCheckResult(False, False, False, False, False, ("empty_path",), "empty_path")
        res0 = self.check_configuration(
            pts[0],
            allowed_object_names=allowed_object_names,
            carried_object=carried_object,
            allow_carried_table_contact=allow_carried_table_contact,
        )
        if not res0.collision_free:
            return res0
        for a, b in zip(pts[:-1], pts[1:]):
            seg = self.check_segment(
                a,
                b,
                num_samples=12,
                allowed_object_names=allowed_object_names,
                carried_object=carried_object,
                allow_carried_table_contact=allow_carried_table_contact,
            )
            if not seg.collision_free:
                return seg
        return CollisionCheckResult(True, True, False, False, False, (), "ok")
