"""Real MuJoCo contact inspection (`data.ncon` + `mj_contactForce`) with explicit contact classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import mujoco
import numpy as np


@dataclass(frozen=True)
class ContactDetail:
    """Per-contact physical telemetry with involved geom/body names and classification."""

    geom1: str
    geom2: str
    body1: str
    body2: str
    dist_m: float
    normal_force_n: float
    category: str  # "intended_grasp" | "self_collision" | "environment_collision" | "allowed_static"

    def to_dict(self) -> dict[str, Any]:
        return {
            "geom1": self.geom1,
            "geom2": self.geom2,
            "body1": self.body1,
            "body2": self.body2,
            "dist_m": round(float(self.dist_m), 5),
            "normal_force_n": round(float(self.normal_force_n), 3),
            "category": self.category,
        }


@dataclass(frozen=True)
class AllowedContactPolicy:
    """Explicit contact whitelist distinguishing intended manipulation contacts from collisions."""

    allowed_hand_objects: dict[str, set[str]] = field(default_factory=dict)  # arm -> set of object body names
    enforce_hand_object_whitelist: bool = False
    allow_object_table: bool = True
    allow_feet_floor: bool = True
    self_collision_dist_thresh_m: float = -0.0018
    env_collision_dist_thresh_m: float = -0.0018


@dataclass(frozen=True)
class ContactSummary:
    """Snapshot of active physical contacts between Revo hands, objects, table, and robot links."""

    total_contacts: int
    left_hand_object_contacts: int
    right_hand_object_contacts: int
    left_thumb_object_contact: bool
    right_thumb_object_contact: bool
    left_finger_object_contact: bool
    right_finger_object_contact: bool
    left_object_force_n: float
    right_object_force_n: float
    left_contacting_objects: tuple[str, ...]
    right_contacting_objects: tuple[str, ...]
    robot_table_contacts: int
    robot_self_collisions: int
    intended_grasp_contacts: int = 0
    unexpected_contacts: int = 0
    forbidden_contacts: tuple[ContactDetail, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_contacts": self.total_contacts,
            "left_hand_object_contacts": self.left_hand_object_contacts,
            "right_hand_object_contacts": self.right_hand_object_contacts,
            "left_thumb_object_contact": self.left_thumb_object_contact,
            "right_thumb_object_contact": self.right_thumb_object_contact,
            "left_finger_object_contact": self.left_finger_object_contact,
            "right_finger_object_contact": self.right_finger_object_contact,
            "left_object_force_n": self.left_object_force_n,
            "right_object_force_n": self.right_object_force_n,
            "left_contacting_objects": list(self.left_contacting_objects),
            "right_contacting_objects": list(self.right_contacting_objects),
            "robot_table_contacts": self.robot_table_contacts,
            "robot_self_collisions": self.robot_self_collisions,
            "intended_grasp_contacts": self.intended_grasp_contacts,
            "unexpected_contacts": self.unexpected_contacts,
            "forbidden_contacts": [c.to_dict() for c in self.forbidden_contacts],
        }


class ContactMonitor:
    """Inspects live MuJoCo `data.contact` and classifies every contact explicitly."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, object_names: tuple[str, ...]) -> None:
        self.model = model
        self.data = data

        self._left_hand_bodies: set[int] = set()
        self._right_hand_bodies: set[int] = set()
        self._left_thumb_bodies: set[int] = set()
        self._right_thumb_bodies: set[int] = set()
        self._left_finger_bodies: set[int] = set()
        self._right_finger_bodies: set[int] = set()
        self._robot_arm_bodies: set[int] = set()
        self._torso_bodies: set[int] = set()
        self._robot_lower_bodies: set[int] = set()
        self._foot_bodies: set[int] = set()
        self._all_robot_bodies: set[int] = set()
        self._object_bodies: dict[int, str] = {}
        self._env_bodies: dict[int, str] = {}

        # Auto-discover free-joint dynamic bodies in addition to passed `object_names`.
        discovered_objects = set(object_names)
        for jid in range(model.njnt):
            if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                bid = int(model.jnt_bodyid[jid])
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
                if bname and bname != "pelvis":
                    discovered_objects.add(bname)

        for bid in range(1, model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname in discovered_objects:
                self._object_bodies[bid] = bname
                continue
            if bname in ("work_table", "chair_prop"):
                self._env_bodies[bid] = bname
                continue

            self._all_robot_bodies.add(bid)
            if "left_hand" in bname or "left_wrist_yaw" in bname:
                self._left_hand_bodies.add(bid)
                if "thumb" in bname:
                    self._left_thumb_bodies.add(bid)
                elif "hand_" in bname:
                    self._left_finger_bodies.add(bid)
            elif "right_hand" in bname or "right_wrist_yaw" in bname:
                self._right_hand_bodies.add(bid)
                if "thumb" in bname:
                    self._right_thumb_bodies.add(bid)
                elif "hand_" in bname:
                    self._right_finger_bodies.add(bid)

            if any(t in bname for t in ("shoulder", "elbow", "wrist", "hand")):
                self._robot_arm_bodies.add(bid)
            elif bname in ("pelvis", "torso_link", "waist_yaw_link", "waist_roll_link"):
                self._torso_bodies.add(bid)
            elif any(t in bname for t in ("hip", "knee", "ankle", "foot", "leg")):
                self._robot_lower_bodies.add(bid)
                if "ankle_roll" in bname or "foot" in bname:
                    self._foot_bodies.add(bid)

        table_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_table"))
        self._table_bodies: set[int] = {table_bid} if table_bid >= 0 else set()

    def _geom_label(self, gid: int, bid: int) -> str:
        gn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if gn:
            return gn
        bn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        return f"{bn}:geom_{gid}"

    def _is_adjacent(self, b1: int, b2: int) -> bool:
        return bool(self.model.body_parentid[b1] == b2 or self.model.body_parentid[b2] == b1)

    def read_summary(
        self,
        *,
        target_object: str | None = None,
        policy: AllowedContactPolicy | None = None,
    ) -> ContactSummary:
        pol = policy
        if pol is None and target_object is not None:
            pol = AllowedContactPolicy(
                allowed_hand_objects={"left": {target_object}, "right": {target_object}},
            )

        c_force = np.zeros(6, dtype=np.float64)
        l_cnt = 0
        r_cnt = 0
        l_thumb = False
        r_thumb = False
        l_finger = False
        r_finger = False
        l_force = 0.0
        r_force = 0.0
        l_objs: set[str] = set()
        r_objs: set[str] = set()
        arm_table = 0
        self_col = 0
        intended_cnt = 0
        unexpected_cnt = 0
        forbidden: list[ContactDetail] = []

        self_thresh = pol.self_collision_dist_thresh_m if pol is not None else -0.0018
        env_thresh = pol.env_collision_dist_thresh_m if pol is not None else -0.0010

        for idx in range(int(self.data.ncon)):
            con = self.data.contact[idx]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            mujoco.mj_contactForce(self.model, self.data, idx, c_force)
            fn = float(abs(c_force[0]))

            bn1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b1) or f"body_{b1}"
            bn2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b2) or f"body_{b2}"
            gn1 = self._geom_label(int(con.geom1), b1)
            gn2 = self._geom_label(int(con.geom2), b2)

            # 1) Static / floor contacts
            if b1 == 0 or b2 == 0 or (b1 in self._env_bodies and b2 in self._env_bodies):
                rob_b = b1 if b1 in self._all_robot_bodies else (b2 if b2 in self._all_robot_bodies else -1)
                if rob_b >= 0:
                    allow_feet = True if pol is None else pol.allow_feet_floor
                    if (rob_b in self._foot_bodies) and allow_feet and (b1 == 0 or b2 == 0):
                        continue
                    if con.dist < env_thresh:
                        unexpected_cnt += 1
                        forbidden.append(ContactDetail(gn1, gn2, bn1, bn2, float(con.dist), fn, "environment_collision"))
                continue

            # 2) Object-to-table or object-to-object resting contact
            if (b1 in self._object_bodies and b2 in self._env_bodies) or (b2 in self._object_bodies and b1 in self._env_bodies):
                continue
            if b1 in self._object_bodies and b2 in self._object_bodies:
                continue

            # 3) Robot <-> Manipulable Object
            obj_name = self._object_bodies.get(b1) or self._object_bodies.get(b2)
            robot_b = b2 if b1 in self._object_bodies else (b1 if b2 in self._object_bodies else -1)
            if obj_name is not None and robot_b >= 0:
                if robot_b in self._left_hand_bodies:
                    if target_object is None or obj_name == target_object:
                        l_cnt += 1
                        l_force += fn
                        l_objs.add(obj_name)
                        if robot_b in self._left_thumb_bodies:
                            l_thumb = True
                        if robot_b in self._left_finger_bodies:
                            l_finger = True
                    allowed_l = pol.allowed_hand_objects.get("left", set()) if pol is not None else set()
                    if pol is not None and pol.enforce_hand_object_whitelist:
                        if obj_name in allowed_l:
                            intended_cnt += 1
                        elif con.dist < env_thresh:
                            unexpected_cnt += 1
                            forbidden.append(ContactDetail(gn1, gn2, bn1, bn2, float(con.dist), fn, "environment_collision"))
                    elif obj_name in allowed_l:
                        intended_cnt += 1
                elif robot_b in self._right_hand_bodies:
                    if target_object is None or obj_name == target_object:
                        r_cnt += 1
                        r_force += fn
                        r_objs.add(obj_name)
                        if robot_b in self._right_thumb_bodies:
                            r_thumb = True
                        if robot_b in self._right_finger_bodies:
                            r_finger = True
                    allowed_r = pol.allowed_hand_objects.get("right", set()) if pol is not None else set()
                    if pol is not None and pol.enforce_hand_object_whitelist:
                        if obj_name in allowed_r:
                            intended_cnt += 1
                        elif con.dist < env_thresh:
                            unexpected_cnt += 1
                            forbidden.append(ContactDetail(gn1, gn2, bn1, bn2, float(con.dist), fn, "environment_collision"))
                    elif obj_name in allowed_r:
                        intended_cnt += 1
                elif con.dist < env_thresh:
                    # Non-hand robot link touching object (arm/torso/leg) is always forbidden!
                    unexpected_cnt += 1
                    forbidden.append(ContactDetail(gn1, gn2, bn1, bn2, float(con.dist), fn, "environment_collision"))
                continue

            # 4) Robot <-> Static environment (work_table / chair_prop)
            if (b1 in self._all_robot_bodies and b2 in self._env_bodies) or (b2 in self._all_robot_bodies and b1 in self._env_bodies):
                if con.dist < env_thresh:
                    if (b1 in self._robot_arm_bodies and b2 in self._table_bodies) or (b2 in self._robot_arm_bodies and b1 in self._table_bodies):
                        arm_table += 1
                    unexpected_cnt += 1
                    forbidden.append(ContactDetail(gn1, gn2, bn1, bn2, float(con.dist), fn, "environment_collision"))
                continue

            # 5) Robot <-> Robot non-adjacent self-collision (now INCLUDES lower body: hip/knee/ankle/leg!)
            if b1 in self._all_robot_bodies and b2 in self._all_robot_bodies:
                if self._is_adjacent(b1, b2):
                    continue
                involves_arm = (b1 in self._robot_arm_bodies) or (b2 in self._robot_arm_bodies)
                if involves_arm and con.dist < self_thresh:
                    self_col += 1
                    unexpected_cnt += 1
                    forbidden.append(ContactDetail(gn1, gn2, bn1, bn2, float(con.dist), fn, "self_collision"))

        return ContactSummary(
            total_contacts=int(self.data.ncon),
            left_hand_object_contacts=l_cnt,
            right_hand_object_contacts=r_cnt,
            left_thumb_object_contact=l_thumb,
            right_thumb_object_contact=r_thumb,
            left_finger_object_contact=l_finger,
            right_finger_object_contact=r_finger,
            left_object_force_n=l_force,
            right_object_force_n=r_force,
            left_contacting_objects=tuple(sorted(l_objs)),
            right_contacting_objects=tuple(sorted(r_objs)),
            robot_table_contacts=arm_table,
            robot_self_collisions=self_col,
            intended_grasp_contacts=intended_cnt,
            unexpected_contacts=unexpected_cnt,
            forbidden_contacts=tuple(forbidden),
        )
