"""Simulated dynamic object pose/displacement manager & independent outcome verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np

from simulation.physics_config import ManipulableObjectSpec, PhysicsConfig


@dataclass(frozen=True)
class SimulatedObjectState:
    """Ground-truth physics state of a manipulable body (used only for simulation & outcome verification)."""

    name: str
    object_class: str
    color: str
    position_world_m: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    linear_vel_m_s: tuple[float, float, float]
    angular_vel_rad_s: tuple[float, float, float]
    lift_above_initial_m: float
    displacement_xy_m: float
    dropped_below_table: bool

    def position_vector(self) -> np.ndarray:
        return np.asarray(self.position_world_m, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SimulatedObjectManager:
    """Resets, queries, and tracks physical free-body objects in dynamic MuJoCo simulation."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, config: PhysicsConfig) -> None:
        self.model = model
        self.data = data
        self.config = config
        self._specs: dict[str, ManipulableObjectSpec] = {o.name: o for o in config.objects}
        self._body_ids: dict[str, int] = {}
        self._qpos_adr: dict[str, int] = {}
        self._dof_adr: dict[str, int] = {}
        for o in config.objects:
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, o.name))
            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{o.name}_freejoint"))
            if bid < 0 or jid < 0:
                raise ValueError(f"Manipulable object {o.name!r} or freejoint missing in model")
            self._body_ids[o.name] = bid
            self._qpos_adr[o.name] = int(model.jnt_qposadr[jid])
            self._dof_adr[o.name] = int(model.jnt_dofadr[jid])

    def list_object_names(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def reset_objects(self) -> None:
        for name, spec in self._specs.items():
            qa = self._qpos_adr[name]
            va = self._dof_adr[name]
            self.data.qpos[qa : qa + 3] = spec.initial_pos_world_m
            self.data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[va : va + 6] = 0.0

    def get_state(self, name: str) -> SimulatedObjectState:
        if name not in self._specs:
            raise KeyError(f"Unknown simulated object: {name!r}")
        spec = self._specs[name]
        bid = self._body_ids[name]
        va = self._dof_adr[name]
        pos = self.data.xpos[bid].copy()
        quat = self.data.xquat[bid].copy()
        vel = self.data.qvel[va : va + 3].copy()
        avel = self.data.qvel[va + 3 : va + 6].copy()
        init = np.asarray(spec.initial_pos_world_m, dtype=np.float64)
        lift = float(pos[2] - init[2])
        disp_xy = float(np.linalg.norm(pos[:2] - init[:2]))
        dropped = bool(pos[2] < (self.config.table_top_z_m - 0.05))
        return SimulatedObjectState(
            name=name,
            object_class=spec.object_class,
            color=spec.color,
            position_world_m=(float(pos[0]), float(pos[1]), float(pos[2])),
            quat_wxyz=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
            linear_vel_m_s=(float(vel[0]), float(vel[1]), float(vel[2])),
            angular_vel_rad_s=(float(avel[0]), float(avel[1]), float(avel[2])),
            lift_above_initial_m=lift,
            displacement_xy_m=disp_xy,
            dropped_below_table=dropped,
        )

    def resolve_object_name(self, *, object_class: str, color: str | None = None) -> str | None:
        for name, spec in self._specs.items():
            if object_class and object_class not in ("object", "thing") and spec.object_class != object_class:
                continue
            if color and spec.color != color:
                continue
            return name
        return None
