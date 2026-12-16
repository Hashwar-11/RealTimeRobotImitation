"""Programmatic MuJoCo tabletop scene builder over unmodified Unitree G1 + Revo MJCF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from simulation.physics_config import PhysicsConfig

_G1_REVO_XML = (
    Path(__file__).resolve().parents[2]
    / "assets"
    / "unitree_g1"
    / "g1_with_revo_hands.xml"
)

_FINGER_SHAPES = {
    mujoco.mjtGeom.mjGEOM_SPHERE,
    mujoco.mjtGeom.mjGEOM_CAPSULE,
    mujoco.mjtGeom.mjGEOM_BOX,
    mujoco.mjtGeom.mjGEOM_CYLINDER,
}


@dataclass(frozen=True)
class TabletopSceneBundle:
    """Compiled MuJoCo model/data pair plus extracted G1 baseline standing pose & camera metadata."""

    model: mujoco.MjModel
    data: mujoco.MjData
    config: PhysicsConfig
    g1_base_qpos: np.ndarray
    g1_base_ctrl: np.ndarray


def build_tabletop_model(
    config: PhysicsConfig | None = None,
    *,
    g1_xml_path: str | Path | None = None,
) -> TabletopSceneBundle:
    """Builds the dynamic tabletop manipulation MuJoCo model without mutating `g1_with_revo_hands.xml`."""
    cfg = config or PhysicsConfig()
    xml_path = Path(g1_xml_path) if g1_xml_path is not None else _G1_REVO_XML
    if not xml_path.exists():
        raise FileNotFoundError(f"G1 + Revo MJCF not found: {xml_path}")

    # Load G1 base keyframe first using standalone model compilation.
    ref_model = mujoco.MjModel.from_xml_path(str(xml_path))
    ref_data = mujoco.MjData(ref_model)
    if ref_model.nkey > 0:
        mujoco.mj_resetDataKeyframe(ref_model, ref_data, 0)
    else:
        ref_data.qpos[2] = cfg.pelvis_weld_pos_m[2]
        ref_data.qpos[3] = 1.0
    g1_base_qpos = ref_data.qpos.copy()
    g1_base_ctrl = ref_data.ctrl.copy()

    # Compose dynamic scene via MjSpec.
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.keys.clear()
    spec.option.timestep = float(cfg.timestep_s)
    spec.option.gravity = list(cfg.gravity)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 80

    # Enable physical contact geometry on palm box, finger primitives, AND thumb STL meshes.
    for body in spec.bodies:
        bname = body.name or ""
        is_finger = "_hand_" in bname and ("index" in bname or "middle" in bname or "ring" in bname or "pinky" in bname or "thumb" in bname)
        is_wrist_palm = "wrist_yaw_link" in bname
        for geom in body.geoms:
            enable_thumb_mesh = "thumb" in bname and geom.type == mujoco.mjtGeom.mjGEOM_MESH
            if is_finger and (geom.type in _FINGER_SHAPES or enable_thumb_mesh):
                geom.contype = 1
                geom.conaffinity = 1
                geom.condim = 4
                geom.friction = list(cfg.hand_friction)
                geom.solref = list(cfg.contact_solref)
                geom.solimp = list(cfg.contact_solimp)
            elif is_wrist_palm and geom.type == mujoco.mjtGeom.mjGEOM_BOX:
                geom.contype = 1
                geom.conaffinity = 1
                geom.condim = 4
                geom.friction = list(cfg.hand_friction)
                geom.solref = list(cfg.contact_solref)
                geom.solimp = list(cfg.contact_solimp)

    # Weld standing pelvis so manipulation forces do not topple an unactuated lower-body controller.
    weld = spec.add_equality(name="pelvis_stand_weld")
    weld.type = mujoco.mjtEq.mjEQ_WELD
    weld.name1 = "pelvis"
    weld.objtype = mujoco.mjtObj.mjOBJ_BODY
    weld.data[0:3] = list(cfg.pelvis_weld_pos_m)
    weld.data[3:6] = list(cfg.pelvis_weld_pos_m)

    world = spec.worldbody

    # Overhead lighting and neutral floor
    light = world.add_light(name="table_overhead_light")
    light.pos = [0.25, 0.0, 2.6]
    light.dir = [0.15, 0.0, -1.0]

    floor = world.add_geom(name="floor_plane", type=mujoco.mjtGeom.mjGEOM_PLANE)
    floor.size = [0.0, 0.0, 0.05]
    floor.rgba = [0.28, 0.30, 0.34, 1.0]

    # Calibrated tabletop RGB-D camera mounted clear of torso_link looking down over the full tabletop.
    cam = world.add_camera(name=cfg.camera_name)
    cam.pos = [0.14, 0.0, 1.34]
    cam.fovy = 66.0
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    # +X_cam=(0, -1, 0), +Y_cam=(0.70, 0, 0.714) -> -Z_cam points forward (+X) & downward (-Z).
    cam.alt.xyaxes = [0.0, -1.0, 0.0, 0.70, 0.0, 0.714]

    # Fixed neutral gray tabletop (`z_top = 0.78 m`)
    table_body = world.add_body(name="work_table", pos=list(cfg.table_pos_world_m))
    table_top = table_body.add_geom(name="table_top_geom", type=mujoco.mjtGeom.mjGEOM_BOX)
    table_top.size = list(cfg.table_half_sizes_m)
    table_top.rgba = [0.68, 0.68, 0.70, 1.0]
    table_top.friction = list(cfg.table_friction)
    table_top.solref = list(cfg.contact_solref)
    table_top.solimp = list(cfg.contact_solimp)

    # Support pedestal under tabletop (out of arm sweep range)
    ped = table_body.add_geom(name="table_pedestal_geom", type=mujoco.mjtGeom.mjGEOM_BOX)
    ped.pos = [0.12, 0.0, -0.39]
    ped.size = [0.08, 0.14, 0.37]
    ped.rgba = [0.35, 0.35, 0.38, 1.0]

    # Static chair prop in mid-background for "Point toward the chair" / scene queries
    chair = world.add_body(name="chair_prop", pos=[0.98, 0.34, 0.32])
    c_seat = chair.add_geom(name="chair_seat_geom", type=mujoco.mjtGeom.mjGEOM_BOX)
    c_seat.size = [0.12, 0.14, 0.04]
    c_seat.rgba = [0.85, 0.68, 0.10, 1.0]
    c_back = chair.add_geom(name="chair_back_geom", type=mujoco.mjtGeom.mjGEOM_BOX)
    c_back.pos = [0.09, 0.0, 0.24]
    c_back.size = [0.03, 0.14, 0.22]
    c_back.rgba = [0.85, 0.68, 0.10, 1.0]

    # Free-body manipulable objects on tabletop
    for obj in cfg.objects:
        ob = world.add_body(name=obj.name, pos=list(obj.initial_pos_world_m))
        fj = ob.add_freejoint(name=f"{obj.name}_freejoint")
        _ = fj
        g = ob.add_geom(name=f"{obj.name}_geom")
        if obj.shape == "cylinder":
            g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            g.size = list(obj.size_m)
        else:
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = list(obj.size_m)
        g.mass = float(obj.mass_kg)
        g.rgba = list(obj.rgba)
        g.contype = 1
        g.conaffinity = 1
        g.condim = 4
        g.friction = list(cfg.object_friction)
        g.solref = list(cfg.contact_solref)
        g.solimp = list(cfg.contact_solimp)

    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[: len(g1_base_qpos)] = g1_base_qpos
    data.ctrl[: len(g1_base_ctrl)] = g1_base_ctrl
    mujoco.mj_forward(model, data)

    return TabletopSceneBundle(
        model=model,
        data=data,
        config=cfg,
        g1_base_qpos=g1_base_qpos,
        g1_base_ctrl=g1_base_ctrl,
    )
