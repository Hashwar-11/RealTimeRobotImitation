"""Unit and MuJoCo RGB-D tests for Phase 4 3D localization, calibration, transforms, and SpatialMap."""

from __future__ import annotations

from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from perception import (
    CameraFrame,
    MuJoCoCamera,
    OpenCVColorShapeDetector,
    PerceptionPipeline,
    TrackedObject,
)
from spatial import (
    ObjectLocalizer,
    SpatialMap,
    T_CAM_GL_FROM_CAM_OPTICAL,
    Transform3D,
    TransformTree,
    WorkspaceBounds,
    calibration_from_mujoco,
    load_calibration_json,
    project_cam_gl_to_pixel,
    save_calibration_json,
    unproject_pixel_to_cam_gl,
    validate_calibration,
)


def _make_mujoco_bottle_test_model(bottle_pos: tuple[float, float, float]) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec()
    spec.modelname = "calib_test"
    world = spec.worldbody

    light = world.add_light()
    light.pos = [0.2, 0.0, 2.5]
    light.dir = [0.1, 0.0, -1.0]

    # Fixed neutral gray table surface
    table = world.add_body(name="table", pos=[0.46, 0.0, 0.76])
    tg = table.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX)
    tg.size = [0.26, 0.40, 0.02]
    tg.rgba = [0.65, 0.65, 0.65, 1.0]

    # Pelvis stand-in for TransformTree frame reference
    pelvis = world.add_body(name="pelvis", pos=[0.0, 0.0, 0.79])
    pelvis.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], rgba=[0.3, 0.3, 0.3, 1])

    # Red cylindrical bottle at known world pose
    bottle = world.add_body(name="red_bottle", pos=list(bottle_pos))
    bg = bottle.add_geom(name="bottle_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER)
    bg.size = [0.032, 0.085, 0.0]
    bg.rgba = [0.90, 0.08, 0.08, 1.0]

    cam = world.add_camera(name="table_rgbd_cam")
    cam.pos = [0.08, 0.0, 1.28]
    cam.fovy = 58.0
    # Local camera +X = (0, -1, 0), local +Y = (0.48, 0, 0.877), so -Z points forward-down toward tabletop.
    cam.alt.xyaxes = [0.0, -1.0, 0.0, 0.48, 0.0, 0.877]
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_se3_transform_composition_inversion_and_roundtrip() -> None:
    t_w_b = Transform3D.from_euler_xyz("world", "robot_base", (0.2, -0.1, 0.8), (0.0, 0.0, 0.5))
    t_b_o = Transform3D.from_euler_xyz("robot_base", "object", (0.4, 0.15, 0.1), (0.1, -0.2, 0.3))
    t_w_o = t_w_b.compose(t_b_o)
    p_obj = np.array([0.05, -0.02, 0.08])
    p_world = t_w_o.transform_point(p_obj)
    p_back = t_w_o.inverse().transform_point(p_world)
    assert np.allclose(p_back, p_obj, atol=1e-9)

    with pytest.raises(ValueError, match="Incompatible frame composition"):
        _ = t_w_b.compose(T_CAM_GL_FROM_CAM_OPTICAL)


def test_calibration_persistence_and_validation(tmp_path: Path) -> None:
    model, data = _make_mujoco_bottle_test_model((0.40, -0.10, 0.865))
    calib = calibration_from_mujoco(model, data, camera_name="table_rgbd_cam", width=320, height=240)
    ok, reason = validate_calibration(calib)
    assert ok is True and reason == "valid"

    out_file = save_calibration_json(calib, tmp_path / "calib.json")
    loaded = load_calibration_json(out_file)
    assert loaded.camera_name == "table_rgbd_cam"
    assert abs(loaded.intrinsics.fx - calib.intrinsics.fx) < 1e-6

    p_gl = unproject_pixel_to_cam_gl(120.0, 95.0, 0.72, loaded.intrinsics)
    uv = project_cam_gl_to_pixel(p_gl, loaded.intrinsics)
    assert uv is not None
    assert abs(uv[0] - 120.0) < 1e-6 and abs(uv[1] - 95.0) < 1e-6


def test_mujoco_rgbd_localization_against_ground_truth() -> None:
    gt_pos = np.array([0.40, -0.12, 0.865], dtype=np.float64)
    model, data = _make_mujoco_bottle_test_model(tuple(gt_pos.tolist()))
    cam = MuJoCoCamera(model, data, camera_name="table_rgbd_cam", width=320, height=240)
    pipe = PerceptionPipeline(camera=cam, detector=OpenCVColorShapeDetector(min_area_px=120.0))
    localizer = ObjectLocalizer()

    pipe.start()
    try:
        res = pipe.observe_once()
        assert res is not None
    finally:
        pipe.stop()

    q = pipe.query_scene(object_class="bottle", color="red")
    assert q.found is True and q.selected is not None
    trees = TransformTree.from_mujoco(model, data, extrinsics=res.frame.extrinsics)
    loc, reason = localizer.localize(res.frame, q.selected, trees, current_time_s=res.frame.timestamp_s)
    assert loc is not None and reason == "ok"
    assert loc.metric_valid is True
    assert loc.depth_source == "mujoco_depth"

    err_m = float(np.linalg.norm(loc.world_vector() - gt_pos))
    assert err_m < 0.035, f"Localization error too high: {err_m:.4f}m (est={loc.position_world_m}, gt={gt_pos})"


def test_invalid_stale_depth_and_monocular_rejection() -> None:
    model, data = _make_mujoco_bottle_test_model((0.40, 0.0, 0.865))
    calib = calibration_from_mujoco(model, data, camera_name="table_rgbd_cam", width=160, height=120)
    trees = TransformTree.from_mujoco(model, data, extrinsics=calib.extrinsics)
    tr = TrackedObject(
        track_id=1,
        object_class="bottle",
        bbox_xyxy=(60, 30, 90, 90),
        confidence=0.95,
        color="red",
        visible=True,
        last_seen_s=1.0,
    )

    # 1. NaN/invalid depth rejected strictly when monocular approx disabled
    nan_depth = np.full((120, 160), np.nan, dtype=np.float32)
    f_bad = CameraFrame(
        frame_id=1,
        timestamp_s=1.0,
        color_bgr=np.zeros((120, 160, 3), dtype=np.uint8),
        depth_m=nan_depth,
        intrinsics=calib.intrinsics,
        extrinsics=calib.extrinsics,
        source_type="rgbd",
        depth_valid=True,
    )
    loc_bad, reason_bad = ObjectLocalizer(allow_monocular_approx=False).localize(f_bad, tr, trees)
    assert loc_bad is None and "insufficient_valid_depth_pixels" in reason_bad

    # 2. Monocular frame marks `metric_valid=False` and is rejected by metric SpatialMap queries
    f_mono = CameraFrame(
        frame_id=2,
        timestamp_s=1.0,
        color_bgr=np.zeros((120, 160, 3), dtype=np.uint8),
        depth_m=None,
        intrinsics=calib.intrinsics,
        extrinsics=calib.extrinsics,
        source_type="webcam",
        depth_valid=False,
    )
    loc_mono, _ = ObjectLocalizer(allow_monocular_approx=True).localize(f_mono, tr, trees)
    assert loc_mono is not None
    assert loc_mono.metric_valid is False
    assert loc_mono.depth_source == "monocular_approx"

    smap = SpatialMap(workspace=WorkspaceBounds(), max_stale_age_s=0.5)
    smap.update([loc_mono], now_s=1.0)
    assert smap.query(object_class="bottle", now_s=1.0, require_metric_valid=True) == []
    assert len(smap.query(object_class="bottle", now_s=1.0, require_metric_valid=False)) == 1
    assert smap.query(object_class="bottle", now_s=2.0, require_metric_valid=False) == []
