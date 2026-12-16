"""Camera intrinsic & extrinsic calibration interfaces, persistence, and MuJoCo extraction."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from perception.perception_types import CameraExtrinsics, CameraIntrinsics
from spatial.spatial_types import CameraCalibration


def calibration_from_mujoco(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    camera_name: str = "table_rgbd_cam",
    width: int = 320,
    height: int = 240,
) -> CameraCalibration:
    """Extracts exact pinhole intrinsics and world extrinsics from a live MuJoCo camera."""
    cid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name))
    if cid < 0:
        raise ValueError(f"Camera {camera_name!r} not found in MuJoCo model")
    fovy = float(model.cam_fovy[cid])
    fy = 0.5 * float(height) / math.tan(0.5 * math.radians(fovy))
    intr = CameraIntrinsics(
        width=int(width),
        height=int(height),
        fx=fy,
        fy=fy,
        cx=0.5 * (width - 1),
        cy=0.5 * (height - 1),
        fovy_deg=fovy,
    )
    pos = data.cam_xpos[cid]
    rot = data.cam_xmat[cid].reshape(3, 3)
    extr = CameraExtrinsics(
        camera_name=camera_name,
        frame_id="camera_gl",
        parent_frame="world",
        position_world_m=(float(pos[0]), float(pos[1]), float(pos[2])),
        rotation_world_cam_gl=tuple(
            (float(rot[r, 0]), float(rot[r, 1]), float(rot[r, 2]))
            for r in range(3)
        ),
    )
    return CameraCalibration(
        camera_name=camera_name,
        intrinsics=intr,
        extrinsics=extr,
        calibrated=True,
        units="meters",
        notes="Exact MuJoCo pinhole camera model parameters extracted from MjModel/MjData.",
    )


def validate_calibration(calib: CameraCalibration) -> tuple[bool, str]:
    intr = calib.intrinsics
    if intr.width <= 0 or intr.height <= 0:
        return False, "invalid_image_dimensions"
    if intr.fx <= 0.0 or intr.fy <= 0.0:
        return False, "non_positive_focal_length"
    if not (0.0 <= intr.cx <= intr.width and 0.0 <= intr.cy <= intr.height):
        return False, "principal_point_outside_image"
    if calib.extrinsics is not None:
        rot = calib.extrinsics.rotation_matrix()
        err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
        if err > 1e-3:
            return False, f"non_orthonormal_extrinsics_rotation:{err:.5f}"
    if calib.units != "meters":
        return False, f"unsupported_units:{calib.units};expected_meters"
    return True, "valid"


def project_cam_gl_to_pixel(
    point_cam_gl: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> tuple[float, float] | None:
    """Projects a 3D point in `camera_gl` (+X right, +Y up, -Z forward) to pixel `(u, v)`."""
    x, y, z_gl = [float(v) for v in point_cam_gl]
    z_depth = -z_gl
    if z_depth <= 1e-4:
        return None
    u = (x / z_depth) * intrinsics.fx + intrinsics.cx
    v = (-y / z_depth) * intrinsics.fy + intrinsics.cy
    return (u, v)


def unproject_pixel_to_cam_gl(
    u: float,
    v: float,
    z_depth_m: float,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Back-projects pixel `(u, v)` with planar Z-depth `z_depth_m` > 0 into `camera_gl` frame."""
    x = ((float(u) - intrinsics.cx) / intrinsics.fx) * float(z_depth_m)
    y = -((float(v) - intrinsics.cy) / intrinsics.fy) * float(z_depth_m)
    return np.array([x, y, -float(z_depth_m)], dtype=np.float64)


def save_calibration_json(calib: CameraCalibration, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(calib.to_dict(), indent=2), encoding="utf-8")
    return out


def load_calibration_json(path: str | Path) -> CameraCalibration:
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    intr_d = data["intrinsics"]
    intr = CameraIntrinsics(
        width=int(intr_d["width"]),
        height=int(intr_d["height"]),
        fx=float(intr_d["fx"]),
        fy=float(intr_d["fy"]),
        cx=float(intr_d["cx"]),
        cy=float(intr_d["cy"]),
        distortion_coeffs=tuple(float(v) for v in intr_d.get("distortion_coeffs", (0, 0, 0, 0, 0))),
        fovy_deg=float(intr_d["fovy_deg"]) if intr_d.get("fovy_deg") is not None else None,
    )
    extr_d = data.get("extrinsics")
    extr = None
    if extr_d is not None:
        extr = CameraExtrinsics(
            camera_name=str(extr_d["camera_name"]),
            frame_id=str(extr_d["frame_id"]),
            parent_frame=str(extr_d["parent_frame"]),
            position_world_m=tuple(float(v) for v in extr_d["position_world_m"]),  # type: ignore[arg-type]
            rotation_world_cam_gl=tuple(
                tuple(float(x) for x in r) for r in extr_d["rotation_world_cam_gl"]  # type: ignore[arg-type]
            ),
        )
    return CameraCalibration(
        camera_name=str(data["camera_name"]),
        intrinsics=intr,
        extrinsics=extr,
        calibrated=bool(data.get("calibrated", False)),
        units=str(data.get("units", "meters")),
        notes=str(data.get("notes", "")),
    )
