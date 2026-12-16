"""Camera abstractions supporting webcam (async bounded queue), video files, and MuJoCo RGB-D."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from pathlib import Path
import queue
import threading
import time
from typing import Callable

import cv2
import mujoco
import numpy as np

from perception.perception_types import CameraExtrinsics, CameraFrame, CameraIntrinsics


class CameraInterface(ABC):
    """Unified interface across RGB webcams, recorded videos, MuJoCo cameras, and future RGB-D/stereo."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier of this camera stream."""

    @property
    @abstractmethod
    def source_type(self) -> str:
        """Camera modality tag (`webcam`, `video`, `mujoco_rgbd`, `rgbd`, `stereo`)."""

    @abstractmethod
    def start(self) -> None:
        """Opens or starts frame acquisition."""

    @abstractmethod
    def read_frame(self, timeout_s: float = 0.5) -> CameraFrame | None:
        """Reads the next available frame (returning `None` on EOF or temporary timeout)."""

    @abstractmethod
    def get_intrinsics(self) -> CameraIntrinsics | None:
        """Returns camera intrinsics if known or calibrated."""

    @abstractmethod
    def get_extrinsics(self) -> CameraExtrinsics | None:
        """Returns camera pose in world/robot frame if known."""

    @abstractmethod
    def stop(self) -> None:
        """Stops acquisition and releases resources cleanly."""

    def stats(self) -> dict[str, float | int | bool | str]:
        return {
            "name": self.name,
            "source_type": self.source_type,
        }


class WebcamCamera(CameraInterface):
    """Asynchronous OpenCV webcam capture backed by a tiny latest-frame bounded queue."""

    def __init__(
        self,
        device_index: int | str = 0,
        *,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        queue_size: int = 2,
        intrinsics: CameraIntrinsics | None = None,
        extrinsics: CameraExtrinsics | None = None,
    ) -> None:
        self._device_index = device_index
        self._req_width = int(width)
        self._req_height = int(height)
        self._req_fps = float(fps)
        self._queue: queue.Queue[CameraFrame] = queue.Queue(maxsize=max(1, int(queue_size)))
        self._intrinsics = intrinsics
        self._extrinsics = extrinsics
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._frame_seq = 0
        self._dropped_frames = 0
        self._last_error = ""

    @property
    def name(self) -> str:
        return f"webcam:{self._device_index}"

    @property
    def source_type(self) -> str:
        return "webcam"

    def start(self) -> None:
        if self._cap is not None:
            return
        cap = cv2.VideoCapture(self._device_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open webcam device {self._device_index!r}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._req_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._req_height)
        cap.set(cv2.CAP_PROP_FPS, self._req_fps)
        self._cap = cap
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="WebcamCapture")
        self._thread.start()

    def _capture_loop(self) -> None:
        assert self._cap is not None
        while not self._stop_evt.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._last_error = "webcam_read_failed"
                time.sleep(0.01)
                continue
            ts = time.monotonic()
            self._frame_seq += 1
            cam_frame = CameraFrame(
                frame_id=self._frame_seq,
                timestamp_s=ts,
                color_bgr=frame,
                depth_m=None,
                intrinsics=self._intrinsics,
                extrinsics=self._extrinsics,
                source_name=self.name,
                source_type=self.source_type,
                depth_valid=False,
            )
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                    self._dropped_frames += 1
                except queue.Empty:
                    pass
            try:
                self._queue.put_nowait(cam_frame)
            except queue.Full:
                self._dropped_frames += 1

    def read_frame(self, timeout_s: float = 0.5) -> CameraFrame | None:
        if self._cap is None:
            raise RuntimeError("WebcamCamera.start() must be called before read_frame()")
        try:
            return self._queue.get(timeout=max(0.01, float(timeout_s)))
        except queue.Empty:
            return None

    def get_intrinsics(self) -> CameraIntrinsics | None:
        return self._intrinsics

    def get_extrinsics(self) -> CameraExtrinsics | None:
        return self._extrinsics

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def stats(self) -> dict[str, float | int | bool | str]:
        return {
            "name": self.name,
            "source_type": self.source_type,
            "frames_captured": self._frame_seq,
            "dropped_frames": self._dropped_frames,
            "running": self._cap is not None,
            "last_error": self._last_error,
        }


class VideoFileCamera(CameraInterface):
    """Deterministic video-file camera stream for repeatable offline perception evaluation."""

    def __init__(
        self,
        video_path: str | Path,
        *,
        fps_override: float | None = None,
        intrinsics: CameraIntrinsics | None = None,
        extrinsics: CameraExtrinsics | None = None,
    ) -> None:
        self._path = Path(video_path)
        self._fps_override = fps_override
        self._intrinsics = intrinsics
        self._extrinsics = extrinsics
        self._cap: cv2.VideoCapture | None = None
        self._frame_seq = 0
        self._fps = 30.0

    @property
    def name(self) -> str:
        return f"video:{self._path.name}"

    @property
    def source_type(self) -> str:
        return "video"

    def start(self) -> None:
        if not self._path.exists():
            raise FileNotFoundError(f"Video file not found: {self._path}")
        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open video file: {self._path}")
        self._cap = cap
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self._fps = float(self._fps_override or (fps if fps > 1.0 else 30.0))
        self._frame_seq = 0

    def read_frame(self, timeout_s: float = 0.5) -> CameraFrame | None:
        del timeout_s
        if self._cap is None:
            raise RuntimeError("VideoFileCamera.start() must be called before read_frame()")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        ts = float(self._frame_seq) / max(self._fps, 1.0)
        self._frame_seq += 1
        return CameraFrame(
            frame_id=self._frame_seq,
            timestamp_s=ts,
            color_bgr=frame,
            depth_m=None,
            intrinsics=self._intrinsics,
            extrinsics=self._extrinsics,
            source_name=self.name,
            source_type=self.source_type,
            depth_valid=False,
        )

    def get_intrinsics(self) -> CameraIntrinsics | None:
        return self._intrinsics

    def get_extrinsics(self) -> CameraExtrinsics | None:
        return self._extrinsics

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class MuJoCoCamera(CameraInterface):
    """Simulated RGB-D camera rendering MuJoCo RGB + exact metric depth from MjModel/MjData."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        camera_name: str = "table_rgbd_cam",
        width: int = 320,
        height: int = 240,
        render_depth: bool = True,
        sync_fn: Callable[[], None] | None = None,
    ) -> None:
        self._model = model
        self._data = data
        self._camera_name = camera_name
        self._width = int(width)
        self._height = int(height)
        self._render_depth = bool(render_depth)
        self._sync_fn = sync_fn
        self._cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name))
        if self._cam_id < 0:
            raise ValueError(f"Camera {camera_name!r} not found in MuJoCo model")
        self._renderer: mujoco.Renderer | None = None
        self._frame_seq = 0
        self._last_timestamp_s = 0.0

    @property
    def name(self) -> str:
        return f"mujoco:{self._camera_name}"

    @property
    def source_type(self) -> str:
        return "mujoco_rgbd"

    def start(self) -> None:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self._model,
                height=self._height,
                width=self._width,
            )

    def get_intrinsics(self) -> CameraIntrinsics:
        fovy_deg = float(self._model.cam_fovy[self._cam_id])
        fy = 0.5 * float(self._height) / math.tan(0.5 * math.radians(fovy_deg))
        return CameraIntrinsics(
            width=self._width,
            height=self._height,
            fx=fy,
            fy=fy,
            cx=0.5 * (self._width - 1),
            cy=0.5 * (self._height - 1),
            fovy_deg=fovy_deg,
        )

    def get_extrinsics(self) -> CameraExtrinsics:
        pos = self._data.cam_xpos[self._cam_id]
        rot = self._data.cam_xmat[self._cam_id].reshape(3, 3)
        return CameraExtrinsics(
            camera_name=self._camera_name,
            frame_id="camera_gl",
            parent_frame="world",
            position_world_m=(float(pos[0]), float(pos[1]), float(pos[2])),
            rotation_world_cam_gl=tuple(
                (float(rot[r, 0]), float(rot[r, 1]), float(rot[r, 2]))
                for r in range(3)
            ),
        )

    def read_frame(self, timeout_s: float = 0.5) -> CameraFrame | None:
        del timeout_s
        if self._renderer is None:
            self.start()
        assert self._renderer is not None
        if self._sync_fn is not None:
            self._sync_fn()
        mujoco.mj_camlight(self._model, self._data)
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(self._data, camera=self._camera_name)
        rgb = self._renderer.render()
        bgr = rgb[:, :, ::-1].copy()

        depth: np.ndarray | None = None
        if self._render_depth:
            self._renderer.enable_depth_rendering()
            self._renderer.update_scene(self._data, camera=self._camera_name)
            depth = np.asarray(self._renderer.render(), dtype=np.float32).copy()
            self._renderer.disable_depth_rendering()

        self._frame_seq += 1
        raw_t = float(self._data.time) if float(self._data.time) > 0.0 else time.monotonic()
        # Keep camera timestamps strictly monotonic across simulator resets.
        ts = max(raw_t, self._last_timestamp_s + 0.02 if self._last_timestamp_s > 0.0 else raw_t)
        self._last_timestamp_s = ts
        return CameraFrame(
            frame_id=self._frame_seq,
            timestamp_s=ts,
            color_bgr=bgr,
            depth_m=depth,
            intrinsics=self.get_intrinsics(),
            extrinsics=self.get_extrinsics(),
            source_name=self.name,
            source_type=self.source_type,
            depth_valid=bool(depth is not None),
        )

    def stop(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class RGBDCameraInterface(CameraInterface):
    """Future physical RGB-D sensor slot (e.g., RealSense/Orbbec) guarded when no SDK is installed."""

    def __init__(self, device_serial: str = "") -> None:
        self._serial = device_serial

    @property
    def name(self) -> str:
        return f"rgbd:{self._serial or 'unconfigured'}"

    @property
    def source_type(self) -> str:
        return "rgbd"

    def start(self) -> None:
        raise RuntimeError(
            "Physical RGB-D camera SDK (e.g. pyrealsense2) is not attached/configured in this environment."
        )

    def read_frame(self, timeout_s: float = 0.5) -> CameraFrame | None:
        raise RuntimeError("Physical RGB-D camera is unavailable.")

    def get_intrinsics(self) -> CameraIntrinsics | None:
        return None

    def get_extrinsics(self) -> CameraExtrinsics | None:
        return None

    def stop(self) -> None:
        return None


class StereoCameraInterface(CameraInterface):
    """Future physical Stereo camera slot guarded when hardware/SDK is unavailable."""

    def __init__(self, device_id: str = "") -> None:
        self._device_id = device_id

    @property
    def name(self) -> str:
        return f"stereo:{self._device_id or 'unconfigured'}"

    @property
    def source_type(self) -> str:
        return "stereo"

    def start(self) -> None:
        raise RuntimeError("Physical Stereo camera backend is not attached/configured.")

    def read_frame(self, timeout_s: float = 0.5) -> CameraFrame | None:
        raise RuntimeError("Physical Stereo camera is unavailable.")

    def get_intrinsics(self) -> CameraIntrinsics | None:
        return None

    def get_extrinsics(self) -> CameraExtrinsics | None:
        return None

    def stop(self) -> None:
        return None
