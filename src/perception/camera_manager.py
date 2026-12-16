"""Camera lifecycle manager tracking active sources, frame timing, and drop telemetry."""

from __future__ import annotations

from perception.camera_interface import CameraInterface
from perception.perception_types import CameraFrame


class CameraManager:
    """Manages one or more CameraInterface streams without duplicating capture streams."""

    def __init__(self) -> None:
        self._cameras: dict[str, CameraInterface] = {}
        self._active_name: str | None = None
        self._read_count = 0

    def register(self, camera: CameraInterface, *, set_active: bool = True) -> None:
        self._cameras[camera.name] = camera
        if set_active or self._active_name is None:
            self._active_name = camera.name

    def get_active(self) -> CameraInterface:
        if self._active_name is None or self._active_name not in self._cameras:
            raise RuntimeError("No active camera registered in CameraManager")
        return self._cameras[self._active_name]

    def set_active(self, name: str) -> None:
        if name not in self._cameras:
            raise KeyError(f"Camera {name!r} not registered")
        self._active_name = name

    def start_all(self) -> None:
        for cam in self._cameras.values():
            cam.start()

    def read_latest(self, timeout_s: float = 0.5) -> CameraFrame | None:
        cam = self.get_active()
        frame = cam.read_frame(timeout_s=timeout_s)
        if frame is not None:
            self._read_count += 1
        return frame

    def stop_all(self) -> None:
        for cam in self._cameras.values():
            cam.stop()

    def stats(self) -> dict[str, object]:
        return {
            "active_camera": self._active_name,
            "frames_delivered": self._read_count,
            "cameras": {name: cam.stats() for name, cam in self._cameras.items()},
        }
