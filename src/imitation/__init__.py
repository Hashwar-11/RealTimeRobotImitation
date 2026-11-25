"""Real-time human-to-humanoid motion imitation package."""

import os
import sys

# MuJoCo reads MUJOCO_GL at import time. Default to EGL on Linux for reliable
# offscreen rendering across Wayland, X11, and headless environments.
if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

__all__ = [
    "filters",
    "metrics",
    "perception",
    "retargeting",
    "sim",
    "visualization",
]
