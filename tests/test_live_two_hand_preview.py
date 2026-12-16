"""Unit tests for `--show` live preview overlay, CLI parsing, and cleanup in `run_live_two_hand_validation.py`."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_live_two_hand_validation as runner  # noqa: E402
from imitation.perception import HandObservation, PerceptionResult  # noqa: E402


def _make_hand(side: str, *, cx: float, cy: float, is_fresh: bool) -> HandObservation:
    pts2 = np.zeros((21, 3), dtype=np.float64)
    for k in range(21):
        pts2[k, 0] = cx + 0.015 * np.cos(k * 0.4)
        pts2[k, 1] = cy + 0.020 * np.sin(k * 0.4)
    return HandObservation(
        handedness=side,
        landmarks_2d=pts2,
        landmarks_3d=np.zeros((21, 3), dtype=np.float64),
        score=0.92,
        timestamp=1.0,
        is_fresh=is_fresh,
        tracking_valid=True,
    )


def test_parse_args_defaults_and_show_flag() -> None:
    """Default invocation leaves `--show` False; passing `--show` and options enables preview."""
    d_args = runner.parse_args([])
    assert d_args.show is False
    assert d_args.camera == 0
    assert d_args.duration == 60.0
    assert d_args.probe_seconds == 0.0
    assert d_args.render_stride == 2

    s_args = runner.parse_args(["--show", "--duration", "15", "--camera", "1", "--render-stride", "3"])
    assert s_args.show is True
    assert s_args.duration == 15.0
    assert s_args.camera == 1
    assert s_args.render_stride == 3


def test_render_live_preview_frame_overlays_and_out_of_frame_warning() -> None:
    """Preview overlay annotates detected hands and displays red warning bar when hands leave frame."""
    base = np.zeros((480, 640, 3), dtype=np.uint8)

    # Case 1: Both hands in-frame (left fresh, right held) -> no red bottom warning bar
    obs_both = PerceptionResult(
        pose_detected=False,
        pose_2d=None,
        pose_3d=None,
        pose_visibility=None,
        left_hand=_make_hand("left", cx=0.30, cy=0.55, is_fresh=True),
        right_hand=_make_hand("right", cx=0.70, cy=0.55, is_fresh=False),
        occlusion_warning=False,
        timestamp=2.5,
        left_hand_in_frame=True,
        right_hand_in_frame=True,
    )
    img_both = runner.render_live_preview_frame(base, obs_both, fps=15.4, elapsed_s=2.5, duration_s=60.0)
    assert img_both.shape == (480, 640, 3)
    assert np.any(img_both > 0)
    # Bottom warning strip stays unlit when both hands are in-frame
    assert int(np.max(img_both[465, 320])) == 0

    # Case 2: Both hands outside frame -> draws red warning banner safely without landmarks
    obs_none = PerceptionResult(
        pose_detected=False,
        pose_2d=None,
        pose_3d=None,
        pose_visibility=None,
        left_hand=None,
        right_hand=None,
        occlusion_warning=False,
        timestamp=3.0,
        left_hand_in_frame=False,
        right_hand_in_frame=False,
    )
    img_none = runner.render_live_preview_frame(base, obs_none, fps=14.0, elapsed_s=3.0, duration_s=60.0)
    b, g, r = img_none[465, 500]
    assert int(r) >= 180 and int(b) < 60 and int(g) < 60


def test_preview_window_headless_noop_and_q_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Headless mode never calls GUI APIs; active preview exits cleanly on 'q' and cleans up on errors."""
    calls: list[str] = []

    monkeypatch.setattr(cv2, "imshow", lambda win, img: calls.append(f"imshow:{win}"))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda win, prop: 1.0)
    monkeypatch.setattr(cv2, "destroyWindow", lambda win: calls.append(f"destroy:{win}"))

    # 1. Headless mode (--show omitted)
    headless = runner._PreviewWindow(enabled=False)
    assert headless.show(np.zeros((10, 10, 3), dtype=np.uint8)) is False
    headless.close()
    assert calls == []

    # 2. Active preview stopped cleanly by 'q'
    monkeypatch.setattr(cv2, "waitKey", lambda delay=1: ord("q"))
    active = runner._PreviewWindow(enabled=True)
    should_stop = active.show(np.zeros((10, 10, 3), dtype=np.uint8))
    assert should_stop is True
    assert active.stopped_by_user is True
    active.close()
    active.close()  # Idempotent second close must not re-destroy
    assert calls.count(f"destroy:{runner._PreviewWindow.WINDOW_NAME}") == 1

    # 3. Cleanup in try/finally executes on unexpected runtime errors
    calls.clear()
    monkeypatch.setattr(cv2, "waitKey", lambda delay=1: 0)
    err_win = runner._PreviewWindow(enabled=True)
    try:
        assert err_win.show(np.zeros((10, 10, 3), dtype=np.uint8)) is False
        raise RuntimeError("simulated loop failure")
    except RuntimeError:
        pass
    finally:
        err_win.close()
    assert err_win.closed is True
    assert f"destroy:{runner._PreviewWindow.WINDOW_NAME}" in calls
