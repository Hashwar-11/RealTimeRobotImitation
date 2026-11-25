# Real-Time Human-to-Humanoid Motion Imitation (Unitree G1)

Single-webcam **upper-body + Dex3-1 hand** real-time imitation pipeline targeting the **Unitree G1 (29-DoF + 14-DoF hands)** in **MuJoCo**, built with MediaPipe Tasks, One-Euro temporal smoothing, damped least-squares Jacobian IK, and kinematic safety limits.

## Architecture

```text
Webcam / Video (OpenCV)
  ↓
MediaPipe Tasks (PoseLandmarker 33-pt 3D + HandLandmarker 21-pt 3D x2)
  ↓
Body-Space Frame Normalization + Unitree G1 Arm Scaling
  ↓
Damped Least-Squares MuJoCo Jacobian IK (4-DoF arms) + Waist/Wrist/Dex3 Finger Retargeting (31 DoF total)
  ↓
One-Euro Smoothing + Safety Filter (Joint Limits, Velocity & Acceleration Clamping)
  ↓
MuJoCo Unitree G1 Simulation + Side-by-Side Live HUD (FPS, Latency, IK Error, Limit Warnings)
  ↓
Optional `.npz` Synchronized Trajectory Dataset Export (for Phase 2 Kaggle Residual-Correction Training)
```

## Controlled Unitree G1 Joints (31 DoF)

- **Waist / Torso (3 DoF):** `waist_yaw`, `waist_roll`, `waist_pitch`
- **Arms (14 DoF):** bilateral `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`, `wrist_roll`, `wrist_pitch`, `wrist_yaw`
- **Dex3-1 Hands (14 DoF):** bilateral `thumb_0/1/2`, `index_0/1`, `middle_0/1`

## Quick Start

### 1. Live Webcam Demo (Side-by-Side Human + Unitree G1)

```bash
uv run humanoid-imitate
```

Useful flags:
- `--camera 0` — choose webcam index
- `--no-mirror-robot` — anatomical left=left mapping (default is mirror mode)
- `--camera-preset front_34|front|closeup_upper|side` — initial MuJoCo viewpoint
- `--no-hands` — disable hand landmark detection for higher FPS on slow CPUs
- `--output-video outputs/demo.mp4` — record the side-by-side demo video
- `--save-trajectory outputs/session.npz` — export paired `(human_pose_3d, q_target, q_actual, ik_error_m, occlusion_flag)` arrays for Phase 2 Kaggle training

### Interactive Keyboard Controls

| Key | Action |
|---|---|
| `c` | Cycle MuJoCo camera viewpoint (`front_34`, `front`, `closeup_upper`, `side`) |
| `m` | Toggle Mirror vs Anatomical mode |
| `r` | Start / stop recording `.npz` trajectory dataset into `outputs/` |
| `q` / `ESC` | Quit and print session evaluation summary |

### 2. Run on a Pre-Recorded Video

```bash
uv run humanoid-imitate --video path/to/clip.mp4 --output-video outputs/retargeted.mp4
```

### 3. Run Synthetic Motion Smoke Demo (No Webcam Needed)

```bash
uv run humanoid-imitate --synthetic --headless --max-frames 150 --output-video outputs/synthetic_demo.mp4
```

## Running Tests

```bash
uv run pytest -v
```
# RealTimeRobotImitation
