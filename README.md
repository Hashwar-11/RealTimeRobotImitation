# Real-Time Synchronous Humanoid Mimicking & Force-Aware Grasp Learning (Revo 5-Finger)

A real-time, single-camera **Human-to-Humanoid Synchronous Motion Imitation and Force-Aware Grasp Learning** system targeting a **Revo 5-Finger Dexterous Humanoid (39 Upper-Body & Hand DoF + Welded Standing Base)** in **MuJoCo**.

Built to run at **real-time speeds (~56 ms latency) on a standard CPU** using a laptop webcam, USB phone camera, or recorded video — with **zero future-prediction lag, zero stationary vibration, off-screen confidence gating, and 5-finger grip aperture & force (Newtons) estimation**.

---

## Project Goals

1. **Synchronous Zero-Delay Whole-Upper-Body & 5-Finger Mimicking:**
   Mirror a human operator's torso, shoulders, elbows, wrists, and all **5 fingers per hand** (`thumb`, `index`, `middle`, `ring`, `pinky`) synchronously in real time without shaking, phase lag, or predicting/guessing unperformed future moves.
2. **Rock-Solid Standing & Off-Screen Immunity:**
   Keep the humanoid 100% upright and stable on a welded standing base, and prevent off-screen or low-confidence camera keypoints (e.g., arms resting below the webcam frame) from causing random robot movement or drift.
3. **Force-Aware Grasp & Manipulation Learning:**
   Measure and record **how** a human grabs an object — capturing not only the 39 joint angles, but also the **Grip Closure Aperture (`0%`–`100%`)** and **Per-Finger Impedance Squeeze Force (in Newtons)** across all 10 fingers into synchronized `.npz` datasets for downstream imitation learning.
4. **Accessible Hardware (No Expensive MoCap Suit or RTX 4090 Required):**
   Achieve smooth, sub-centimeter Inverse Kinematics accuracy (`~0.5 cm` IK error) from a single standard webcam or smartphone camera on CPU.

---

## End-to-End Pipeline Architecture

```text
Live Webcam / Phone USB or IP Camera / Video File (OpenCV + Background Zero-Lag Frame Reader)
  │
  ▼
1. Synchronous 3D Perception & Off-Screen Boundary Gate (src/imitation/perception.py)
   ├── Downscaled contiguous RGB inference (256px width) + Interleaved Hand Stride
   ├── MediaPipe PoseLandmarker (33-pt 3D body) + HandLandmarker (21-pt 3D x 2 hands)
   ├── Off-Screen Image Border Gate (penalizes landmarks outside x ∈ [0.03, 0.97], y ∈ [0.02, 0.94])
   └── Pre-Filter Low-Confidence Freeze + High-Beta One-Euro Landmark Stabilizer (beta = 0.45–0.50)
  │
  ▼
2. Confidence-Gated Kinematic Retargeting & 5-Finger Synergy (src/imitation/retargeting.py)
   ├── Gravity-Stabilized Torso Basis (locks waist pitch/roll upright when hips are off-screen)
   ├── Confidence-Weighted Damped Least-Squares Jacobian IK (w_elbow, w_wrist scaled by vis²)
   ├── Per-Arm Low-Confidence Freeze (≤15 frames) & Smooth Neutral Relaxation (>15 frames off-screen)
   ├── Continuous Unwrapped Wrist Orientation (roll, pitch, yaw with 0.12 rad/frame step limiter)
   └── Revo 5-Finger Retargeting (22 DoF) with HaMeR/MANO-inspired Tendon & Neighbor Synergy
  │
  ▼
3. Anti-Vibration Joint Safety Filter (src/imitation/filters.py)
   ├── Fast-Response One-Euro Joint Filter (min_cutoff = 0.85 Hz, beta = 0.55)
   ├── Stationary Micro-Tremor Deadband (0.008 rad)
   └── Physical Joint Limit, Velocity (8.0 rad/s), and Acceleration (60.0 rad/s²) Clamping
  │
  ▼
4. MuJoCo Simulation, Binocular Head Vision & 5-Finger Force Sensing (src/imitation/sim.py)
   ├── Option A Welded Standing Base (pelvis & legs locked upright at z = 0.79m; zero collapse/drift)
   ├── 5-Finger Impedance Squeeze Force Model (Newtons per finger + total hand grip force up to ~65 N)
   ├── Optional Binocular Egocentric Stereo Head Cameras (ego_left_cam | ego_right_cam PIP view)
   └── Side-by-Side Live Telemetry HUD (FPS, Latency, IK Error, Grip %, Force in N, Warnings)
  │
  ▼
5. Force-Aware Trajectory Dataset Recorder (src/imitation/metrics.py)
   └── Exports synchronized `.npz` datasets:
       (timestamps, human_pose_3d, q_target, q_actual, grip_aperture, finger_forces_n, ik_error_m, occlusion_flag)
```

---

## Core Techniques & Engineering Highlights

### 1. Low-Confidence & Off-Screen Immunity (3-Stage Remedy)
* **Image-Border & Presence Gating:** Single-camera pose estimators hallucinate coordinates when wrists or hips drop below the bottom edge of the webcam. We combine `min(visibility, presence)` with a 2D image-border check and freeze low-confidence 3D points *before* filtering.
* **Per-Arm Freeze-Then-Relax:** If an arm leaves the camera view (`confidence < 0.45`), the robot holds its last valid pose for `0.5 s` (15 frames) and then smoothly glides back to a relaxed resting posture at its side.
* **Hip-Off-Screen Waist Lock:** When hips are not visible in upper-body webcam shots (`hip_conf < 0.55`), `waist_pitch` and `waist_roll` lock upright (`0.0 rad`) while `waist_yaw` tracks the visible 3D shoulder line.

### 2. Zero-Delay, Zero-Vibration Synchronous Tracking
* **No Future Extrapolation:** The robot never guesses or predicts unperformed moves.
* **High-Beta One-Euro + Deadband:** By pairing a low `min_cutoff` (`0.85 Hz`) and a `0.008 rad` stationary deadband with a high velocity-scaling `beta` (`0.50–0.55`), the robot locks completely still when you stop moving, yet reacts instantaneously with zero phase lag when you move fast.

### 3. Revo 5-Finger Dexterous Hand Synergy & Impedance Force Sensing
* **22 Hand DoF (11 DoF per hand):** Full 5-finger articulation (`thumb_0/1/2`, `index_0/1`, `middle_0/1`, `ring_0/1`, `pinky_0/1`) in [g1_with_revo_hands.xml](assets/unitree_g1/g1_with_revo_hands.xml).
* **Anatomical Tendon & Neighbor Coupling:** Couples distal (`PIP/DIP`) and proximal (`MCP`) finger joints along human flexor tendon ratios and blends a 20% neighbor synergy prior onto the ring and pinky fingers so self-occluded fingers curl cohesively.
* **Grip Aperture (%) & Squeeze Force (Newtons):** Computes real-time grip closure (`0%` open $\to$ `100%` closed fist/pinch) and per-finger impedance squeeze force ($F_i = K_i \cdot \Delta q_i^{1.35}$ in Newtons, with opposing-thumb gating) so recorded demonstrations capture both **grasp geometry** and **applied grip force**.

---

## Controlled Humanoid Joints (39 Upper-Body & Hand DoF + Locked Standing Base)

| Group | DoF | Joint Names |
|---|---|---|
| **Standing Base & Legs** | Locked | Welded upright standing keyframe (`pelvis` at `z = 0.79 m`, 12 leg joints locked) |
| **Waist / Torso** | 3 DoF | `waist_yaw_joint`, `waist_roll_joint`, `waist_pitch_joint` |
| **Arms & Wrists** | 14 DoF | Bilateral `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`, `wrist_roll`, `wrist_pitch`, `wrist_yaw` |
| **Revo 5-Finger Hands** | 22 DoF | Bilateral `thumb_0/1/2` (3 DoF), `index_0/1` (2 DoF), `middle_0/1` (2 DoF), `ring_0/1` (2 DoF), `pinky_0/1` (2 DoF) |

---

## Quick Start

### 1. Live Webcam Mimicking (Default)
```bash
uv run humanoid-imitate
```

### 2. Connect Your Smartphone Camera (Higher FPS & Better Lighting)
* **Android 14+ USB Webcam / V4L2 Loopback:**
  ```bash
  uv run humanoid-imitate --camera 2
  ```
* **IP Webcam / DroidCam App (over USB Tethering or Wi-Fi at `640x480`):**
  ```bash
  uv run humanoid-imitate --video http://192.168.1.5:8080/video
  ```

### 3. Run on a Pre-Recorded Video & Export Force-Aware `.npz` Dataset
```bash
uv run humanoid-imitate --video Videos/input1.mp4 --output-video outputs/input1_retargeted.mp4 --save-trajectory outputs/input1_traj.npz
```

### Interactive Keyboard Controls
| Key | Action |
|---|---|
| `c` | Cycle 3D MuJoCo camera viewpoint (`front_34`, `front`, `closeup_upper`, `side`) |
| `m` | Toggle **Mirror Mode** vs. **Anatomical Mode** |
| `e` | Toggle **Binocular Egocentric Stereo Head-Camera PIP** overlay (`L \| R`) |
| `r` | Start / stop recording `.npz` trajectory dataset (poses, joints, grip %, 10-finger forces in N) |
| `q` / `ESC` | Quit and print session evaluation summary |

---

## Recorded `.npz` Dataset Schema (For Grasp & Imitation Learning)

Each `.npz` file saved via `r` or `--save-trajectory` contains:
* `timestamps` — `(N,)` frame timestamps in seconds
* `human_pose_3d` — `(N, 33, 3)` filtered 3D human body keypoints in meters
* `q_target` — `(N, 39)` raw IK + retargeted joint angles in radians
* `q_actual` — `(N, 39)` safety-filtered joint angles applied to the robot
* `grip_aperture` — `(N, 2)` `[left_grip_ratio, right_grip_ratio]` in `[0.0, 1.0]`
* `finger_forces_n` — `(N, 10)` per-finger applied squeeze forces `[L_thumb..L_pinky, R_thumb..R_pinky]` in Newtons (`N`)
* `ik_error_m` — `(N,)` mean bilateral wrist IK position error in meters
* `occlusion_flag` — `(N,)` boolean low-confidence / occlusion indicator

---

## Running Automated Tests

```bash
uv run pytest -v
```
