# Real-Time Synchronous Humanoid Mimicking, Closed-Loop Control & Imitation Learning (Revo 5-Finger)

A modular, single-camera **Human-to-Humanoid Synchronous Motion Imitation, Closed-Loop Control, and Imitation Learning** pipeline targeting a **Revo 5-Finger Dexterous Humanoid (39 Upper-Body & Hand DoF + Welded Standing Base)** in **MuJoCo**.

Built to run at **real-time speeds (~57 ms total pipeline latency on CPU)** using a laptop webcam, USB/IP phone camera, or recorded video — featuring **uncertainty-aware 3D perception, body-frame task-space IK with singularity damping, C1 soft-deadband trajectory filtering, exact analytical critically-damped PD joint control, honest contact/grasp telemetry, offline episode replay, and Behavioral Cloning (BC) / Gymnasium RL foundations**.

---

## Project Goals

1. **Synchronous Zero-Delay Whole-Upper-Body & 5-Finger Mimicking:**
   Mirror a human operator's torso, shoulders, elbows, wrists, and all **5 fingers per hand** (`thumb`, `index`, `middle`, `ring`, `pinky`) synchronously in real time without shaking, phase lag, or predicting unperformed future moves.
2. **Rock-Solid Standing & Uncertainty/Occlusion Immunity:**
   Keep the humanoid 100% upright on a welded Option A standing base, while physiological velocity gating (`4.2 m/s`), online anatomical bone-length constraints ($\pm 20\%$), and smooth image-border confidence weighting prevent off-screen or occluded keypoints from corrupting robot commands.
3. **Strict Modular Separation of Concerns:**
   Decouple perception, retargeting, trajectory generation, closed-loop control, and MuJoCo physics execution so every stage exposes well-defined inputs/outputs and tracks desired (`q_target`), filtered (`q_filtered`), and actual achieved (`q_actual`) states independently.
4. **Honest Grasp, Impedance Proxy & MuJoCo Contact Telemetry:**
   Clearly distinguish **kinematic grip closure ratios (`0%`–`100%`)**, **virtual spring-tendon impedance proxies (`N`)**, and **real simulated MuJoCo solver contact forces (`mj_collision` + `mj_contactForce`)**, plus opposing-thumb, grasp stability, and slip detection.
5. **Reproducible Evaluation, Offline Episode Replay & Imitation Learning:**
   Record validated `.npz` episodes with full perception/control telemetry, replay episodes offline without a camera, generate 4-panel trajectory audit plots (`Desired IK vs. Filtered vs. Actual Robot Joints`), train supervised **Behavioral Cloning (Linear Ridge + 2-Layer ReLU MLP)** policies, and expose a modular **Gymnasium RL environment**.

---

## Modular End-to-End Pipeline Architecture

```text
Live Webcam / Phone USB or IP Camera / Video File / Recorded .npz Episode Replay
  │  (Event-driven _LatestCameraReader + presentation timestamps)
  ▼
1. Human Perception & State Estimation (src/imitation/perception.py)
   ├── Contiguous downscaled RGB inference (256px width) + interleaved HandLandmarker stride
   ├── Exposes: 3D position, confidence, visibility, timestamp, tracking_valid, pose_uncertainty_m
   ├── Smooth C1 image-border confidence ramp + anatomical bone-length EMA clamping (±20%)
   └── Physiological velocity outlier rejection (4.2 m/s body, 2.8 m/s fingers) + adaptive One-Euro
  │
  ▼
2. Task-Space Retargeting & Prioritized IK (src/imitation/retargeting.py)
   ├── Gravity-stabilized torso basis (locks waist pitch/roll upright when hips drop below frame)
   ├── Body-frame wrist orientation (_estimate_wrist_angles_in_body_frame) fusing Pose + 21-pt Hand palm plane
   ├── Confidence-weighted Damped Least-Squares IK with manipulability-adaptive singularity damping
   ├── Smooth cubic joint-limit barrier gradient + per-arm freeze (≤15 frames) & neutral relaxation
   └── Revo 5-Finger Retargeting (22 DoF) with flexor tendon coupling & neighbor finger synergy
  │
  ▼
3. Trajectory Generation & C1 Safety Filter (src/imitation/filters.py)
   ├── Confidence-adaptive One-Euro joint filter (min_cutoff = 0.85 Hz, beta = 0.55)
   ├── C1-continuous soft-deadband shrinkage (0.008 rad micro-tremor suppression without staircase lag)
   └── Joint limit, velocity (8.0 rad/s), acceleration (60.0 rad/s²), and NaN/Inf sanitization
  │
  ▼
4. Closed-Loop Analytical PD Joint Controller (src/imitation/controller.py)
   ├── Separates desired (q_target), filtered (q_filtered), and actual achieved (q_actual, q_dot_actual) states
   ├── Exact analytical matrix-exponential integration of critically-damped 2nd-order actuator dynamics
   │   (unconditionally stable for any dt > 0 and natural frequency ω, zero overshoot)
   └── Per-joint torque limit enforcement, saturation ratio tracking, and tracking RMSE telemetry
  │
  ▼
5. MuJoCo Execution, Collision Inspection & Grasp Telemetry (src/imitation/sim.py)
   ├── Option A Welded Standing Base (pelvis & legs locked upright at z = 0.793 m; zero collapse/drift)
   ├── Real MuJoCo collision inspection (mj_collision + mj_contactForce) & self-collision counting
   ├── Separated grasp metrics: kinematic grip ratio, virtual impedance proxy (N), simulated contact force (N)
   ├── Opposing-thumb detection, temporal grasp stability counter, and slip detection
   └── Optional Binocular Egocentric Stereo Head Cameras (ego_left_cam | ego_right_cam PIP view)
  │
  ▼
6. Quantitative Evaluation, Episode Replay & Imitation Learning
   ├── src/imitation/metrics.py            : Per-stage latencies, RMSE, jitter, jerk, 4-panel trajectory plots, .npz validation
   ├── src/imitation/imitation_learning.py : Supervised Behavioral Cloning (Linear Ridge baseline + 2-Layer ReLU MLP)
   └── src/imitation/rl_env.py             : Gymnasium-compatible HumanoidImitationRLEnv with decomposed rewards
```

---

## Controlled Humanoid Joints (39 Upper-Body & Hand DoF + Welded Standing Base)

| Group | DoF | Joint Names |
|---|---|---|
| **Standing Base & Legs** | Locked | Welded upright standing keyframe (`pelvis` at `z = 0.793 m`, 12 leg joints locked) |
| **Waist / Torso** | 3 DoF | `waist_yaw_joint`, `waist_roll_joint`, `waist_pitch_joint` |
| **Arms & Wrists** | 14 DoF | Bilateral `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`, `wrist_roll`, `wrist_pitch`, `wrist_yaw` |
| **Revo 5-Finger Hands** | 22 DoF | Bilateral `thumb_0/1/2` (3 DoF), `index_0/1` (2 DoF), `middle_0/1` (2 DoF), `ring_0/1` (2 DoF), `pinky_0/1` (2 DoF) |

---

## Reproducible Benchmark Results (`Videos/input1.mp4`, 139 Frames on CPU)

Measured via deterministic video playback (`uv run humanoid-imitate --video Videos/input1.mp4 --headless`):

| Metric | Measured Value | Notes |
|---|---|---|
| **Frames Processed** | `139` (`100%` valid) | True video presentation timestamps (`dt = 40.0 ms` @ 25 FPS) |
| **End-to-End Pipeline Latency** | `57.50 ms` | Includes MediaPipe Pose + Hand, DLS IK, Controller, MuJoCo & HUD render |
| **Bilateral Wrist IK Position Error** | `0.49 cm` (`0.0049 m`) | Task-space damped least-squares IK with singularity damping |
| **Controller Tracking RMSE (`q_filtered` vs `q_actual`)** | `0.0021 rad` | Exact analytical critically-damped 2nd-order PD integration |
| **Stationary Jitter (Joint Velocity Std)** | `0.00291 rad` | C1 soft-deadband (`0.008 rad`) + confidence-adaptive One-Euro filter |
| **Average Joint Jerk** | `104.10 rad/s³` | Eliminated explicit-Euler oscillation and wall-clock `dt` distortion |
| **Kinematic Feasibility Rate** | `100.0 %` | Zero joint-limit violations across all 39 DoF |
| **Supervised BC Validation (`Linear Ridge` / `2-Layer MLP`)** | `0.0486 rad` / `0.0447 rad` | Outperforms noisy raw frame-by-frame IK (`0.1330 rad` vs smooth target) |

---

## Quick Start & CLI Workflows

### 1. Live Webcam Mimicking (Default)
```bash
uv run humanoid-imitate
```

### 2. Connect Your Smartphone Camera (USB or Wi-Fi IP Stream)
* **Android 14+ USB Webcam / V4L2 Loopback:**
  ```bash
  uv run humanoid-imitate --camera 2
  ```
* **IP Webcam / DroidCam App:**
  ```bash
  uv run humanoid-imitate --video http://192.168.1.5:8080/video
  ```

### 3. Run on Video, Export Validated `.npz` Episode & Generate 4-Panel Audit Plot
```bash
uv run humanoid-imitate \
  --video Videos/input1.mp4 \
  --output-video outputs/input1_retargeted.mp4 \
  --save-trajectory outputs/input1_traj.npz \
  --plot-trajectory outputs/trajectory_audit_plot.png
```

### 4. Offline Episode Replay (Debug Retargeting & Control Without a Camera)
```bash
uv run humanoid-imitate \
  --replay-episode outputs/input1_traj.npz \
  --plot-trajectory outputs/replay_audit_plot.png
```

### 5. Train & Evaluate Supervised Behavioral Cloning (BC) Policy
```bash
uv run humanoid-imitate \
  --train-bc outputs/input1_traj.npz \
  --bc-policy outputs/bc_policy.npz
```

### 6. Run the 15-Scenario Automated Motion Reliability Benchmark (No Webcam Required)
```bash
uv run humanoid-imitate \
  --run-benchmark \
  --benchmark-json outputs/motion_reliability_benchmark.json \
  --benchmark-csv outputs/motion_reliability_benchmark.csv \
  --benchmark-report outputs/motion_reliability_benchmark.md
```

### Interactive Keyboard Controls
| Key | Action |
|---|---|
| `c` | Cycle 3D MuJoCo camera viewpoint (`front_34`, `front`, `closeup_upper`, `side`) |
| `m` | Toggle **Mirror Mode** vs. **Anatomical Mode** |
| `e` | Toggle **Binocular Egocentric Stereo Head-Camera PIP** overlay (`L \| R`) |
| `r` | Start / stop recording `.npz` episode dataset |
| `q` / `ESC` | Quit and print quantitative session evaluation summary |

---

## Synchronized `.npz` Episode Schema

Each `.npz` file saved via `r` or `--save-trajectory` is automatically validated by `TrajectoryRecorder.validate_episode()` and contains:
* `timestamps` — `(N,)` monotonic presentation timestamps in seconds
* `sample_valid` — `(N,)` boolean validity mask (rejects corrupted/occluded frames during BC training)
* `human_pose_3d` — `(N, 33, 3)` filtered 3D human body keypoints in meters
* `human_pose_vis` — `(N, 33)` per-landmark effective confidence in `[0, 1]`
* `left_hand_3d`, `right_hand_3d` — `(N, 21, 3)` 3D hand landmarks in meters
* `q_target` — `(N, 39)` desired raw IK + retargeted joint targets in radians
* `q_filtered` — `(N, 39)` C1 safety-filtered trajectory targets in radians
* `q_actual` — `(N, 39)` actual achieved robot joint positions from closed-loop PD controller
* `q_dot_actual` — `(N, 39)` actual achieved joint velocities in `rad/s`
* `grip_aperture` — `(N, 2)` `[left_grip_ratio, right_grip_ratio]` in `[0.0, 1.0]`
* `finger_forces_n` — `(N, 10)` virtual spring-tendon impedance proxy `[L_thumb..L_pinky, R_thumb..R_pinky]` (`N`)
* `simulated_contact_forces_n` — `(N, 2)` real MuJoCo solver contact forces `[left_contact_n, right_contact_n]` (`N`)
* `ik_error_m` — `(N,)` mean bilateral wrist IK position error in meters
* `tracking_rmse_rad` — `(N,)` closed-loop controller tracking RMSE in radians
* `occlusion_flag` — `(N,)` boolean low-confidence / occlusion indicator
* `joint_names` — `(39,)` controlled joint name array
* `task_label` — string episode task metadata

---

## Running Automated Unit, Stress & Integration Tests

```bash
uv run pytest -v
```
