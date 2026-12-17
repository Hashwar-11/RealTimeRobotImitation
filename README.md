# Real-Time Synchronous Humanoid Mimicking, Closed-Loop Control & Structured Demonstration Dataset Pipeline (Revo 5-Finger)

A modular, single-camera **Human-to-Humanoid Synchronous Motion Imitation, Feedback-Aware Closed-Loop Control, Automated Motion Reliability Benchmarking, and Versioned Demonstration Dataset Pipeline** targeting a **Revo 5-Finger Dexterous Humanoid (39 Upper-Body & Hand DoF + Welded Standing Base)** in **MuJoCo**.

Built to run at **real-time speeds (~56 ms total pipeline latency on CPU)** using a laptop webcam, USB/IP phone camera, or recorded video — featuring **uncertainty-aware 3D perception, body-frame task-space IK with singularity damping, online jerk-constrained adaptive trajectory generation with an independent safety supervisor, feedback-aware PD + velocity-feedforward joint control, honest contact/grasp telemetry, a 15-scenario automated motion reliability benchmark, and a Schema v2.0 demonstration dataset & quality pipeline**.

---

## Project Goals

1. **Synchronous Zero-Delay Whole-Upper-Body & 5-Finger Mimicking:**
   Mirror a human operator's torso, shoulders, elbows, wrists, and all **5 fingers per hand** (`thumb`, `index`, `middle`, `ring`, `pinky`) synchronously in real time without shaking, phase lag, or predicting unperformed future moves.
2. **Rock-Solid Standing & Uncertainty/Occlusion Immunity:**
   Keep the humanoid 100% upright on a welded Option A standing base, while physiological velocity gating (`4.2 m/s`), online anatomical bone-length constraints ($\pm 20\%$), and smooth image-border confidence weighting prevent off-screen or occluded keypoints from corrupting robot commands.
3. **Adaptive Trajectory Generation & Feedback-Aware Control:**
   Maintain a continuous 3rd-order reference trajectory state `(q_ref, v_ref, a_ref, j_ref)`, classify genuine fast human motion vs. implausible target discontinuities, enforce independent position/velocity/acceleration/jerk/numerical safety bounds via `SafetySupervisor`, and track references with a MuJoCo-synchronized velocity-feedforward PD controller.
4. **Honest Grasp, Impedance Proxy & MuJoCo Contact Telemetry:**
   Clearly distinguish **kinematic grip closure ratios (`0%`–`100%`)**, **virtual spring-tendon impedance proxies (`N`)**, and **real simulated MuJoCo solver contact forces (`mj_collision` + `mj_contactForce`)**, plus opposing-thumb, grasp stability, and slip detection.
5. **Structured Demonstration Dataset & Quality Pipeline (Schema v2.0):**
   Capture 36 synchronized perception, IK, trajectory reference, controller command, and simulator measurement signals with a full recording lifecycle (`start`, `pause`, `resume`, `stop`, `save`, `discard`), strict schema validation, explainable quality scoring (`accepted`, `review_required`, `rejected`), multi-episode manifest curation, 6-panel replay plots, and reproducible ML-ready export.

---

## Modular End-to-End Pipeline Architecture

```text
Live Webcam / Phone USB or IP Camera / Video File / Recorded .npz Episode Replay
  │  (Event-driven _LatestCameraReader + presentation timestamps)
  ▼
1. Human Perception & State Estimation (src/imitation/perception.py)
   ├── Contiguous downscaled RGB inference (256px width) + interleaved HandLandmarker stride
   ├── Exposes: 3D position, 2D normalized coords, confidence, visibility, timestamp, tracking_valid, pose_uncertainty_m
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
3. Online Adaptive Trajectory Generator & Safety Supervisor (src/imitation/trajectory.py)
   ├── Maintains continuous 3rd-order reference state (q_ref, v_ref, a_ref, j_ref) across variable dt
   ├── Target discontinuity classifier: separates fast human motion/reversals from implausible jumps
   ├── Two-stage confidence degradation: Stage A hold (≤0.5s) -> Stage B neutral_relax (>0.5s) -> smooth recovery ramp
   └── Independent SafetySupervisor: lookahead braking envelope, vel/acc/jerk limits, anti-windup leash, NaN sanitization
  │
  ▼
4. Feedback-Aware Analytical PD + Velocity Feedforward Controller (src/imitation/controller.py)
   ├── Retrieves actual simulated MuJoCo state (q_sim, q_dot_sim) via sim.get_controlled_state()
   ├── Exact analytical critically-damped 2nd-order integration with velocity feedforward (feedforward_vel_gain=0.82)
   └── Enforces MuJoCo actuator forcerange torque limits, saturation acceleration ceilings, and tracking RMSE telemetry
  │
  ▼
5. MuJoCo Execution, Collision Inspection & Grasp Telemetry (src/imitation/sim.py)
   ├── Option A Welded Standing Base (pelvis & legs locked upright at z = 0.793 m; zero collapse/drift)
   ├── Real MuJoCo collision inspection (mj_collision + mj_contactForce) & self-collision counting
   ├── Separated grasp metrics: kinematic grip ratio, virtual impedance proxy (N), simulated contact force (N)
   └── Optional Binocular Egocentric Stereo Head Cameras (ego_left_cam | ego_right_cam PIP view)
  │
  ▼
6. Automated Reliability Benchmarking, Dataset Curation, Imitation Policies & Validation
   ├── src/imitation/benchmark.py          : 15-scenario deterministic motion reliability benchmark (JSON/CSV/MD)
   ├── src/imitation/dataset.py            : Hardened Schema v2.0 validator, 5-pillar quality assessor & atomic staging export
   ├── src/imitation/analytics.py          : Dataset Readiness Audit, source-session & sub-sequence leakage grouping, per-partition 3D hand coverage & 6-panel dashboard
   ├── src/imitation/metrics.py            : Lifecycle TrajectoryRecorder (start/pause/resume/stop/save/discard) & 6-panel plots
   ├── src/imitation/imitation_learning.py : Behavior Cloning v1 (84-D single-frame ReLU MLP + linear skip)
   ├── src/imitation/temporal_bc.py        : Temporal Behavior Cloning v2 (K=4 causal TCN, 110-D window, exponential hand-persistence decay)
   ├── src/imitation/policy_benchmark.py   : 12-scenario comparative policy robustness & recovery benchmark
   ├── src/imitation/hand_diagnostics.py   : 5-seed reset-isolated hand jitter diagnosis & stabilization benchmark
   ├── src/imitation/webcam_validation.py  : Real-world webcam validation recorder, SHA-256 parity multi-policy replay & session-lineage leakage guard
   └── src/imitation/rl_env.py             : Gymnasium-compatible HumanoidImitationRLEnv with decomposed rewards
```

---

## Complete Step-by-Step Pipeline Reference (Inputs, Algorithms, Functions & Outputs)

The end-to-end synchronous imitation loop runs inside `main()` in `src/imitation/app.py`. The handoff between **MediaPipe** and **Retargeting** happens in two direct calls:

```python
obs = tracker.process(frame_bgr, timestamp_ms=int(timestamp * 1000.0), mirrored=mirrored)
retarget_res = retargeter.retarget(obs)
```

### Built-In Libraries vs. Custom Algorithms

| Pipeline Component | Built-In Package / Pretrained Model | What We Implemented in `src/` |
|---|---|---|
| **Camera Capture** | `opencv-python` (`cv2.VideoCapture`, `cv2.flip`) | `_LatestCameraReader` (`src/imitation/app.py`) drops buffered frames for low latency |
| **Raw Landmark Detection** | Google `mediapipe` (`PoseLandmarker` + `HandLandmarker`) | Calls `.detect_for_video()` inside `PoseHandTracker.process()` (`src/imitation/perception.py`) |
| **Middle Bridge (Cleaning Points)** | *No built-in library* (`numpy` math) | **`OneEuroFilter.filter()`** (`src/imitation/filters.py`), **`_enforce_anatomical_consistency_and_outlier_gate()`**, **`_HandIdentityTracker`**, **`_HandStabilizer`**, **`compute_palm_basis_3d()`** |
| **Retargeting & Finger Bending** | *No built-in retargeting library* (`mujoco.mj_jacBody` + `np.linalg.svd`) | **`_joint_bend_angle()`** (2-vector dot product + `arccos`), **`_finger_curl_pair()`**, **`_compute_revo_5finger_hand_joints()`**, **SVD Damped Least-Squares IK**, **`_smooth_hand_update()`**, **`_HandContinuityStateMachine`** |
| **Trajectory Safety & PD Control** | *No built-in controller library* | `AdaptiveTrajectoryGenerator`, `SafetySupervisor`, analytical `JointPDController` |
| **Physics Simulation** | DeepMind `mujoco` (`mj_kinematics`, `mj_collision`, `mj_contactForce`, `mj_step`) | `UnitreeG1Simulator` (`src/imitation/sim.py`) & `MuJoCoDynamicRobotBackend` (`src/robot/mujoco_dynamic_backend.py`) |
| **Voice Stack & Storage** | `sounddevice`, `scipy.signal`, offline `faster-whisper` (`models/whisper-tiny.en`), `np.savez_compressed` | `EnergySpectralVAD`, `capture_audio_segments()`, `NaturalLanguageCommandParser`, `CommandValidator`, `EmergencyStopController`, `VoiceCommandOverrideController`, Schema v2.0 `TrajectoryRecorder` / `EpisodeValidator` |

### Overview Dataflow Summary

| Stage | Module & Main Function | Exact Input | Core Algorithm(s) | Exact Output |
|---|---|---|---|---|
| **0. Frame Capture** | `src/imitation/app.py`<br>`_LatestCameraReader.read()` / `cv2.VideoCapture.read()` | Raw webcam / video stream | Latest-frame async reader + `cv2.flip(..., 1)` (live webcam) + monotonic timestamps | `frame_bgr: np.ndarray (H, W, 3) uint8`, `timestamp_ms: int` |
| **1. MediaPipe + Perception Bridge** | `src/imitation/perception.py`<br>`PoseHandTracker.process()` | `bgr_frame`, `timestamp_ms`, `mirrored` | MediaPipe **33-pt Pose** + **21-pt × 2 Hand** (`75` raw landmarks), C1 border weights, `4.2 m/s` velocity & `±20%` bone-length gate, **One-Euro filter**, hand identity & palm-basis stabilization | `PerceptionResult` (`pose_3d (33,3)`, `pose_2d (33,3)`, `left_hand`/`right_hand` `HandObservation (21,3)`, `head_orientation`, `pose_uncertainty_m`) |
| **2. Retargeting & Prioritized IK** | `src/imitation/retargeting.py`<br>`UnitreeG1Retargeter.retarget()` | `obs: PerceptionResult` | Gravity-stabilized human torso basis, limb-length scaling, **Confidence-Weighted Task-Space DLS IK** with **SVD singularity damping** + **cubic limit barrier**, 3-DoF world-frame wrist orientation IK, **22-DoF Revo 5-finger curl/tendon retargeting**, fingertip clearance & self-collision guard | `RetargetResult` (`q_controlled (39,)` rad, `joint_confidence (39,)`, `ik_position_error_m`, `ik_orientation_error_rad`, `left_grip_ratio`, `right_grip_ratio`) |
| **3. Optional Voice Override (`--voice`)** | `src/imitation/voice_bridge.py`<br>`BackgroundVoiceListener` + `VoiceCommandOverrideController.apply_override()` | Live 16 kHz mic chunks + `q_desired (39,)` + `q_sim_curr (39,)` | `100 Hz` 2nd-order HPF + `EnergySpectralVAD` + `FasterWhisperRecognizer` (`tiny.en` CPU INT8) + `NaturalLanguageCommandParser` + `CommandValidator` + `EmergencyStopController` + quintic/raised-cosine gesture blend | `(q_desired (39,), voice_active, l_grip_ov, r_grip_ov)` |
| **4. Adaptive Trajectory & Safety** | `src/imitation/trajectory.py`<br>`AdaptiveTrajectoryGenerator.step()` + `SafetySupervisor` | `q_desired (39,)`, `timestamp`, `confidence (39,)`, `q_actual`, `v_actual`, `ik_error_m`, `occlusion_warning` | 3rd-order reference state `(q_ref, v_ref, a_ref, j_ref)`, discontinuity jump classifier, 2-stage confidence degradation (`hold` → `neutral_relax`), braking envelope & vel/acc/jerk limits | `TrajectoryStepResult` (`q_ref`, `v_ref`, `a_ref`, `j_ref` all `(39,)`, `degradation_mode`, limit flags) |
| **5. Closed-Loop PD Controller** | `src/imitation/controller.py`<br>`JointPDController.step()` | `q_ref (39,)`, `v_commanded (39,)`, `q_measured (39,)`, `q_dot_measured (39,)` | Exact analytical critically-damped 2nd-order PD + velocity feedforward (`ff=0.82`) + MuJoCo `forcerange` torque clamping | `ControllerStepResult` (`q_actual (39,)`, `q_dot_actual (39,)`, `q_ctrl_target (39,)`, `applied_torques_nm (39,)`, `tracking_error_rad`) |
| **6. MuJoCo Sim & Visualization** | `src/imitation/sim.py` + `visualization.py`<br>`UnitreeG1Simulator.apply_controlled_joints()` | `ctrl_res.q_actual (39,)`, `q_ctrl_target`, `left_grip_ratio`, `right_grip_ratio` | Welded Option A standing base (`z=0.793 m`), `mj_kinematics` + `mj_collision` penetration check, `mj_contactForce` query, `sim.render_bgr()`, `compose_side_by_side()` | `HandForceTelemetry`, side-by-side OpenCV HUD (`human_vis \| robot_bgr`), optional `.npz` Schema v2.0 episode |

---

### Stage 1: MediaPipe Detection & Perception Bridge (`src/imitation/perception.py`, `src/imitation/filters.py`)

**Main Function:** `PoseHandTracker.process(bgr_frame: np.ndarray, timestamp_ms: int, mirrored: bool = True) -> PerceptionResult`

- **Exact Input:**
  - `bgr_frame`: `np.ndarray` shape `(H, W, 3)`, `uint8` BGR image (resized to `256 px` width for Pose, `384 px` / `hand_inference_width` for Hands, converted to contiguous RGB `mp.Image`).
  - `timestamp_ms`: Strictly monotonic integer milliseconds (`max(timestamp_ms, last + 1)`).
  - `mirrored`: `True` for live webcam (`cv2.flip(raw_frame, 1)`), `False` for pre-recorded video.
- **What MediaPipe Detects (`75` Raw Landmarks Total When Both Hands Are Visible):**
  1. `self._pose_landmarker.detect_for_video(mp_image, ts_ms)` → **33 Pose landmarks**:
     - `raw_2d`: `(33, 3)` normalized image coordinates `[x, y, z]`.
     - `raw_3d`: `(33, 3)` hip-centered metric world coordinates in meters.
     - Upper-body anchors used downstream (`UPPER_BODY_KEYPOINTS`): `NOSE (0)`, `LEFT/RIGHT_SHOULDER (11, 12)`, `LEFT/RIGHT_ELBOW (13, 14)`, `LEFT/RIGHT_WRIST (15, 16)`, `LEFT/RIGHT_HIP (23, 24)`, plus wrist pinky/index/thumb tips (`17–22`) and eyes/ears (`2, 5, 7, 8`) for head orientation.
  2. `self._hand_landmarker.detect_for_video(mp_hand_image, ts_ms)` (sync or async `_AsyncHandWorker` every `hand_stride` frames) → **21 Hand landmarks per hand (`42` total across left + right)**:
     - `pts_2d`: `(21, 3)` normalized image coordinates; `pts_3d`: `(21, 3)` wrist-centered metric coordinates in meters (`HAND_WRIST=0`, `THUMB 1–4`, `INDEX 5–8`, `MIDDLE 9–12`, `RING 13–16`, `PINKY 17–20`).
- **Exact Functions & Algorithms Bridging Raw MediaPipe Output to Retargeting:**
  1. **Smooth Image-Border Confidence Weighting (`PoseHandTracker.process`)**: Computes `raw_conf = min(visibility, presence)` and multiplies by a smooth C1 border margin factor `border_weight` so landmarks near the frame edge fade smoothly instead of jumping.
  2. **`PoseHandTracker._enforce_anatomical_consistency_and_outlier_gate(raw_3d, pose_vis, dt)`**: Rejects pose spikes exceeding human physiological velocity (`4.2 m/s` body) and clamps arm bone lengths (`shoulder→elbow`, `elbow→wrist`, `shoulder→shoulder`) within `±20%` of an online EMA reference.
  3. **`OneEuroFilter.filter(x, t)` (`src/imitation/filters.py`) — Primary Smoothing Algorithm in the Middle**: Adaptive velocity-dependent low-pass filter (`cutoff = (min_cutoff + beta * |dx_hat|) * conf_scale`) applied independently to `pose_2d` and `cleaned_3d` — keeping stationary landmarks jitter-free at low velocity while automatically raising the cutoff during fast gestures for minimal phase lag, plus tracking `pose_uncertainty_m`.
  4. **`estimate_head_orientation(pose_3d, pose_2d, pose_vis)`**: Estimates `[yaw_rad, pitch_rad, roll_rad]` from nose/eyes/ears relative to shoulder midpoint, then filters via `_head_rpy_filter` (`OneEuroFilter`) into `HeadOrientationEstimate`.
  5. **`_HandIdentityTracker.assign(...)`** (with `_hand_bbox_2d` and `_bbox_iou`): Resolves whether each detected 21-landmark hand is anatomical `"left"` or `"right"` using MediaPipe handedness score, distance to pose wrists (`LEFT_WRIST`/`RIGHT_WRIST`), temporal continuity, and 2D bounding-box IoU overlap detection (`hands_overlapping`).
  6. **`_HandStabilizer.update_observed(...)` / `hold_current(...)`** (with `assess_hand_landmark_confidence`, `compute_palm_basis_3d`, `compute_finger_bend_angles_3d`): Rejects finger jumps (`> 2.8 m/s`), One-Euro filters the 21 3D hand landmarks, computes an orthonormal `(3, 3)` palm rotation frame `palm_basis = [x_fwd, y_lat, z_normal]`, and smoothly holds/decays hand state across brief detection gaps.
- **Exact Output (`PerceptionResult` dataclass):**
  - `pose_detected: bool`, `pose_2d: (33, 3)`, `pose_3d: (33, 3)` (meters), `pose_visibility: (33,)` in `[0, 1]`, `pose_uncertainty_m: (33,)` (meters), `left_hand: HandObservation | None`, `right_hand: HandObservation | None`, `head_orientation: HeadOrientationEstimate | None`, `occlusion_warning: bool`, `tracking_valid: bool`, `timestamp: float` (seconds).

---

### Stage 2: Task-Space Retargeting & Prioritized IK (`src/imitation/retargeting.py`)

**Main Function:** `UnitreeG1Retargeter.retarget(obs: PerceptionResult) -> RetargetResult`

- **Exact Input:** `obs: PerceptionResult` from Stage 1 (if `pose_detected=False`, gracefully holds then relaxes toward `neutral_controlled_q()` and decays hand state machines via `_HandContinuityStateMachine.step()`).
- **Exact Algorithms & Functions Converting `PerceptionResult` into 39 Robot Joint Angles:**
  1. **Human-to-Robot Body Frame Alignment (`_compute_human_body_frame`)**: Builds a gravity-stabilized orthonormal torso frame `[x_forward, y_left, z_up]` from `LEFT/RIGHT_SHOULDER` and `LEFT/RIGHT_HIP` (anchoring `z_up` upright when hips are out of frame).
  2. **Waist / Torso Retargeting (`_estimate_waist_angles`)**: Extracts `[waist_yaw, waist_roll, waist_pitch]` (locking roll/pitch upright when hip landmarks are unreliable, with optional `--torso-head-assist` yaw coupling).
  3. **Workspace Scaling & Clearance (`_project_arm_target_to_workspace`, `_enforce_hand_to_hand_clearance`)**: Scales human `shoulder→elbow` and `shoulder→wrist` vectors to Unitree G1 arm link lengths, projects targets inside the spherical reachable workspace, and enforces minimum separation between left and right wrists.
  4. **Confidence-Weighted Task-Space Prioritized Arm IK (`_solve_arm_ik` → `_solve_arm_ik_with_diagnostics`)**:
     - Solves the 4 proximal joints per arm (`shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`) on a private MuJoCo `_ik_data` model (`6×4` stacked Jacobian `[w_elbow * J_elbow; w_wrist * J_wrist]` via `mujoco.mj_jacBody`).
     - Uses **SVD-based singularity detection (`np.linalg.svd`)** with adaptive Levenberg–Marquardt / Damped Least-Squares damping (`eff_damping`), posture/temporal regularization toward neutral and previous angles, and a **smooth cubic joint-limit barrier gradient** (`-k * norm_pos^3`).
  5. **3-DoF World-Frame Wrist Orientation IK (`_compute_target_hand_rotation`, `_estimate_wrist_angles_in_body_frame`, `_solve_wrist_orientation_ik`)**:
     - Builds target `3×3` hand rotation matrix `R_target` by fusing Pose arm/forearm/pinky/index cues with the 21-landmark Hand `palm_basis`, then runs 3-DoF DLS orientation IK on `[wrist_roll, wrist_pitch, wrist_yaw]` using `jacr` and rotation-matrix cross-product error (`0.5 * sum(R_curr[:, i] × R_target[:, i])`), plus deadband/rate-limited smoothing.
  6. **22-DoF Revo 5-Finger Hand Retargeting & Two-Vector Bend Math (`_joint_bend_angle`, `_finger_curl_pair`, `_compute_revo_5finger_hand_joints`, `_smooth_hand_update`, `_HandContinuityStateMachine`)**:
     - **Two-Vector Angle Calculation (`_joint_bend_angle(a, b, c)`):** Builds normalized bone vectors `v1 = normalize(b - a)` and `v2 = normalize(c - b)` meeting at joint `b`, and computes `theta = math.acos(clip(np.dot(v1, v2), -1.0, 1.0))` (`0` = straight, `pi` = folded).
     - **Long-Chord Blending (`_finger_curl_pair`):** Combines short inter-phalanx angles (`WRIST->MCP->PIP`, `MCP->PIP->DIP`, `PIP->DIP->TIP`) with scale-invariant **long-chord angles** (`WRIST->MCP->DIP`, `WRIST->MCP->TIP`, `MCP->PIP->TIP` — `2.5x–3.5x` longer spatial baselines) in weighted blends (`35/65` proximal `c0`, `30/70` distal `c1`) so `4.5 mm` single-camera depth noise cannot spike finger angles.
     - **Tendon Coupling, Synergy & Thumb Opposition (`_compute_revo_5finger_hand_joints`):** Applies distal flexor tendon coupling (`0.78/0.22`, `0.75/0.25`), ring-middle-pinky synergy, multi-segment thumb chords, and `||THUMB_TIP - INDEX_MCP|| / palm_width` opposition to output **11 Revo joints per hand (`22` total)**.
     - **Multi-Layer Hand Jitter Stabilization:** `_smooth_hand_update()` applies 3-step directional persistence (`|net_disp_3| / total_var_3`), reversal 3-tap median, cross-finger grasp coherence, adaptive deadband, and stride continuation; `_HandContinuityStateMachine.step()` holds safely across temporary occlusion (`<= 2.0 s`) and smooth-recovers over `0.25 s`. (Together with stabilizing `palm_basis` across `hand_stride=2` and fixing `JointPDController` finger velocity lead from `0.565 s` to `0.012 s`, stationary distal RMS drops `-69.0%` and wrist RMS `-90.9%`.)
  7. **Bimanual Coordination & Collision Safety (`_resolve_bimanual_fingertip_coordination_and_collision`, `get_fingertip_positions_world`, `_has_upper_body_self_collision`)**: Checks upper-body/hand self-collision in MuJoCo and prevents inter-hand penetration.
- **Exact Output (`RetargetResult`):**
  - `q_controlled: np.ndarray` shape `(39,)` in radians, ordered as:
    - `[0..2]` **Waist (3 DoF):** `waist_yaw_joint`, `waist_roll_joint`, `waist_pitch_joint`
    - `[3..9]` **Left Arm (7 DoF):** `left_shoulder_{pitch,roll,yaw}_joint`, `left_elbow_joint`, `left_wrist_{roll,pitch,yaw}_joint`
    - `[10..20]` **Left Revo Hand (11 DoF):** `left_hand_thumb_{0,1,2}_joint`, `left_hand_{index,middle,ring,pinky}_{0,1}_joint`
    - `[21..27]` **Right Arm (7 DoF):** `right_shoulder_{pitch,roll,yaw}_joint`, `right_elbow_joint`, `right_wrist_{roll,pitch,yaw}_joint`
    - `[28..38]` **Right Revo Hand (11 DoF):** `right_hand_thumb_{0,1,2}_joint`, `right_hand_{index,middle,ring,pinky}_{0,1}_joint`
  - Plus `joint_confidence (39,)`, `ik_position_error_m`, `ik_orientation_error_rad`, `left_grip_ratio` / `right_grip_ratio`, `left_hand_state` / `right_hand_state`, `q_lower_body`, `pelvis_z_offset`, `feasibility`.

---

### Stage 3 (Opt-In `--voice`): Background Voice Override (`src/imitation/voice_bridge.py`)

When running `uv run --no-sync humanoid-imitate --voice`, `BackgroundVoiceListener` runs the shared live voice pipeline (Voice Stages V1–V4 below) on a background daemon thread and submits `TranscriptionResult` into `VoiceCommandOverrideController`:

- **Hook in `src/imitation/app.py`:** `q_desired, voice_active, l_grip_ov, r_grip_ov = voice_override.apply_override(q_desired, q_sim_curr)` runs immediately after `retargeter.retarget(obs)` and before `AdaptiveTrajectoryGenerator.step(...)`.
- **Supported Live Override Gestures:** Smoothly executes **`wave`**, **`raise_hand`**, **`greet`** on the commanded anatomical arm(s) while webcam mimicking continues, freezes joints on **`stop`** (`[u]` to unlock), and aborts on **`cancel`**. See the full **[Complete Voice Command Pipeline Reference](#complete-voice-command-pipeline-reference-mic--vad--whisper--nlu--safety--robot)** right below for every stage, formula, function name, input, and output.

---

### Stages 4–6: Trajectory Safety, Closed-Loop Control & MuJoCo Execution

- **Stage 4 — `AdaptiveTrajectoryGenerator.step(...)` & `SafetySupervisor` (`src/imitation/trajectory.py`):**
  - *Input:* `q_desired (39,)`, `timestamp`, `confidence (39,)`, `q_actual`, `v_actual`, `ik_error_m`, `occlusion_warning`.
  - *Algorithm:* Sanitizes `NaN/Inf`, classifies real human acceleration vs. implausible jumps, enforces joint limits + lookahead braking + velocity/acceleration/jerk bounds (`SafetySupervisor.enforce_dynamics`), and applies 2-stage confidence hold/relaxation.
  - *Output:* `TrajectoryStepResult` (`q_ref`, `v_ref`, `a_ref`, `j_ref` all `(39,)`).
- **Stage 5 — `JointPDController.step(...)` (`src/imitation/controller.py`):**
  - *Input:* `q_ref`, `v_commanded`, `q_measured`, `q_dot_measured`, `q_raw_ik`.
  - *Algorithm:* Analytical critically-damped 2nd-order PD + velocity feedforward (`feedforward_vel_gain=0.82`) + MuJoCo actuator `forcerange` torque clamping.
  - *Output:* `ControllerStepResult` (`q_actual (39,)`, `q_dot_actual (39,)`, `q_ctrl_target (39,)`, `applied_torques_nm (39,)`, `tracking_error_rad`, `saturation_ratio`).
- **Stage 6 — `UnitreeG1Simulator.apply_controlled_joints(...)` (`src/imitation/sim.py`) & `compose_side_by_side(...)` (`src/imitation/visualization.py`):**
  - *Input:* `ctrl_res.q_actual (39,)`, `q_ctrl_target`, `left_grip_ratio`, `right_grip_ratio`.
  - *Algorithm:* Applies upper-body/hand joints on welded standing base (`z=0.793 m`), checks self-penetration (`_has_executed_upper_body_penetration`), inspects MuJoCo solver contacts (`_query_mujoco_contacts` via `mj_contactForce`), computes `HandForceTelemetry`, renders MuJoCo (`sim.render_bgr()`), and displays `human_vis | robot_bgr` via `cv2.imshow()`.

---

## Complete Voice Command Pipeline Reference (Mic → VAD → Whisper → NLU → Safety → Robot)

The voice stack converts raw microphone vibrations into typed, safety-validated robot commands without ever feeding unvalidated audio or text directly to actuators. **Voice Stages V1–V4 are shared across all three entrypoints**, which then route validated commands into **Path A** (Live Imitation Override), **Path B** (Standalone MuJoCo Dynamic Assistant), or **Path C** (Voice-Only Diagnostic CLI).

```
[PipeWire / ALSA Mic] (mono float32, 16 kHz / 44.1 kHz / 48 kHz)
         │
         ▼  V1: SoundDeviceAudioInput + _resample_mono()          [src/voice/audio_input.py]
    AudioChunk (30 ms = 480 samples @ 16 kHz, sample-exact timestamps)
         │
         ▼  V2: EnergySpectralVAD (100 Hz HPF, FFT+SFM, ZCR, hysteresis) [src/voice/vad.py]
            + capture_audio_segments() (pause bridge, flush tail)       [src/voice/capture.py]
    SpeechSegment (audio float32 (M,), start_s, end_s, is_complete, snr_db)
         │
         ▼  V3: FasterWhisperRecognizer.transcribe()                [src/voice/speech_recognition.py]
            (100 Hz HPF -> overdrive atten/boost -> 0.15s zero pad -> whisper-tiny.en INT8 -> filters)
    TranscriptionResult (text, confidence, is_complete, error, diagnostics)
         │
         ▼  V4: NaturalLanguageCommandParser.parse()                [src/language/command_parser.py]
            -> CommandValidator.validate()                          [src/language/command_validator.py]
            -> EmergencyStopController (STOP / CANCEL priority-1)   [src/safety/emergency_stop.py]
    ValidationResult (valid, command: TaskCommand, requires_clarification, is_emergency_interrupt)
         │
         ├──► Path A (`humanoid-imitate --voice`):
         │      BackgroundVoiceListener -> VoiceCommandOverrideController.apply_override()
         │      ──► blends q_desired (39,) ──► AdaptiveTrajectoryGenerator ──► JointPDController ──► MuJoCo
         │
         ├──► Path B (`scripts/run_robot_assistant.py`):
         │      VoiceAssistantSession -> TaskExecutionManager (15-state FSM) -> SkillRegistry -> MuJoCoDynamicRobotBackend (`mj_step`)
         │
         └──► Path C (`scripts/listen_and_transcribe.py`):
                capture_audio_segments() + NLU/Validation JSON report (zero robot motion)
```

### Voice Pipeline Overview Summary

| Stage | Module & Main Function | Exact Input | Core Algorithm(s) | Exact Output |
|---|---|---|---|---|
| **V1. Audio Capture** | `src/voice/audio_input.py`<br>`SoundDeviceAudioInput.start()` + `read_chunk()` | Live PortAudio hardware mic stream (`mono float32`, device e.g. `[20] default` or ALSA `hw:0,0`) | Rate negotiation (`16 kHz` → default → `44.1/48 kHz`), anti-aliased `scipy.signal.resample_poly` (`_resample_mono`), bounded queue (`max_queue_chunks=256`), sample-exact timestamps | `AudioChunk(samples: (480,) float32, sample_rate_hz=16000, timestamp_s: float)` every `30 ms` |
| **V2. HPF, VAD & Capture** | `src/voice/vad.py`<br>`EnergySpectralVAD.process_chunk()`<br>`src/voice/capture.py`<br>`capture_audio_segments()` | Stream of `30 ms` `AudioChunk` objects | 2nd-order `100 Hz` Butterworth HPF (`_apply_highpass`), `0.25 s` calibration (`calibrate_noise_floor`), Hann FFT `100–3800 Hz` band ratio + spectral flatness (`_spectral_features`) + ZCR, `3`-chunk onset + continuation hysteresis, steady-fan unlatch, pause bridging (`<= 1.2 s`) | `SpeechSegment(audio: (M,) float32, sample_rate_hz=16000, start_s, end_s, is_complete, peak_rms, snr_db)` + `CaptureReport` / `VADDiagnostics` |
| **V3. Speech Recognition** | `src/voice/speech_recognition.py`<br>`FasterWhisperRecognizer.transcribe()` | `SpeechSegment.audio (M,) float32`, `sample_rate_hz`, `is_complete` | Duration/RMS validation gates, `100 Hz` HPF, unclipped float32 overdrive attenuation / quiet boost, `0.15 s` zero edge pad, CTranslate2 `models/whisper-tiny.en` (`int8`, `beam_size=3`), hallucination & non-speech filtering, calibrated score | `TranscriptionResult(transcription, confidence, language, duration_s, is_complete, error, diagnostics)` |
| **V4. NLU, Validation & E-Stop** | `src/language/command_parser.py`<br>`NaturalLanguageCommandParser.parse()`<br>`command_validator.py`<br>`CommandValidator.validate()` | `TranscriptionResult` (+ optional visible scene object count/spec) | Priority-1 `STOP`/`CANCEL` match, incomplete-segment rejection, `0.60` confidence gates, deterministic regex/slot parsing (or motor-free guarded LLM), capability & ambiguity checks, `EmergencyStopController` latch | `ParseResult` → `ValidationResult(valid, command: TaskCommand \| None, errors, warnings, requires_clarification, is_emergency_interrupt)` |
| **V5. Robot Execution (3 Paths)** | `src/imitation/voice_bridge.py` (Path A)<br>`src/task_manager/voice_session.py` + `executor.py` (Path B)<br>`scripts/listen_and_transcribe.py` (Path C) | `TranscriptionResult` / `ValidationResult` | **A:** Quintic/raised-cosine arm override blended into `q_mimic (39,)`<br>**B:** 15-state `TaskStateMachine` + `SkillRegistry` + `MuJoCoDynamicRobotBackend`<br>**C:** JSON diagnostics only | Robot joint trajectory / MuJoCo dynamic rollout (`mj_step`), E-stop latch, or JSON CLI audit |

---

### Voice Stage V1: Live Microphone Capture & Anti-Aliased Resampling (`src/voice/audio_input.py`)

**Main Class & Methods:** `SoundDeviceAudioInput` (`resolve_device_info`, `list_devices`, `start`, `_callback`, `read_chunk`, `drain_queue`, `flush_queue`, `stop`, `record_push_to_talk`), plus deterministic test/file sources `BufferAudioInput` and `WavFileAudioInput`.

- **Exact Input:** Raw PortAudio microphone frames pulled by `sounddevice.InputStream` (mono `float32`, `blocksize` computed from hardware capture rate and `chunk_duration_ms=30`).
- **How Capture Works Step by Step:**
  1. **Device Lookup (`resolve_device_info`):** Resolves explicit integer/substring device (e.g., `--device 20` for PipeWire `default`) or the system default input device into an `AudioDeviceInfo`.
  2. **Sample-Rate Negotiation (`start`):** Tests candidate sample rates in order: `[16000, dev_info.default_samplerate_hz, 44100, 48000]` via `sd.check_input_settings(..., channels=1, dtype="float32")`. Laptop ALSA codecs that refuse `16,000 Hz` open cleanly at `44,100 Hz` or `48,000 Hz`.
  3. **Anti-Aliased Resampling (`_callback` → `_resample_mono`):** When hardware capture rate differs from `16,000 Hz`, `_resample_mono(mono, src_sr, 16000)` downsamples each chunk using `scipy.signal.resample_poly` (`up/down` reduced by `math.gcd`) with edge-padding / length matching (or `np.interp` fallback if SciPy is absent).
  4. **Sample-Exact Queuing & Disconnect Guard (`_callback`, `read_chunk`, `drain_queue`):** Computes monotonic timestamp `_samples_emitted / sample_rate_hz`, pushes chunks into a bounded `queue.Queue(maxsize=max_queue_chunks)` (`256` chunks ≈ `7.68 s` buffer, dropping oldest only on overflow and counting `dropped_chunks`), drains remaining queued chunks cleanly at capture end via `drain_queue()`, and raises `AudioCaptureError` if hardware stalls past `disconnect_timeout_s` (`3.0 s`).
- **Exact Output:** Sequence of `AudioChunk(samples: np.ndarray shape (480,) float32, sample_rate_hz=16000, timestamp_s: float)` chunks every `30 ms`.

---

### Voice Stage V2: High-Pass Filtering, Noise Calibration, VAD & Utterance Capture (`src/voice/vad.py`, `src/voice/capture.py`)

**Main Classes & Functions:** `EnergySpectralVAD` (`calibrate_noise_floor`, `_apply_highpass`, `_zero_crossing_rate`, `_spectral_features`, `process_chunk`, `_emit_segment`, `flush`, `diagnostics`), `SileroOnnxVAD` (optional ONNX factory via `create_vad`), and `capture_audio_segments` (`_append_unique_segment`, `_merge_push_to_talk_segments`).

- **Exact Input:** Stream of `30 ms` `AudioChunk` frames from Stage V1.
- **How Clean Speech Segmentation Works Step by Step:**
  1. **Streaming 2nd-Order `100 Hz` Butterworth High-Pass Filter (`_apply_highpass`):** Removes microphone DC step offsets and `1–80 Hz` laptop fan/chassis/handling rumble while preserving voice fundamentals (`>= 100 Hz`), maintaining filter state (`_hp_zi`, initialized on chunk `0` with `sosfilt_zi * float(arr[0])` to avoid startup clicks).
  2. **Startup Noise-Floor Calibration (`calibrate_noise_floor`):** On live mics, captures an initial `0.25 s` window (`~8` chunks), discards chunk `0` (PortAudio stream-open pop if `>= 4` chunks), warms HPF filter state, and initializes `_noise_floor` from the **40th percentile** chunk RMS.
  3. **Per-Chunk Acoustic Feature Extraction (`process_chunk`):**
     - **RMS Energy:** Root-mean-square of DC-centered filtered chunk.
     - **Zero-Crossing Rate (`_zero_crossing_rate`):** Rejects sub-bass thumps (`zcr` too low) and broadband static hiss (`zcr` too high).
     - **Hann-Windowed Spectral Features (`_spectral_features`):** Computes FFT power spectrum (`np.fft.rfft` with `np.hanning`), **speech-band energy ratio** (`100–3800 Hz` / total PSD, config `min_speech_band_ratio=0.55`), and **spectral flatness measure (`sfm`)** (geometric mean / arithmetic mean in `100–3800 Hz`).
  4. **Dual-Threshold Hysteresis & Onset Confirmation:**
     - **Speech Onset Gate (when idle):** Requires `rms >= max(0.010, 1.65 * noise_floor)`, `0.005 <= zcr <= 0.48`, and `band_ratio >= 0.55` sustained for `onset_confirm_chunks=3` consecutive chunks (`90 ms`) so short clicks/pops never trigger false segments.
     - **Speech Continuation Gate (inside active utterance):** Relaxes thresholds to `rms >= max(0.0055, 1.30 * noise_floor)`, `0.003 <= zcr <= 0.70`, and `band_ratio >= 0.25` so quiet trailing syllables and unvoiced fricatives (`/s/`, `/f/`) are not clipped off.
  5. **Spike-Protected Noise Adaptation & Fan Unlatching:** When idle, `_noise_floor` slowly tracks quiet background only when `rms < max(energy_threshold * 0.9, noise_floor * 1.4)` (ignoring transient clicks). When stuck active over a rolling `40`-chunk window, checks `p10` / `p90` RMS ratio (`< 2.2`) and median spectral flatness (`med_sfm > 0.08`) to raise `_noise_floor` and unlatch steady fan noise.
  6. **Pre-Roll, Post-Roll, Hangover & Segment Validation (`_emit_segment`):** Prepends `150 ms` pre-roll before confirmed onset, bridges intra-word silence below `vad_silence_hangover_ms=900 ms`, caps utterances at `vad_max_utterance_s=8.0 s` (`is_complete=False`), appends `150 ms` post-roll, and drops spurious segments shorter than `250 ms` or with `peak_rms < max(0.010, 1.35 * noise_floor)`.
  7. **Capture Modes (`capture_audio_segments` in `src/voice/capture.py`):**
     - **`push_to_talk`:** Runs the **full** `duration_s` recording window without stopping on the first VAD segment, drains queued chunks after `stop()`, flushes any active VAD tail (`vad.flush()`), prevents overlapping/duplicate emits (`_append_unique_segment`), and bridges natural mid-command pauses up to `1.2 s` (`_merge_push_to_talk_segments`, subject to `max_utterance_s`).
     - **`continuous`:** Emits each complete utterance immediately via `on_segment` without merging separate commands.
- **Exact Output:** Validated `SpeechSegment(audio: np.ndarray shape (M,) float32, sample_rate_hz=16000, start_s, end_s, is_complete, peak_rms, snr_db)` + `CaptureReport` / `VADDiagnostics`.

---

### Voice Stage V3: Audio Conditioning & Faster Whisper ASR (`src/voice/speech_recognition.py`)

**Main Class & Methods:** `FasterWhisperRecognizer` (`check_availability`, `_ensure_model`, `transcribe`), returning `TranscriptionResult` (with `CallableSpeechRecognizer` / `create_speech_recognizer` for tests/pluggable backends).

- **Exact Input:** `audio: np.ndarray (M,) float32`, `sample_rate_hz: int`, `is_complete: bool` from Stage V2.
- **How Speech-to-Text Works Step by Step:**
  1. **Sanity Gates:** Rejects `sample_rate_hz <= 0` (`"invalid_sample_rate"`), empty arrays (`"empty_audio"`), `NaN`/`Inf` (`"invalid_audio_non_finite"`), segments shorter than `0.10 s` (`"audio_too_short"`), and near-zero RMS `< 1e-4` (`"silent_audio"`) — returning `error` explicitly rather than faking silence as valid output.
  2. **Filtering & Resampling:** Applies `_highpass_filter_mono(arr, sr, 100.0)` and resamples non-16 kHz inputs via `_resample_mono(..., 16000)`.
  3. **Dynamic Float32 Overdrive Attenuation & Quiet Gain Boost:**
     - PipeWire/PulseAudio microphones often deliver unclipped `float32` peaks above `1.0` (measured up to `3.67` on live laptop mic). Instead of hard-clipping `[ -1, 1 ]` (which distorts speech into gibberish), if `post_peak > 0.95` it attenuates cleanly by `gain = 0.85 / post_peak`.
     - Conversely, quiet valid speech (`0.02 <= post_peak < 0.45`) is boosted toward `target_peak=0.60` (capped at `max_gain=4.0`), then clipped safely to `[-1.0, 1.0]`.
  4. **Edge Padding & Local Faster Whisper Decode:** Pads both ends with `0.15 s` (`2400` zero samples) so initial/final consonants are not cut off by Whisper's acoustic frame window, then decodes locally on CPU (`WhisperModel("models/whisper-tiny.en", device="cpu", compute_type="int8", cpu_threads=2, local_files_only=True)`) with `language="en"`, `beam_size=3`, `temperature=(0.0, 0.2)`, `condition_on_previous_text=False`, and `vad_filter=False` (already segmented by V2).
  5. **Post-Decode Hallucination & Non-Speech Filtering:** Discards raw Whisper segments that are punctuation-only (`not any(ch.isalnum())`), looping hallucinations (`compression_ratio > 2.3` → `error="hallucination_filtered"`), high non-speech probability (`no_speech_prob >= 0.80` or `>= 0.60 and avg_logprob < -0.75` → `error="no_speech_detected"`), or extremely poor log-probability (`avg_logprob < -1.15` → `error="low_logprob_filtered"`).
  6. **Calibrated Confidence Formula:** Combines character-length-weighted `avg_logprob` and `no_speech_prob`:
     `confidence = clip(exp(avg_logprob * 0.50) * (1.0 - avg_no_speech_prob), 0.0, 1.0)`.
- **Exact Output:** `TranscriptionResult(transcription: str, confidence: float, language: str, duration_s: float, is_complete: bool, backend: "faster_whisper", latency_ms: float, error: str | None, diagnostics: dict)` (`diagnostics` includes `audio_rms`, `audio_peak`, `gain_applied`, `padded_duration_s`, `raw_segment_count`, `kept_segment_count`, `avg_logprob`, `no_speech_prob`, `compression_ratio`).

---

### Voice Stage V4: NLU Parsing, Command Validation & E-Stop Safety (`src/language/`, `src/safety/emergency_stop.py`)

**Main Classes & Functions:** `NaturalLanguageCommandParser.parse()` (`_normalize_text`, `_extract_arm`, `_extract_speed_scale`, `_extract_object_spec`, `_parse_deterministic`, `_try_llm_parse`), `CommandValidator.validate()`, and `EmergencyStopController` (`trigger_estop`, `request_cancel`, `clear_cancel`, `reset`, `check_allowed`).

- **Exact Input:** `TranscriptionResult` (or raw text in text replay) plus optional visible scene context (`visible_object_count`, `active_object`).
- **How Language Understanding & Safety Gating Work Step by Step:**
  1. **Normalization & Empty/Error Propagation (`_normalize_text`, `parse`):** Lowercases text and strips stray punctuation. If normalized text is empty, returns `ParseStatus.INCOMPLETE` with `reason=f"transcription_error:{stt_error}"` when ASR reported an error (never silently pretending recognition succeeded).
  2. **Priority-1 Safety Interrupts (Bypass Confidence Drop):** Immediately matches `emergency stop|e-stop|estop|halt|freeze|stop` → `ActionType.STOP` and `cancel|abort|never mind|nevermind` → `ActionType.CANCEL` even if STT confidence was modest (`confidence = max(stt_conf, 0.95)`), and `CommandValidator.validate()` marks them `is_emergency_interrupt=True`.
  3. **Completeness & Dual Confidence Gates (`config/voice.yaml`):**
     - Rejects cut-off segments (`is_complete=False` → `ParseStatus.INCOMPLETE`, `reason="incomplete_speech_segment"`).
     - Rejects low ASR confidence (`stt_conf < min_transcription_confidence`, default **`0.60`** → `ParseStatus.LOW_CONFIDENCE`).
     - `CommandValidator.validate()` rejects `TaskCommand.confidence < min_confidence` (`0.60`). Both trigger `requires_clarification=True` instead of guessing motion.
  4. **Symbolic Slot & Attribute Extraction (`_parse_deterministic` / optional `_try_llm_parse`):**
     - Classifies utterances into the **15 typed `ActionType` symbols**: `wave`, `raise_hand`, `point`, `greet`, `look_toward`, `find_object`, `reach`, `grasp`, `lift`, `hold`, `place`, `pick_and_place`, `release`, `stop`, `cancel`.
     - Extracts `ArmSide` (`left`, `right`, `both`, `auto`), `ExecutionConstraints.max_speed_scale` (`slowly`/`slow`/`gently`/`carefully` → `0.45`), `ObjectSpec` (class + attributes like color/material/size/relative phrase), `DestinationSpec`, and compound actions (`find X and pick it up` → `pick_and_place`).
     - Detects ambiguous deictic commands (e.g., `"pick that up"` when `visible_object_count > 1` → `ParseStatus.AMBIGUOUS` with clarification prompt).
     - If an optional external LLM backend is attached, `_try_llm_parse` enforces `_FORBIDDEN_MOTOR_KEYS` so an LLM can **never** emit raw joint angles, torques, or motor targets.
  5. **Hardware Capability Validation & E-Stop Latch (`CommandValidator.validate`, `EmergencyStopController`):** Verifies required `target_object` / `destination`, filters `allowed_actions` (e.g., imitation mode allows `wave`, `raise_hand`, `greet`, `stop`, `cancel`), warns if `look_toward` runs on Unitree G1 (`has_actuated_head=false` → requires bounded waist-yaw torso assist), and checks `EmergencyStopController` (`STOP` latches until explicit operator confirmation via `reset(operator_confirmed=True)`).
- **Exact Output:** `ParseResult` → `ValidationResult(valid: bool, command: TaskCommand | None, errors, warnings, requires_clarification: bool, clarification_prompt: str, is_emergency_interrupt: bool)`.

---

### Voice Stage V5: Exact Robot Movement Routing & Voice Storage

**If you speak a voice command, which exact module moves the robot?** Once Stages **V1–V4** validate your speech into a `ValidationResult(command: TaskCommand)`, execution routes along **Path A**, **Path B**, or **Path C** depending on which command you launched:

| Entrypoint Command | Exact Routing & Motion Chain | Supported Actions & Physics |
|---|---|---|
| **Path A (Webcam + Voice):**<br>`uv run --no-sync humanoid-imitate --voice` | `BackgroundVoiceListener` (daemon thread, V1–V4) → **`VoiceCommandOverrideController.submit_transcription()`** → **`apply_override(q_mimic, q_current)`** (`src/imitation/voice_bridge.py`) → `AdaptiveTrajectoryGenerator.step()` → `JointPDController.step()` → **`UnitreeG1Simulator.apply_controlled_joints()`** (`src/imitation/sim.py`) | Blends **`wave`**, **`raise_hand`**, **`greet`** onto the commanded arm (`_quintic` + `_raised_cosine_envelope`, opens Revo hand) while body keeps mimicking webcam; **`stop`** latches pose freeze (`[u]` unlocks); **`cancel`** aborts gesture. |
| **Path B (Voice Assistant):**<br>`uv run --no-sync python scripts/run_robot_assistant.py --mode simulation --input microphone --device 20 --show` | `VoiceAssistantSession.run_microphone_loop()` (`src/task_manager/voice_session.py`) → `process_transcription()` → **`TaskExecutionManager.execute_transcription()`** (15-state `TaskStateMachine`) → **`plan_command_to_skill()`** (`src/task_manager/task_planner.py`) → **`SkillRegistry`** (`src/skills/`) → **`MuJoCoDynamicRobotBackend`** (`src/robot/mujoco_dynamic_backend.py`) | Drives **15 actions** (`WaveSkill`, `RaiseHandSkill`, `GreetSkill`, `FindObjectSkill`, `PointSkill`, `ReachObjectSkill`, `GraspObjectSkill`, `LiftObjectSkill`, `MoveObjectSkill`, `PlaceObjectSkill`, `PickAndPlaceSkill`, `ReleaseObjectSkill`, `stop`, `cancel`) with full `mj_step` dynamics. (`UnitreeG1HardwareBackend` remains disabled.) |
| **Path C (Diagnostic CLI):**<br>`uv run --no-sync python scripts/listen_and_transcribe.py` | `capture_audio_segments()` + `FasterWhisperRecognizer` + `NaturalLanguageCommandParser` + `CommandValidator` | Outputs JSON audit (`capture`, `processing_latency_ms`, `segments`, `estop_state`) with **zero robot motion**. |

- **Path B Live Loop & Idle Preview (`scripts/run_robot_assistant.py` & `src/task_manager/voice_session.py`):** Runs `run_startup_checks()` on startup, calibrates `0.25 s` noise floor (`_calibrate_live_mic()`), keeps the optional `--show` MuJoCo window responsive while idle via `10 Hz` `on_idle_tick` and `2 FPS` `_render_preview` throttling (preventing `~85 ms` renders from starving the `30 ms` mic queue), guards poll timeouts against splitting live speech, and flushes motion noise after each execution.
- **How Voice Models, Settings, Audio & Logs Are Stored:**
  - **ASR Model Weights:** Stored offline in `models/whisper-tiny.en/` (`model.bin` `73 MB` tracked via **Git LFS**, alongside `config.json`, `tokenizer.json`, `vocabulary.txt`).
  - **Configuration:** Stored in `config/voice.yaml` (loaded by `VoiceConfig.from_file()`).
  - **Live Microphone Audio:** Held **ephemerally in RAM** inside `SoundDeviceAudioInput`'s bounded `queue.Queue(maxsize=256)` (`~7.68 s`) and discarded after decoding; offline audio replay uses `.wav` files via `WavFileAudioInput`.
  - **Command Execution Audit Logs:** Recorded in `TaskRecord` dataclasses (`TaskExecutionManager._history`) and exported as structured JSON (`--log-file` or CLI stdout).

### Key Voice Configuration Reference (`config/voice.yaml`)

| Parameter | Default | Role |
|---|---|---|
| `sample_rate_hz` / `chunk_duration_ms` | `16000` / `30` | Target DSP rate (`480` samples/chunk) |
| `max_queue_chunks` | `256` | Non-blocking mic ring capacity (`~7.68 s`) |
| `vad_highpass_cutoff_hz` | `100.0` | 2nd-order Butterworth rumble/DC cutoff |
| `vad_energy_threshold` / `vad_min_snr_ratio` | `0.010` / `1.65` | Speech onset RMS & SNR gate above noise floor |
| `vad_continuation_threshold_ratio` / `vad_continuation_snr_ratio` | `0.55` / `1.30` | Lower continuation hysteresis to preserve quiet syllables |
| `vad_onset_confirm_chunks` | `3` | `90 ms` consecutive speech frames to reject short clicks |
| `vad_pre_roll_ms` / `vad_post_roll_ms` | `150` / `150` | Padding around utterance start & tail |
| `vad_min_speech_ms` / `vad_silence_hangover_ms` / `vad_max_utterance_s` | `250` / `900` / `8.0` | Segment min length, pause hangover, max clip |
| `stt_model_size` / `stt_compute_type` / `stt_beam_size` | `models/whisper-tiny.en` / `int8` / `3` | Offline CPU Faster Whisper decoder settings |
| `min_transcription_confidence` / `min_parse_confidence` | `0.60` / `0.60` | Minimum ASR & command confidence before execution (`STOP`/`CANCEL` exempt) |

---

## Reproducible Benchmark Results

### A. End-to-End Video Demonstration & Dataset Curation (`Videos/input1.mp4`, 139 Frames)

| Metric | Measured Value | Notes |
|---|---|---|
| **Frames Processed** | `139` (`5.52 s` @ 25 FPS) | True video presentation timestamps (`dt = 40.0 ms`) |
| **End-to-End Pipeline Latency** | `56.37 ms` | MediaPipe Pose + Hand, DLS IK, Adaptive Traj, Controller, MuJoCo & HUD |
| **Bilateral Wrist IK Position Error** | `0.49 cm` (`0.0049 m`) | Task-space damped least-squares IK with singularity damping |
| **Reference $\to$ Actual Tracking RMSE (`q_ref` vs `q_actual`)** | `0.0071 rad` | Feedback-aware analytical PD + velocity feedforward (`ff=0.82`) |
| **Raw IK $\to$ Actual Tracking RMSE (`q_target` vs `q_actual`)** | `0.0684 rad` | **`-32.7%` lower tracking lag** than legacy double-filtered pipeline |
| **Peak Joint Tracking Error** | `0.0918 rad` | Frame-0 pose initialization eliminates artificial startup jump |
| **Stationary Jitter** | `0.00249 rad` | C1 soft-deadband (`0.0035 rad`) around continuous `q_ref` |
| **Actuator Torque Saturation Rate** | `7.82 %` | **`-43.3%` lower saturation** than legacy pipeline (`13.80%`) |
| **Episode Validation & Quality Score** | **`VALID` / `ACCEPTED` (`90.9 / 100`)** | Schema v2.0, `100%` completeness, `0` errors, exported to curated bundle |

### B. 15-Scenario Automated Motion Reliability Benchmark (`seed=42`, No Webcam Required)
Executed via `uv run humanoid-imitate --run-benchmark`:
- **Current Controller (`AdaptiveTrajectoryGenerator + FF-PD`):** **`15 / 15 PASSED` (`100.0%`)**, Mean Target$\to$Sim RMS `0.0295 rad`, Mean Ref$\to$Sim RMS `0.0026 rad`, **`0` position / velocity / acceleration / jerk / numerical violations**, `52` implausible target jumps rejected, `3/3` injected `NaN/Inf/IK` faults caught, `< 0.65 ms` median control step time.
- **Baseline Controller (`JointSafetyFilter + No-FF PD`):** `5 / 15 PASSED` (`33.3%`), Mean Target$\to$Sim RMS `0.0545 rad`, `27` velocity violations, `98` acceleration violations, `0` target jump rejections.

---

## Quick Start & CLI Workflows

### 1. Live Webcam Mimicking (Default & With Opt-In Voice Commands)
```bash
# Live webcam imitation only
uv run humanoid-imitate

# Live webcam imitation + background voice commands (wave, raise hand, greet, stop, cancel)
uv run --no-sync humanoid-imitate --voice

# Standalone Voice + Perception + MuJoCo Dynamic Assistant (text or microphone)
uv run --no-sync python scripts/run_robot_assistant.py --mode simulation --input microphone --show

# Voice-only diagnostic CLI (Mic/WAV/Text -> VAD -> Faster Whisper -> NLU -> Validation)
uv run --no-sync python scripts/listen_and_transcribe.py --mode push_to_talk --duration-s 8 --device 20
```
*(Use `--no-sync` with `uv run` when using voice features so `uv` keeps `faster-whisper` and `sounddevice` in `.venv`.)*

### 2. Record, Validate, Quality-Score & Export a Curated Demonstration Dataset
```bash
uv run humanoid-imitate \
  --video Videos/input1.mp4 \
  --headless \
  --task-label "bimanual_upper_body_imitation" \
  --save-trajectory outputs/input1_traj.npz \
  --plot-trajectory outputs/trajectory_audit_plot.png \
  --dataset-dir outputs/demo_dataset \
  --export-dataset outputs/demo_dataset_curated
```

### 3. Validate & Quality-Score an Existing Episode File
```bash
uv run humanoid-imitate --validate-episode outputs/input1_traj.npz
```

### 4. Offline Episode Replay (Reproduce Saved Trajectories Without a Camera)
```bash
uv run humanoid-imitate \
  --replay-episode outputs/input1_traj.npz \
  --plot-trajectory outputs/replay_audit_plot.png
```

### 5. Run the 15-Scenario Automated Motion Reliability Benchmark
```bash
uv run humanoid-imitate \
  --run-benchmark \
  --benchmark-json outputs/motion_reliability_benchmark.json \
  --benchmark-csv outputs/motion_reliability_benchmark.csv \
  --benchmark-report outputs/motion_reliability_benchmark.md
```

### 6. Run Dataset Readiness Audit & Demonstration Analytics (Inventory, Diversity, Session-Lineage Duplicates, Leakage-Free Splits)
```bash
uv run humanoid-imitate \
  --analyze-dataset outputs/demo_dataset_curated \
  --readiness-json outputs/curated_readiness_report.json \
  --readiness-report outputs/curated_readiness_report.md \
  --split-manifest outputs/curated_split_manifest.json \
  --readiness-plot outputs/curated_readiness_dashboard.png
```

### 7. Collect Real-World Schema v2.0 Webcam Demonstrations & Validation Scenarios (`A`–`D`)
Record genuinely independent live-webcam sessions (keep hands well-lit and visible; use `--headless` or close unnecessary apps if CPU capture FPS drops):
```bash
# Record a Schema v2.0 demonstration episode into the managed dataset
uv run humanoid-imitate \
  --dataset-dir outputs/demo_dataset \
  --task-label "hand_open_close_and_fist"
# Press 'r' to start/stop & save each independent episode; press 'q' when finished

# Export accepted episodes into the curated bundle
uv run humanoid-imitate \
  --dataset-dir outputs/demo_dataset \
  --export-dataset outputs/demo_dataset_curated \
  --overwrite-export

# Record dedicated held-out webcam validation scenarios (A_stationary_hand, B_dynamic_movement, C_tracking_loss, D_environmental_robustness)
uv run humanoid-imitate \
  --record-webcam-validation \
  --validation-scenario B_dynamic_movement \
  --validation-subscenario finger_open_close \
  --validation-duration 20
```

### 8. Train & Compare Behavior Cloning v1 vs. Temporal Behavior Cloning v2
Only run generalization comparisons after `--analyze-dataset` reports `split_feasible=True` across genuinely independent sessions with non-zero 3D hand landmarks in `train`, `val`, and `test`:
```bash
uv run humanoid-imitate \
  --train-bc-v2 outputs/demo_dataset_curated \
  --bc-v2-policy outputs/bc_v2_temporal_policy.npz \
  --bc-v2-report-json outputs/bc_v2_comparative_report.json \
  --bc-v2-report-md outputs/bc_v2_comparative_report.md \
  --bc-v2-plot outputs/bc_v2_evaluation_dashboard.png
```

### 9. Run Real-World Webcam Validation Suite (Non-Learning IK vs. BC v1 vs. Temporal BC v2)
```bash
uv run humanoid-imitate \
  --run-webcam-validation \
  --validation-episodes outputs/trajectory_20261128_230756.npz \
  --validation-report-json outputs/webcam_validation_report.json \
  --validation-report-md outputs/webcam_validation_report.md \
  --validation-plot outputs/webcam_validation_dashboard.png
```

### 10. Run 5-Seed Hand Jitter Diagnosis & Stabilization Benchmark (Synthetic)
```bash
uv run humanoid-imitate \
  --diagnose-hand-jitter \
  --hand-jitter-json outputs/hand_jitter_diagnosis_report.json \
  --hand-jitter-md outputs/hand_jitter_diagnosis_report.md \
  --hand-jitter-plot outputs/hand_jitter_diagnosis_dashboard.png
```

### Interactive Keyboard Controls (Including Recording Lifecycle)
| Key | Action |
|---|---|
| `c` | Cycle 3D MuJoCo camera viewpoint (`front_34`, `front`, `closeup_upper`, `side`) |
| `m` | Toggle **Mirror Mode** vs. **Anatomical Mode** |
| `e` | Toggle **Binocular Egocentric Stereo Head-Camera PIP** overlay (`L \| R`) |
| `r` | **Start / Stop & Save** demonstration episode recording (`.npz` + `.meta.json`) |
| `p` | **Pause / Resume** active episode recording (increments `paused_segments_count`) |
| `x` | **Discard** active episode recording without writing to disk |
| `v` | **Mute / Unmute** live voice microphone listener (when `--voice` is active) |
| `u` | **Unlock E-STOP** after a voice `"Stop"` freeze (when `--voice` is active) |
| `q` / `ESC` | Quit and print quantitative session evaluation summary |

---

## Demonstration Dataset Schema v2.0 & Quality Pipeline

Each episode saved by `TrajectoryRecorder` (`.npz` + `.meta.json` sidecar) adheres to **Schema Version `2.0`** (with backward compatibility in `EpisodeValidator` for legacy `"1.0"` files) and explicitly separates five signal tiers:

1. **Human-Derived Observations:**
   - `human_pose_3d` (`(N, 33, 3)` meters in hip-centered MediaPipe world frame), `human_pose_2d` (`(N, 33, 3)` normalized image coords), `pose_confidence` (`(N, 33)` in `[0, 1]`), `pose_visibility` (`(N, 33)` in `[0, 1]`), `left_hand_3d` / `right_hand_3d` (`(N, 21, 3)` meters), `hand_scores` (`(N, 2)`).
2. **IK-Generated Targets:**
   - `q_target` (`(N, 39)` rad), `ik_error_m` (`(N,)` meters), `ik_orientation_error_rad` (`(N,)` rad).
3. **Trajectory Generator References:**
   - `q_ref` / `q_filtered` (`(N, 39)` rad), `v_ref` (`(N, 39)` rad/s), `a_ref` (`(N, 39)` rad/s²), `j_ref` (`(N, 39)` rad/s³).
4. **Controller Commands:**
   - `q_ctrl_cmd` (`(N, 39)` rad sent to MuJoCo `data.ctrl`), `applied_torques_nm` (`(N, 39)` Nm after `forcerange` clamping), `controller_saturation_ratio` (`(N,)` in `[0, 1]`).
5. **Actual Simulator Measurements & Safety Telemetry:**
   - `q_actual` (`(N, 39)` rad from MuJoCo `data.qpos`), `q_dot_actual` (`(N, 39)` rad/s from MuJoCo `data.qvel`), `tracking_error_rad` (`(N, 39)` `q_ref - q_actual`), `joint_confidence` (`(N, 39)`), `replan_event` (`(N,)`), `rejected_target_event` (`(N,)`), `limit_clipped_count` (`(N,)`), `velocity_limited` / `acceleration_limited` / `jerk_limited` (`(N,)`), `degradation_mode` (`(N,)`), `occlusion_flag` (`(N,)`), `sample_valid` (`(N,)`), `grip_aperture` (`(N, 2)`), `finger_forces_n` (`(N, 10)` virtual proxy), `simulated_contact_forces_n` (`(N, 2)` real MuJoCo contacts).

### Explainable Quality Scoring & Classification (`DemonstrationQualityAssessor`)
Episodes are scored (`0–100`) across 5 weighted dimensions:
- **Perception Confidence (`20%`)**, **Completeness (`25%`)**, **Tracking Accuracy (`25%`)**, **Motion Smoothness (`15%`)**, and **Safety & Consistency (`15%`)**.
- Any critical failure (schema validation error, non-finite joint value, `< 10` frames, `valid_sample_ratio < 0.55`, or `tracking_rmse > 0.12 rad`) immediately classifies the episode as **`rejected`** so high sub-scores never mask critical defects.
- `DemonstrationDatasetManager.export_accepted_dataset()` builds exports inside an isolated staging directory, verifies source and destination SHA-256 checksums, and atomically publishes only validated, `accepted` episodes into `consolidated_dataset.npz` (with `episode_boundaries` index slices) and `export_manifest.json`.

---

## Dataset Readiness Audit, Leakage Guard & Generalization Status (`src/imitation/analytics.py`, `src/imitation/webcam_validation.py`)

Before training or evaluating a Behavioral Cloning policy, `uv run humanoid-imitate --analyze-dataset <path>` audits the dataset across **7 orthogonal readiness dimensions** (`ReadinessThresholds` engineering heuristics), performs exact file SHA-256, trajectory-content SHA-256, **source-session lineage grouping**, **contiguous sub-sequence containment detection**, and 64-step resampled trajectory near-duplicate clustering, generates a leakage-free session-level `train / val / test` split manifest with **per-partition raw 3D hand landmark visibility**, and renders a 6-panel visual analytics dashboard.

### Recent Leakage-Guard & Audit Hardening Update
- **Source-Session & Sub-Sequence Leakage Blocking (`src/imitation/analytics.py`):** `extract_source_session_id()` and `_is_contiguous_subsequence()` group contiguous bouts sliced from the same parent recording (e.g., the 11 `ep_human_bout_180138_*` bouts sliced from `outputs/trajectory_20261126_180138.npz`) into **one indivisible cluster** so slices from one continuous recording can never straddle `train`, `val`, and `test` partitions.
- **Non-Episode Artifact Exclusion (`src/imitation/analytics.py`):** `_discover_episode_files()` now excludes all policy checkpoints (`*policy*.npz`), `consolidated_dataset.npz`, and `validation_telemetry.npz` from episode inventories.
- **Per-Partition 3D Hand Landmark Gate (`src/imitation/analytics.py`):** `DatasetSplitManifest` tracks `train/val/test_raw_hand_3d_frames` and percentages, and `_assess_dataset_readiness()` explicitly scores `raw_3d_hand_landmark_coverage` so datasets with `0%` 3D hand landmarks in `val`/`test` are never mistaken for hand-imitation-ready.
- **Webcam Validation Session-Lineage Leakage Check (`src/imitation/webcam_validation.py`):** `load_training_source_sessions()` checks both direct `episode_id` overlap and shared parent recording sessions, excluding same-session slices (such as `ep_human_bout_180138_00_f0000_0102` and `ep_human_bout_180138_07_f0831_0960`) from held-out webcam validation when their parent session was used in training.

### 1. Curated Schema v2.0 Export Audit (`outputs/demo_dataset_curated`)
- **Generated Artifacts:** [outputs/curated_readiness_report.md](outputs/curated_readiness_report.md), [outputs/curated_readiness_report.json](outputs/curated_readiness_report.json), [outputs/curated_split_manifest.json](outputs/curated_split_manifest.json), [outputs/curated_readiness_dashboard.png](outputs/curated_readiness_dashboard.png)
- **Overall Readiness Verdict:** **`INSUFFICIENT_DATA`** (Only `2` independent recording sessions exist once the `11` slices from `trajectory_20261126_180138.npz` are locked into a single cluster; cannot populate a leakage-free 3-way split, and `0` accepted live-webcam Schema v2.0 episodes are present)

| Readiness Dimension | Status | Measured Value | Heuristic Threshold | Audit Finding |
|---|---|---|---|---|
| `dataset_size_unique_episodes` | **INSUFFICIENT** | `2` independent session clusters / `12` unique accepted episodes (`12` files) | `ready >= 10`, `limited >= 3` | Minimum 3 independent sessions required for leakage-free `train`/`val`/`test` partitions |
| `demonstration_duration_and_frames` | **READY** | `77.66 s` (`1,450` valid frames) | `ready >= 45s / 1000f`, `limited >= 10s / 250f` | Meets raw duration/frame count heuristic, but dominated by 1 legacy v1.0 session (`72.14 s`) |
| `signal_completeness_and_integrity` | **READY** | `100.0%` core completeness, `0` corruptions | `0` corruptions, `ready >= 95%` | All core control/kinematic/force signals are 100% finite and within MuJoCo joint limits |
| `joint_coverage_and_motion_diversity` | **LIMITED** | `39 / 39` active joints (`100.0%`), `60.8%` mean util | `active_fraction >= 35%` | `1` joint (`waist_roll_joint`, $\text{std} = 0.0089\text{ rad}$) has low variation due to hip lock |
| `temporal_and_state_action_alignment` | **READY** | Nominal `21.3 FPS`, `0` sync anomalies | `0` monotonic/dup/drift anomalies, verified causal chain | `11/12` bouts are replayed from legacy v1.0 (`control_timestamps = t + 0.001 s`); `Ref->Actual` mean lag `0.0064 rad` |
| `duplicate_contamination_and_split_feasibility` | **INSUFFICIENT** | `2` unique clusters, `83.3%` same-session contamination, `split_feasible = False` | `>= 3` unique clusters, `0` cross-partition leakage | All `11` `ep_human_bout_180138_*` slices locked in `cluster_001_val`; `ep_20261128_131346_dfd312` in `cluster_000_train`; `test = []` |
| `raw_3d_hand_landmark_coverage` | **LIMITED** | `1 / 12` eps, `8.7%` frames (`tr/va/te = 91% / 0% / 0%`) | `ready >= 60%` frames & non-zero val/test 3D hands | Only `ep_20261128_131346_dfd312` (from `Videos/input1.mp4`) has raw 21x3 3D hand landmarks; all `11` v1.0 slices have `0.0%` |

### 2. Full `outputs/` Directory Audit (Raw + Managed + Curated Files)
- **Generated Artifacts:** [outputs/all_outputs_readiness_report.md](outputs/all_outputs_readiness_report.md), [outputs/all_outputs_readiness_report.json](outputs/all_outputs_readiness_report.json), [outputs/all_outputs_split_manifest.json](outputs/all_outputs_split_manifest.json), [outputs/all_outputs_readiness_dashboard.png](outputs/all_outputs_readiness_dashboard.png)
- **Inventory & True Independent Sessions:** Discovers `27` episode `.npz` files (excluding policy checkpoints and `consolidated_dataset.npz`), deduplicating to `14` unique SHA-256 files (`13` exact duplicates across `demo_dataset/`, `demo_dataset_curated/`, and `input1_traj.npz`) originating from only **`3` genuinely independent recordings**:
  1. `Videos/input1.mp4` $\to$ `ep_20261128_131346_dfd312` (`139` frames, `5.52 s`, 25.00 FPS, pre-recorded MP4 video, Schema v2.0 `accepted`, `94.15/100`, L/R 3D hands `59.7%` / `85.6%`).
  2. `outputs/trajectory_20261126_180138.npz` (`1,316` frames, `72.61 s`, Legacy Schema v1.0, `0%` raw 3D hand landmarks; sliced into the `11` `ep_human_bout_180138_*` files, now locked together into `1` session cluster).
  3. `outputs/trajectory_20261128_230756.npz` $\to$ `ep_20261128_180455_54e7be` (`1,512` frames, `180.79 s`, live webcam `monocular_rgb_640x480`, Schema v2.0 **`review_required`**, `81.53/100`, `8.36 FPS` with `98.6%` intervals `> 85 ms`, `91.0%` frames in `neutral_relax`, L/R 3D hands `31.6%` / `14.1%`, excluded from curated dataset).
- **Overall Verdict:** **`INSUFFICIENT_DATA`** (`2` independent accepted session clusters, `88.9%` duplicate/same-session contamination, `split_feasible = False`, `causal_chain = False` due to legacy v1.0 file).

### 3. Real-World Webcam Validation & Generalization Readiness Status
- **Generated Artifacts:** [outputs/webcam_validation_report.md](outputs/webcam_validation_report.md), [outputs/webcam_validation_report.json](outputs/webcam_validation_report.json), [outputs/webcam_validation_dashboard.png](outputs/webcam_validation_dashboard.png)
- On the sole genuinely unseen live-webcam Schema v2.0 recording (`ep_20261128_180455_54e7be`, `1,512` frames, `0` leaked training sessions), **Analytical IK (`non_learning_ik`)** significantly outperforms the current under-trained learned policies (`overall RMSE = 0.2033 rad`, `wrist = 0.0712 rad`, `finger = 0.2534 rad` vs. `BC v1: 0.4720 / 0.7525 / 0.3950 rad` and `Temporal BC v2: 0.5225 / 0.8555 / 0.4147 rad`), reflecting severe training-set starvation (`127` raw 3D hand-landmark frames in training).
- **Required Next Steps Before Valid BC v1 vs. Temporal BC v2 Generalization Experiments:**
  1. Collect at least **`10+` genuinely independent live-webcam Schema v2.0 episodes** with MediaPipe `HandLandmarker` active (`left_hand_3d`/`right_hand_3d` visible across both hands, covering hand open/close, fist formation, individual finger articulation, wrist rotation, wrist flexion/extension, slow/fast speeds, combined wrist+finger, and bimanual motion) at stable capture FPS (`>= 15–25 FPS`, `< 10%` intervals `> 85 ms`).
  2. Capture dedicated held-out live validation scenarios (`A_stationary_hand`, `B_dynamic_movement`, `C_tracking_loss`, `D_environmental_robustness`) via `--record-webcam-validation`.
  3. Re-run `--analyze-dataset` to confirm `split_feasible=True` and non-zero 3D hand landmarks in `train`, `val`, and `test`, then retrain and compare BC v1 vs. Temporal BC v2.

---

## Known Limitations & Unresolved Issues

1. **Monocular 3D Depth & Uncalibrated Intrinsics:** `human_pose_3d` relies on MediaPipe's monocular metric world estimation rather than stereo depth or AprilTag extrinsic calibration; `human_pose_2d` is recorded alongside `human_pose_3d` so future multi-view or depth-calibrated pipelines can re-triangulate 3D poses offline.
2. **Kinematic Upper-Body Execution on Welded Standing Base:** While `q_actual` and `q_dot_actual` are read from MuJoCo `data.qpos`/`data.qvel` after closed-loop `JointPDController` integration and `mj_kinematics` + `mj_collision`, full multi-substep `mj_step` contact dynamics with external manipulable objects is not yet enabled by default (`simulated_contact_forces_n` is `0.0 N` in free-air demonstrations).
3. **Hand Self-Collision Capsule Overlaps:** Adjacent finger collision capsules in `g1_with_revo_hands.xml` report geom overlaps during tight fist closure; adding `<exclude>` pairs for adjacent finger links in the MJCF will clean up self-collision counts.
4. **CPU Live-Webcam Capture Throughput & Real Demonstration Collection Gap:** End-to-end 30 Hz capture (`<= 33.3 ms`) is not achieved on CPU-only monocular webcam inference (`outputs/trajectory_20261128_230756.npz` averaged `8.36 FPS` with `98.6%` intervals `> 85 ms` and `91.0%` `neutral_relax` frames), and `0` accepted live-webcam Schema v2.0 episodes are currently in `outputs/demo_dataset_curated`. Collecting clean multi-session Schema v2.0 webcam recordings with strong hand visibility remains required before valid BC generalization experiments.

---

## Running Automated Unit, Benchmark & Dataset Regression Tests

```bash
uv run pytest -v
```
