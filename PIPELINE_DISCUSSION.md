# Project Discussion & Viva Guide (Simple Walkthrough)

This guide explains **everything in our pipeline in plain language** so you can answer any question in a viva or technical discussion without getting confused between built-in libraries and the algorithms we wrote ourselves.

---

## 1. Built-In Libraries vs. What We Wrote Ourselves

When your sir asks *"Did you use a built-in thing or your own algorithm?"*, here is the exact split:

| Part of Pipeline | Built-In Library / Pretrained Model | What WE Wrote (`src/`) & Which Algorithm It Implements |
|---|---|---|
| **Camera Capture** | **Built-in:** `opencv-python` (`cv2.VideoCapture`, `cv2.flip`) | `_LatestCameraReader` (`src/imitation/app.py`) drops old buffered frames so there is no camera lag. |
| **Raw Points (75 Landmarks)** | **Built-in:** Google **`mediapipe`** (`PoseLandmarker` + `HandLandmarker`) | Calls `.detect_for_video()` inside `PoseHandTracker.process()` (`src/imitation/perception.py`). |
| **THE MIDDLE PART (Cleaning & Smoothing Points)** | **No built-in library!** (Just `numpy` math) | **`OneEuroFilter.filter()`** (`src/imitation/filters.py`) + **`_enforce_anatomical_consistency_and_outlier_gate()`** + **`_HandIdentityTracker`** + **`compute_palm_basis_3d()`** (`src/imitation/perception.py`). |
| **How Fingers Bend & Arms Move (Retargeting / IK)** | **No built-in retargeting library!** Uses **`mujoco.mj_jacBody`** (Jacobian helper) + **`numpy.linalg.svd`** | **`_joint_bend_angle()`** (2-vector dot product + `arccos`), **`_finger_curl_pair()`** (long-chord + phalanx bend), **`_compute_revo_5finger_hand_joints()`**, **SVD Damped Least-Squares IK** (`_solve_arm_ik_with_diagnostics()`), and **3-DoF Wrist Orientation IK** (`src/imitation/retargeting.py`). |
| **Safety Trajectory & Motor Control** | **No built-in controller library!** | `AdaptiveTrajectoryGenerator` + `SafetySupervisor` (`src/imitation/trajectory.py`) and Analytical PD + Velocity Feedforward `JointPDController` (`src/imitation/controller.py`). |
| **Robot Simulation** | **Built-in:** DeepMind **`mujoco`** (`mj_kinematics`, `mj_collision`, `mj_contactForce`, `mj_step`) | `UnitreeG1Simulator` (`src/imitation/sim.py`) on the Unitree G1 + Revo 5-Finger model. |
| **Voice Commands** | **Built-in:** `sounddevice` (mic), `scipy.signal` (Butterworth filter & `resample_poly`), **`faster-whisper`** (`models/whisper-tiny.en` pretrained offline model) | `EnergySpectralVAD` (`src/voice/vad.py`), `capture_audio_segments()` (`src/voice/capture.py`), `NaturalLanguageCommandParser`, `CommandValidator`, `EmergencyStopController`, and `VoiceCommandOverrideController` (`src/imitation/voice_bridge.py`). |
| **Dataset Storage** | **Built-in:** `numpy.savez_compressed` (`.npz`) + `json` | **Schema v2.0** `TrajectoryRecorder`, `EpisodeValidator`, `DemonstrationQualityAssessor` (`src/imitation/dataset.py`), and anti-leakage `analytics.py`. |

---

## 2. What Is in the Middle Between MediaPipe Points and Retargeting?

In `src/imitation/app.py` (lines 1106–1110), our loop literally runs:

```python
obs = tracker.process(frame_bgr, timestamp_ms=int(timestamp * 1000.0), mirrored=mirrored)
retarget_res = retargeter.retarget(obs)
```

- **Main Function in the Middle:** **`PoseHandTracker.process()`** in `src/imitation/perception.py`.
- **Famous Smoothing Algorithm Inside It:** **`OneEuroFilter.filter()`** (Casiez et al., 2012) in `src/imitation/filters.py`.

### Why Couldn't We Feed MediaPipe Points Directly to Retargeting?
MediaPipe gives **75 raw 3D points** (**33 Body Pose** + **21 Left Hand** + **21 Right Hand** — *not* 51!). On a normal webcam, raw points:
1. **Jitter/shake** even when your hand is completely still.
2. **Jump across the screen in 1 frame** if your arm gets blocked for 30 ms.
3. **Stretch/shrink bone lengths** when you point your arm toward the camera (monocular depth error).
4. **Swap `"Left"` and `"Right"` hand labels** when your two hands cross in front of each other.

### What Exact 4 Steps Clean Those Points Before `retarget()`?
1. **Image-Edge Confidence Weighting (`PoseHandTracker.process`):** Landmarks near the 4–6% screen edges have their confidence faded smoothly (`pose_vis = raw_conf * (0.15 + 0.85 * border_weight)`).
2. **Velocity & Bone-Length Gate (`_enforce_anatomical_consistency_and_outlier_gate`):**
   - Clamps any 1-frame body jump faster than **`4.2 m/s`**.
   - Measures your upper-arm and forearm lengths using an online moving average (`0.96/0.04`) and clamps them within **`±20%` (`[0.80, 1.20] × ref`)** so your arm doesn't shrink/stretch weirdly.
3. **One-Euro Filter (`OneEuroFilter.filter`):**
   - **How it works:** It changes its cutoff frequency dynamically based on speed:
     $$\text{cutoff} = (\text{min\_cutoff} + \beta \cdot |\hat{\dot{x}}|) \cdot \text{conf\_scale}$$
   - **Still hand (`speed ≈ 0`):** Cutoff stays low → **heavy smoothing → almost zero shaking**.
   - **Fast hand (`speed` is high):** Cutoff rises automatically → **light smoothing → almost zero lag**.
4. **Hand Identity & Palm Frame (`_HandIdentityTracker.assign` + `_HandStabilizer` + `compute_palm_basis_3d`):**
   - Drops background distractor hands (`> 0.24` away from pose wrists).
   - Tracks hands across frames using predicted position + pose-wrist distance + IoU overlap checks so hands don't flip left ↔ right.
   - Builds a `3×3` orthonormal **palm rotation matrix** (`palm_basis = [x_fwd, y_ortho, z_normal]`) from `HAND_WRIST`, `INDEX_MCP`, `RING_MCP`, and `PINKY_MCP`.

---

## 3. How Fingers Bend (Two-Vector Angle Math)

**Yes — you are 100% right!** Finger bending is computed directly using **two bone vectors and the dot-product angle formula** in **`_joint_bend_angle(a, b, c)`** (`src/imitation/retargeting.py`, lines 144–149):

```python
def _joint_bend_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Returns bend angle in radians (0 = straight, pi = fully folded back) at joint b."""
    v1 = _safe_normalize(b - a, np.array([1.0, 0.0, 0.0]))
    v2 = _safe_normalize(c - b, np.array([1.0, 0.0, 0.0]))
    cos_ang = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return math.acos(cos_ang)
```

### Step-by-Step: How the 21 Hand Landmarks Become Finger Joint Angles

Suppose we look at **one finger** (say your Index finger):
MediaPipe gives 4 points along it plus the wrist:
`HAND_WRIST (0)` → `MCP knuckle (5)` → `PIP middle joint (6)` → `DIP top joint (7)` → `TIP (8)`

1. **Make Two Vectors Meeting at Joint `b`:**
   - Vector 1 (`v1`): points along the first bone segment from `a` to `b`, normalized to length `1`: `v1 = (b - a) / ||b - a||`
   - Vector 2 (`v2`): points along the next bone segment from `b` to `c`, normalized to length `1`: `v2 = (c - b) / ||c - b||`

2. **Compute the Angle Between Those Two Vectors:**
   $$\theta = \arccos(\text{clip}(\mathbf{v}_1 \cdot \mathbf{v}_2, -1, 1))$$
   - If the finger is **completely straight**, `v1` and `v2` point in the exact same direction (`dot = 1.0` → **`θ = 0 rad`**).
   - If the finger bends **90 degrees**, `dot = 0.0` → **`θ = π/2 rad` (1.57 rad)**.
   - The bigger `θ` is, the more curled the finger is!

3. **Why We Use Long-Chord Vectors Too (`_finger_curl_pair`, lines 259–282):**
   - A single finger bone (`PIP → DIP`) is tiny (~`1.5 cm`). A tiny `4.5 mm` depth error from a single webcam causes a huge false angle spike if we only use short adjacent bones.
   - So `_finger_curl_pair()` computes BOTH:
     - **Short inter-phalanx angles:** `WRIST→MCP→PIP`, `MCP→PIP→DIP`, `PIP→DIP→TIP`
     - **Long-chord angles (2.5×–3.5× longer baseline, 100% scale-invariant):** `WRIST→MCP→DIP`, `WRIST→MCP→TIP`, `MCP→PIP→TIP`
   - It blends them into normalized `[0, 1]` curl ratios:
     - Proximal knuckle curl `c0 = 0.35 * raw_c0 + 0.65 * long_c0`
     - Distal curl `c1 = 0.30 * raw_c1 + 0.70 * long_c1`

4. **Tendon Coupling, Synergy & Thumb Opposition (`_compute_revo_5finger_hand_joints`, lines 314–398):**
   - Real human fingers have tendon coupling: bending a knuckle slightly curls the tip (`idx_1 = 0.78 * idx_1 + 0.22 * idx_0`), and ring/pinky share synergy (`ring = 0.80*ring + 0.12*mid + 0.08*pinky`).
   - For the **Thumb**, we also measure long-chord bend (`WRIST→THUMB_CMC→THUMB_TIP`, `THUMB_CMC→THUMB_MCP→THUMB_TIP`) plus normalized **thumb opposition** (`distance(THUMB_TIP, INDEX_MCP) / palm_width`) so pinching/grasping brings the thumb across the palm.
   - Finally, those curls map into **11 Revo finger joint angles per hand** (`22` finger DoF total across both hands).

---

## 4. How Arm & Wrist Retargeting Works (39 Total DoF)

After cleaning points with `OneEuroFilter`, `UnitreeG1Retargeter.retarget()` (`src/imitation/retargeting.py`) turns human body points into robot angles:
1. **Stationary Micro-Deadband:** Ignores movements `< 1.2 cm` (`0.012 m`) so standing still causes zero arm drift.
2. **Coordinate System Conversion (`R_pelvis_from_mp` + `_compute_human_body_frame`):**
   - MediaPipe uses **`+X right, +Y down, -Z forward`**.
   - Unitree G1 / MuJoCo uses **`+X forward, +Y left, +Z up`**.
   - We build a gravity-stabilized torso basis `[x_fwd, y_left, z_up]` and convert human arm directions into robot coordinates.
3. **Link-Length Workspace Scaling (`human_arm_dirs_world`):** Scales human upper-arm & forearm *unit directions* to Unitree G1's exact robot arm lengths (instead of copying raw meters).
4. **SVD Damped Least-Squares Arm IK (`_solve_arm_ik_with_diagnostics`):** Uses MuJoCo body Jacobians (`mujoco.mj_jacBody`) for both elbow and wrist (`6×4` stacked Jacobian) with **SVD singularity damping** (safe when arm is straight) + a **cubic joint-limit barrier**.
5. **3-DoF Wrist Orientation IK (`_solve_wrist_orientation_ik`):** Aligns the robot hand rotation to the stabilized `3×3` `palm_basis` using rotational Jacobian `jacr`.
6. **Total Output (`RetargetResult`):** **`q_controlled` (39 radians)**: `3` waist + `7` left arm + `11` left hand + `7` right arm + `11` right hand.

---

## 5. How We Fixed Hand Jitter

Audited in `src/imitation/hand_diagnostics.py` across 5 seeds × 5 test regimes (`-69.0%` stationary RMS, `-90.9%` wrist RMS):
1. **Removed odd/even `hand_stride=2` wrist snapping:** Used stabilized `palm_basis` consistently and geodesic rotation-matrix error instead of jumping near `atan2` `±π` cuts.
2. **Replaced noisy short-bone `acos` alone with long chords + `_smooth_hand_update()`:** Uses a **3-step directional persistence ratio** (`|net_disp_3| / total_variation_3`), 3-tap median on direction reversals, cross-finger grasp coherence (if all 4 fingers close together, respond quickly; if 1 joint jitters randomly, hold it steady), and adaptive deadband.
3. **Added `_HandContinuityStateMachine`:** Holds the last safe pose during short occlusion (`<= 2.0 s`), blends smoothly back on recovery (`0.25 s`), and only relaxes gently after `> 2.0 s` loss.
4. **Fixed controller velocity lead (`src/imitation/controller.py`):** Finger actuators have tiny stiffness (`kp = 4.5`), so `kd / kp` previously caused a `0.565 s` (17-frame) over-prediction spike. Changing finger lead to `(2 * damp_ratio / omega) * ff` (`~0.012 s`) and `damp_ratio = 0.60` eliminated chatter.

---

## 6. Voice Commands & How Voice Is Stored

- **Pipeline (`src/voice/`, `src/language/`, `src/safety/`, `src/imitation/voice_bridge.py`):**
  1. `SoundDeviceAudioInput` captures `30 ms` mono frames and resamples (`scipy.signal.resample_poly`) to **`16,000 Hz`**.
  2. `EnergySpectralVAD` applies a **2nd-order `100 Hz` Butterworth high-pass filter**, calibrates `0.25 s` noise floor at startup, checks FFT `100–3800 Hz` band energy + spectral flatness + ZCR with `3`-chunk onset confirmation and dual-threshold hysteresis, and bridges natural pauses `<= 1.2 s` (`capture_audio_segments`).
  3. `FasterWhisperRecognizer` attenuates PipeWire float32 overdrive (`gain = 0.85/peak` when `> 0.95`), adds `0.15 s` zero edge padding, decodes **offline** using `models/whisper-tiny.en` (CPU INT8, `beam_size=3`), filters noise hallucinations, and computes calibrated confidence.
  4. `NaturalLanguageCommandParser` + `CommandValidator` enforce **`0.60` confidence thresholds** (`config/voice.yaml`), recognize **15 `ActionType`s**, and prioritize **`STOP`/`CANCEL`** via `EmergencyStopController`.
  5. In `humanoid-imitate --voice`, `BackgroundVoiceListener` + `VoiceCommandOverrideController` smoothly blend `wave`, `raise_hand`, and `greet` into live mimicking (`_quintic` + `_raised_cosine_envelope`) and freeze on `stop` (`[u]` unlocks).
- **How Voice Is Stored:**
  - **ASR Model:** Stored offline in `models/whisper-tiny.en/` (`model.bin` `73 MB` tracked via **Git LFS**, plus `config.json`, `tokenizer.json`, `vocabulary.txt`).
  - **Settings:** Stored in `config/voice.yaml`.
  - **Live Microphone Audio:** Kept **ephemerally in RAM** inside a bounded `queue.Queue(maxsize=256)` (~`7.68 s`), never saved to disk unless you record/supply a `.wav` file (`WavFileAudioInput`).
  - **Voice Command Logs:** Saved as structured **`TaskRecord` JSON** (`--log-file` or stdout JSON in `run_robot_assistant.py` / `listen_and_transcribe.py`).

---

## 7. How the Demonstration Dataset Is Stored (`Schema v2.0`)

Recorded via `TrajectoryRecorder` (`src/imitation/metrics.py`) and curated by `DemonstrationDatasetManager` (`src/imitation/dataset.py`):
- **File Layout (`outputs/demo_dataset/` and `outputs/demo_dataset_curated/`):**
  - `episodes/<episode_id>.npz`: Compressed NumPy archive (`np.savez_compressed`) storing **37 synchronized time-series arrays + 10 scalar metadata keys** separated into 5 tiers (`Metadata/Sync`, `Human Observations`, `IK Targets`, `Trajectory Refs`, `Controller Commands`, `Simulator & Safety Telemetry`).
  - `episodes/<episode_id>.meta.json`: JSON sidecar storing validation diagnostics + 5-pillar quality score (`0–100`).
  - `consolidated_dataset.npz` + `export_manifest.json`: Atomic staging export of `VALID + ACCEPTED` episodes with SHA-256 checksums and `episode_boundaries` slices for ML training (BC v1 / Temporal BC v2).
- **Anti-Leakage Audit (`src/imitation/analytics.py`):** Locks slices from the same recording session into one indivisible cluster so `train / val / test` never leak, and checks 3D hand visibility across partitions.

---

## 8. Quick Viva Q&A (Ready to Say Out Loud)

- **Q: *"What algorithm did you use between MediaPipe points and retargeting?"***
  > *"Sir, the main smoothing algorithm in between is the **One-Euro Filter** (`OneEuroFilter.filter()`, Casiez et al., 2012) inside `PoseHandTracker.process()`, preceded by a `4.2 m/s` velocity & `±20%` bone-length outlier gate (`_enforce_anatomical_consistency_and_outlier_gate`)."*
- **Q: *"How do you detect how much each finger bends?"***
  > *"Using two normalized bone vectors per joint (`v1 = normalize(b - a)`, `v2 = normalize(c - b)`) and taking `arccos(dot(v1, v2))` inside `_joint_bend_angle()`, blended with longer wrist-to-tip chord angles inside `_finger_curl_pair()` so 4.5 mm camera depth noise doesn't cause finger jitter."*
- **Q: *"What happens during retargeting?"***
  > *"We transform cleaned 3D points from MediaPipe's camera frame to the robot's body frame, scale arm unit vectors to Unitree G1 link lengths, and solve **SVD-Damped Least-Squares Inverse Kinematics** (`_solve_arm_ik_with_diagnostics()`) plus 3-DoF wrist orientation IK to get 39 joint angles."*
