# System Architecture Audit: Evolution Toward a Voice-Controlled, Vision-Guided Humanoid Robot

**Pass Level:** Full Mode (`Intake -> Inspect -> Classify -> Question -> Map -> Assess -> Document -> Validate -> Report`)  
**Scope:** Entire `Real Time Imitation` repository (`humanoid-imitation-mvp v0.1.0`), `.venv` Python environment, Unitree G1 + Revo 5-finger MuJoCo assets, and host compute/audio/camera hardware.  
**Rule 0 Guarantee:** No files under `src/imitation/`, `assets/`, `outputs/demo_dataset*`, or existing BC checkpoints were modified for this audit.

---

## Layer 1 — Executive Synthesis

**Primary Recommendation:** Preserve the existing `src/imitation/` pipeline intact as a synchronous human-mimicking and kinematics/control foundation, and implement the new 14-subsystem voice-to-manipulation architecture (Phases 1–9) as modular sibling packages (`src/voice/`, `src/language/`, `src/task_manager/`, `src/perception/`, `src/manipulation/`, `src/planning/`, `src/skills/`, `src/robot/`, `src/safety/`, `src/monitoring/`) driven by a dedicated fixed-base dynamic MuJoCo scene for manipulation.

**Critical & High Audit Findings (Evidence-Backed):**
1. **[Critical — Simulation Physics Mismatch]** `UnitreeG1Simulator.apply_controlled_joints()` in [`src/imitation/sim.py`](../src/imitation/sim.py) overwrites `data.qpos[:] = self._base_qpos` and executes `mj_kinematics` + `mj_comPos` + `mj_collision` without `mj_step()`. It cannot simulate dynamic object contact, friction, lifting, or slip. Phase 5–7 manipulation requires a dynamic tabletop MuJoCo backend with time-stepped `mj_step()` physics.
2. **[Critical — No Actuated Head / Neck DOFs]** Inspecting [`assets/unitree_g1/scene_with_revo_hands.xml`](../assets/unitree_g1/scene_with_revo_hands.xml) (`nq=58, nv=57, nu=51, njnt=52, nbody=53, ncam=2`) confirms `0` neck/head joints: `head_link` is rigidly fused to `torso_link`. Both stereo cameras (`ego_left_cam`, `ego_right_cam`, `fovy=68.0°`) are mounted on `torso_link` at `[0.068, ±0.032, 0.405]`. Commands like *"Look toward the person"* cannot actuate an independent neck; the system must report this honestly and offer optional bounded `waist_yaw_joint` torso rotation (`[-2.618, 2.618] rad` hardware, software-bounded).
3. **[Critical — Asymmetric Revo Finger Kinematics & Absence of Tactile Sensors]** The Revo 5-finger hands (`ntendon=0`, `nsensor=4` IMU-only) have zero tactile or fingertip force sensors in MJCF and inverted closure signs across sides (`left_hand_index_0_joint` in `[-1.571, 0.0]`, `right_hand_index_0_joint` in `[0.0, 1.571]`, finger torque limits `[-1.4, 1.4] Nm`, thumb_0 `[-2.5, 2.5] Nm`, plus adjacent finger capsule overlaps during tight fist closure noted in `README.md`). Grasp planning and verification cannot rely on real tactile hardware sensors unless added/calibrated; MuJoCo contact inspection (`mj_contactForce`) + kinematic enclosure/lift verification must be explicitly separated from physical hardware assumptions.
4. **[High — Monolithic App Orchestrator & Retargeter Size]** [`src/imitation/app.py`](../src/imitation/app.py) (`1,415` lines) imports `16` internal modules directly, and [`src/imitation/retargeting.py`](../src/imitation/retargeting.py) (`2,972` lines) mixes coordinate transforms, bimanual IK, Revo hand grip heuristics, and continuity state machines. New subsystems must import standalone reusable primitives (`SafetySupervisor`, `AdaptiveTrajectoryGenerator`, `JointPDController`) rather than extending `app.py`.
5. **[High — Constrained Host Compute & Missing Runtime Dependencies]** Host hardware is `Intel Core i7-6650U` (`2` cores / `4` threads @ `2.20 GHz`), `7.6 GiB` RAM (`~2.8 GiB` available, `3.7 GiB` swap active), Intel iGPU, ALSA mic (`hw:0,0`) with `sounddevice==0.5.6`, and RGB-only webcam (`/dev/video0`, `640x480@30fps`). Currently `.venv` lacks `faster-whisper`, `pyyaml`, `onnxruntime`, `ultralytics`, `open3d`, and `unitree_sdk2py`. Running concurrent neural models (YOLO + Whisper + MediaPipe) on 2 CPU cores requires sequential/on-demand inference, `int8` CPU models (`tiny.en`), bounded queues, and zero concurrent heavy PyTorch backbones.

---

## 1. Intake, Inspection Scope & Classification

- **Inspection Targets Verified:**
  - Root & package config: [`pyproject.toml`](../pyproject.toml) (`requires-python >=3.11,<3.13`, core deps `mediapipe`, `mujoco`, `numpy`, `opencv-python`, `scipy`; dev `pytest`), [`README.md`](../README.md).
  - Source tree (`src/imitation/`, 20 files, `25,382` LOC), utilities (`scripts/`, 3 files, `1,520` LOC), regression suite (`tests/`, 9 files, `6,153` LOC, **72 passing tests** observed prior to Phase 0).
  - MJCF model inspection (`mujoco==4.0.1`) on [`assets/unitree_g1/scene_with_revo_hands.xml`](../assets/unitree_g1/scene_with_revo_hands.xml) (51 actuators, 52 joints: 12 lower-body + 3 waist + 14 arm/wrist + 22 Revo finger DoF).
  - Environment probe: Python `3.12.13`, `sounddevice==0.5.6`, `/dev/video0`, `/dev/snd/pcmC0D0c`, CPU `i7-6650U`, RAM `7.6 GiB`.
- **Classification by System Area:**
  - *Motion Control, Safety & Imitation (`src/imitation/`):* Observed (`20` modules).
  - *Simulation Assets (`assets/unitree_g1/`, `assets/models/`):* Observed (Unitree G1 + Revo hands STL/XML + MediaPipe pose/hand `.task` models).
  - *Voice, NL Understanding, Task Manager, Object Perception/3D Localization, Grasp Planning, Skill Library, Config YAML, Unified Robot HAL, External Safety E-Stop:* **Not Present / Missing** (`0` files under `config/`, `src/voice/`, etc.).
  - *Database / Remote Services / Physical SDK:* Not observed / offline-only by design.

---

## 2. Map of Existing Components & Reuse Classification

| Module (`src/imitation/`) | LOC | Responsibility | Internal Deps | Reuse Verdict | Integration Role in New System |
|---|---:|---|---|---|---|
| `trajectory.py` | 575 | `SafetySupervisor`, `AdaptiveTrajectoryGenerator` (3rd-order jerk-limited ref + lookahead braking + anti-windup leash) | `0` (`[]`) | **Direct Reuse** | Core safety envelope & C2 trajectory generator for all skills & manipulation |
| `controller.py` | 286 | `JointPDController` (critically-damped 2nd-order PD + `ff=0.82` + `forcerange` torque clamping matching G1 XML) | `0` (`[]`) | **Direct Reuse** | Low-level actuator command & torque saturation tracking in sim backend |
| `filters.py` | 211 | `OneEuroFilter`, legacy `JointSafetyFilter` | `0` (`[]`) | **Direct Reuse** | Signal smoothing (`OneEuroFilter`) for head/target/vision streams |
| `retargeting.py` | 2,972 | `CONTROLLED_JOINTS` (39 DoF), task-space arm/wrist DLS IK, Revo 5-finger curl/thumb coupling, `HandContinuityStateMachine`, `_has_upper_body_self_collision()` | `perception` | **Wrap / Adapt** | Reuse `CONTROLLED_JOINTS`, joint limit tables, self-collision check & arm/wrist DLS IK behind `planning/` adapter |
| `sim.py` | 519 | `UnitreeG1Simulator` (welded standing base `z=0.793`, `mj_kinematics` + `mj_collision`, EGL renderer, `ego_left_cam`/`ego_right_cam`) | `0` (`[]`) | **Wrap + Extend Separately** | Wrap for kinematic gesture execution (`Wave`, `RaiseHand`); add separate dynamic `mj_step` tabletop simulator for Phases 5–8 |
| `perception.py` | 1,633 | `PoseHandTracker`, `_HandIdentityTracker`, `_SynchronousHandStabilizer`, `estimate_head_orientation` | `filters` | **Wrap / Isolate** | Reuse optionally to locate `"the person"` (`pose_3d` / torso bearing) or keep dedicated to human imitation |
| `robust_diagnostics.py` | 465 | `HandTrackingDiagnostics`, `RobotFeasibilityDiagnostics` (`IKFailureRecord`) | `perception`, `retargeting` | **Direct Reuse** | Reuse feasibility & IK failure telemetry inside `monitoring/` |
| `visualization.py` | 202 | `draw_skeleton_overlay`, `compose_side_by_side` + binocular PIP | `metrics`, `perception` | **Adapt** | Extend or pair cleanly with object bbox/3D axes debug overlays |
| `metrics.py`, `dataset.py`, `analytics.py`, `benchmark.py` | 6,629 | Schema v2.0 recording, dataset readiness/leakage audit, 15-scenario motion reliability benchmark | various | **Keep + Reuse Benchmarks** | Keep regression tests active; reuse `TrajectoryRecorder` patterns for task logging |
| `imitation_learning.py`, `temporal_bc.py`, `policy_benchmark.py`, `hand_diagnostics.py`, `webcam_validation.py`, `rl_env.py` | 11,484 | BC v1 / TCN v2 policies, RL residual env, hand jitter & webcam validation suites | various | **Keep Isolated (Untouched)** | Do not alter checkpoints or datasets; keep 72 tests passing as regression gate |
| `app.py` | 1,415 | Monolithic CLI entrypoint (`humanoid-imitate`), `_LatestCameraReader`, `_AsyncVideoWriter` | `16` modules | **Keep Intact / Reuse Utilities** | Keep existing imitation CLI intact; expose shared camera/writer pattern or new modular scripts under `scripts/` |

---

## 3. Missing Components Inventory (Subsystems A–N)

| Subsystem | Required Capabilities | Status in Repo |
|---|---|---|
| **A. Voice Input & VAD** | Microphone stream (`push_to_talk` & continuous), device config, energy/neural VAD, interruption handling | **Missing** (`sounddevice==0.5.6` present; no wrapper module) |
| **B. Speech Recognition (STT)** | Structured `{transcription, confidence, language}`, CPU `int8` local model (`faster-whisper`), completeness check | **Missing** |
| **C. NL Command Understanding** | Typed `TaskCommand` schema (14 actions), attribute/object/destination/arm extraction, ambiguity/low-conf rejection, `CommandValidator` | **Missing** |
| **D. Task Execution Manager** | Explicit 15-state FSM (`IDLE`..`EMERGENCY_STOP`), unique `task_id`, timeouts, cancellation, duplicate-prevention, structured trace | **Missing** |
| **E. Visual Object Detection & Tracking** | `Camera` abstraction, YOLO detector interface, frame-to-frame IoU/feature tracker, duplicate filtering, debug overlays | **Missing** |
| **F. 3D Localization & Calibration** | `RGB` / `RGB-D` / `Stereo` camera interfaces, intrinsics/extrinsics YAML calibration, camera->robot TF (`m` only), uncertainty flags | **Missing** (no calibration pipeline; `/dev/video0` RGB only) |
| **G. Scene Representation & Target Selection** | Object registry matching class + attributes + spatial relations (`"closest to table edge"`), multi-candidate clarification | **Missing** |
| **H. 5-Finger Revo Grasp Planning** | Bottle cylinder geometry fit, Revo palm approach pose, feasible asymmetric thumb/finger closure targets, grasp verification | **Missing** |
| **I. Object-Centric Motion & Reach Planning** | Task-space planner checking robot + object + table collision, singularities, limits (`SafetySupervisor`), separate reach/grasp/lift/place strategies | **Partial** (self-collision/IK exists in `retargeting.py`; table/object collision & grasp phases missing) |
| **K. Unified Robot Hardware Interface** | `RobotInterface` separating MuJoCo backends (kinematic & dynamic) from physical Unitree G1 SDK2 adapter (gated by operator flag) | **Missing** |
| **L. Action Verification System** | Multi-modal post-action verification (joint delta, EE pose error, contact forces in sim, visual lift/placement displacement) | **Missing** |
| **M. Safety & Emergency Control** | Thread-safe `EmergencyStopController` independent of STT, watchdog, stale-state/stale-pose rejection, safe idle | **Partial** (`SafetySupervisor` covers kinematics; system-level E-Stop & watchdog missing) |
| **N. Config & Structured Task Monitoring** | YAML config directory (`config/`), per-task JSON trace logs (`transcription -> plan -> verification`), CPU/RAM telemetry | **Missing** |

---

## 4. Architecture Debt, Boundary Violations & Flow Conflicts

1. **Debt — `app.py` God-Orchestrator (`Medium`, `Direct`):** `src/imitation/app.py` combines CLI parsing, camera I/O, video encoding, keyboard handling, MediaPipe perception, IK, BC inference, and MuJoCo stepping in one 1,415-line file importing 16 modules. *Smallest safe correction:* Leave `app.py` intact for human imitation; build the voice-guided system cleanly in new sibling packages under `src/`.
2. **Boundary Violation — Physics Reset Overwriting Contact State (`Critical`, `Direct`):** `UnitreeG1Simulator.apply_controlled_joints()` (`src/imitation/sim.py:376`) hard-resets `self.data.qpos[:] = self._base_qpos` every frame and skips `mj_step()`, preventing dynamic object persistence. *Smallest safe correction:* Introduce a separate `MuJoCoDynamicBackend` in `src/robot/mujoco_backend.py` using `mj_step()` substeps while keeping `UnitreeG1Simulator` untouched for imitation tests.
3. **Convention Drift — Mirror Mode Default (`Medium`, `Direct`):** `UnitreeG1Retargeter(..., mirror_robot=True)` intentionally maps human-left to robot-left (`app.py:mirror_robot=False` unmirrored mode sets `swap_sides=True`). Explicit `ArmSide.LEFT` / `ArmSide.RIGHT` voice commands (`"Wave your right hand"`) operate strictly in **robot anatomical coordinates**, so skill planners must map `ArmSide.RIGHT` -> `RIGHT_ARM_IK_JOINTS` / `RIGHT_HAND_JOINTS` directly, bypassing webcam mirror swaps.
4. **Model Debt — Unactuated Head Link & Adjacent Finger Capsule Overlap (`High`, `Direct`):** Confirmed via MJCF inspection and `README.md:288`. *Smallest safe correction:* Never claim neck pitch/yaw actuation; exclude adjacent parent-child links in MuJoCo contact checks cleanly and model object contact separately during Phase 6 grasping.

---

## 5. Proposed Modular Architecture

```mermaid
flowchart LR
    MIC["Voice / Audio Input\nsrc/voice/audio_input.py"] --> VAD["VAD\nsrc/voice/vad.py"]
    VAD --> STT["Speech Recognition\nsrc/voice/speech_recognition.py"]
    STT --> NLU["Command Parser & Validator\nsrc/language/"]
    NLU --> TM["Task Execution Manager (FSM)\nsrc/task_manager/"]

    CAM["Camera Abstraction (RGB / RGB-D / Stereo)\nsrc/perception/camera.py"] --> DET["YOLO Detector & Tracker\nsrc/perception/"]
    DET --> LOC["3D Localizer & TF (m)\nsrc/perception/object_localization.py"]
    LOC --> SEL["Scene & Target Selector\nsrc/perception/object_selection.py"]
    SEL --> TM

    TM --> SKILLS["Skill Library\nsrc/skills/"]
    SKILLS --> GRASP["Revo Grasp Planner\nsrc/manipulation/"]
    SKILLS --> PLAN["Motion & IK Planner\nsrc/planning/\n(reuses Retargeter IK)"]
    GRASP --> PLAN
    PLAN --> SAFE["Safety & SafetySupervisor\nsrc/safety/ + trajectory.SafetySupervisor"]
    SAFE --> ROB["RobotInterface HAL\nsrc/robot/\n(MuJoCo Kin/Dyn | Gated Unitree SDK2)"]
    ROB --> VER["Action Verifier\nsrc/manipulation/ & src/skills/"]
    VER --> TM

    ESTOP["Independent EmergencyStop & Watchdog\nsrc/safety/ (Bypass STT)"] -->|Immediate Halt / Cancel| SAFE
    ESTOP -->|Abort Task| TM
    TM --> MON["Structured Task Logger & Metrics\nsrc/monitoring/"]
```

---

## 6. Hardware Assumptions, Dependencies & Decisions Requiring Input

### Confirmed Facts (Directly Observed)
- **Compute:** Intel Core `i7-6650U` (`2` cores / `4` threads, `2.20 GHz`), `7.6 GiB` RAM (`~2.8 GiB` free), Intel iGPU (no CUDA GPU).
- **Audio & Vision I/O:** ALSA `hw:0,0` capture/playback (`sounddevice==0.5.6`), `/dev/video0` monocular RGB UVC camera (`640x480@30fps`). No RGB-D camera detected.
- **Installed Packages:** `mujoco==4.0.1`, `mediapipe==1.2.3`, `opencv-python==5.1.0.95`, `numpy==2.2.6`, `scipy==1.18.1`, `sounddevice==0.5.6`, `pytest==9.2.0`.
- **Missing Optional Packages:** `faster-whisper`, `onnxruntime` (for Silero VAD ONNX), `pyyaml` (stdlib YAML-subset fallback can cover flat configs cleanly), `ultralytics`, `open3d`, `unitree_sdk2py`.

### Explicit Hardware Assumptions (Until User Specifies Otherwise)
- **Phase 1–3:** Push-to-talk default audio via `hw:0,0` (`16 kHz` mono), CPU `int8` `faster-whisper` (`tiny.en`) when installed (local cache only, zero auto-download), monocular `/dev/video0` or recorded video for YOLO 2D detection/tracking tests.
- **Phase 4–8:** True metric 3D localization & dynamic bottle manipulation will be validated against a **simulated MuJoCo `ego_depth` / RGB-D tabletop scene** (`unitree_g1` + fixed table + cylindrical bottle, meters), with strict monocular uncertainty labeling on `/dev/video0` RGB frames.
- **Phase 9:** Physical Unitree G1 adapter will remain a gated, explicit-opt-in configuration shell verified against official `unitree_sdk2py` interfaces if/when installed, never emitting live motor commands by default.

### Decisions Genuinely Requiring User Input (Before Relevant Phases)
1. **Before Phase 1 live microphone ASR / Phase 3 YOLO:** Should we install lightweight CPU packages into `.venv` (`faster-whisper`, `ultralytics`, `pyyaml`, `onnxruntime`) and download tiny local CPU checkpoints (`tiny.en` ~75 MB, `yolov8n` ~6 MB), or keep Phase 1/3 runtime tests strictly offline/local-cache-only until approved?
2. **Before Phase 4 (Real 3D Manipulation):** Which depth sensor (e.g., Intel RealSense D435i/D455, Orbbec, ZED stereo, or simulation-only RGB-D for now) will be attached for real-world 3D localization?
3. **Before Phase 9 (Hardware Deployment):** Target Unitree G1 firmware / `unitree_sdk2py` low-level topic conventions (`rt/lowcmd` arm/waist + Inspire/Revo hand ROS2/DDS topic) and physical network/estop hardware interface.

---

## 7. Phased Implementation Plan & Risk Register

- **Phase 0 (Complete):** Repository audit, dependency/MJCF inspection, architecture design (`docs/system_architecture_audit.md`).
- **Phase 1 (Complete):** `config/voice.yaml`, `src/voice/` (audio capture, VAD, STT interface), `src/language/` (14-action schema, parser, validator), `src/safety/emergency_stop.py`, `scripts/listen_and_transcribe.py`, unit tests & `docs/phase1_milestone_report.md`.
- **Phase 2 (Complete):** `src/robot/` (MuJoCo kinematic adapter + disabled physical G1 shell), `src/skills/` (`WaveSkill`, `RaiseHandSkill`, `GreetSkill`, trajectory + `SafetySupervisor` + `JointPDController` reuse), `src/task_manager/` (15-state FSM, timeouts, cancellation, E-Stop latch), `scripts/run_voice_demo.py`, unit & integration tests, and `docs/phase2_milestone_report.md`.
- **Phase 3:** `src/perception/` camera abstraction, lightweight object detector (YOLO interface + color/contour fallback detector), multi-frame IoU tracker, target selection + clarification on multi-object ambiguity.
- **Phase 4:** RGB-D/stereo/monocular camera interfaces, camera calibration (`config/camera.yaml`), simulated MuJoCo RGB-D tabletop scene, point-cloud localization (`camera -> torso -> robot` transform in meters) + uncertainty bounds.
- **Phase 5:** Object-centric reach & collision-aware motion planner (robot + table + bottle collision checking) -> reach verified in MuJoCo without violations.
- **Phase 6:** Dynamic `mj_step()` tabletop MuJoCo scene (`table + bottle`), Revo 5-finger asymmetric cylindrical grasp planner & contact/closure verification (`src/manipulation/`).
- **Phase 7:** Lift, hold, transport, place & release skills + post-action visual/kinematic/contact verification.
- **Phase 8:** End-to-end voice -> manipulation execution loop (`scripts/run_full_pipeline.py`), E-Stop latency & CPU/RAM benchmarks.
- **Phase 9:** Physical Unitree G1 hardware verification & deployment checklist (non-autonomous, operator-gated).

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| CPU saturation & swap thrashing (`7.6 GiB` RAM, 2C/4T `i7-6650U`) | High | High | Keep models lazy-loaded, sequential/on-demand during task phases, `int8` CPU inference, bounded queues |
| Silent breaking of existing imitation pipeline (72 tests) | Low | High | Strict isolation in sibling `src/*` packages; run full `pytest` regression suite every phase |
| Asymmetric Revo left/right joint sign errors causing bent-back fingers | High | Medium | Read exact joint bounds dynamically from `model.jnt_range` via helper rather than hardcoding symmetric angles |
| False claim of 3D grasping from monocular `/dev/video0` | Medium | Critical | Hard-tag `depth_source="monocular"` with `metric_valid=False` so manipulation skills reject monocular-only targets |

---

## 8. Validation Gate Answers

1. **Claim Traceability:** Every line count, module name, joint range, actuator force range (`±88/±50/±25/±5/±2.5/±1.4 Nm`), camera extrinsics, CPU/RAM figure, and installed package list above was observed directly via file reads, Python AST inspection, `mujoco==4.0.1`, `.venv/bin/python` introspection, and `lscpu`/`free -h`/`ls /dev/video*`. Hardware choices beyond `/dev/video0` and `hw:0,0` are explicitly labeled under *Explicit Hardware Assumptions*.
2. **Scope Alignment:** Audit matches Phase 0 requirements plus user's long-term Phases 1–9 architecture. No existing files were modified during Phase 0.
3. **Handoff Readiness:** Open decisions (`.venv` model/package installs, RGB-D camera model, G1 physical SDK2 specs) and exact next steps (Phase 1 implementation) are explicitly documented.
