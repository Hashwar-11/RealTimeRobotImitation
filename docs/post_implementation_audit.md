# Post-Implementation Audit: Robustness, Reliability & Real-World Readiness

**Repository:** `Hashwar-11/RealTimeRobotImitation`  
**Audit Date:** 2026-12-16  
**Host Hardware:** Intel Core i7-6650U (2 cores / 4 threads), 8 GiB RAM, Intel Iris 540 GPU (`MUJOCO_GL=egl`, CPU-only execution), `.venv` Python 3.12 (`mujoco==4.0.1`, `cv2==5.1.0`, `numpy==2.2.6`, `scipy==1.18.1`, `sounddevice==0.5.6`).  
**Audit Scope & Non-Interference:** Zero modifications were made to `src/`, `assets/`, `tests/`, `config/`, or `outputs/master_demos/`. All findings below come directly from independent executions stored in `outputs/audit/` via [run_post_implementation_audit.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/scripts/run_post_implementation_audit.py).

---

## Executive Verdict

The core dynamic MuJoCo physics loop, coordinate transform math, hardware refusal guards, E-Stop latch, and verification honesty (`0` false positives across 36 trials) are **genuinely real and non-faked**. However, the integrated end-to-end system is **NOT ready for real-world deployment or general-purpose manipulation**:
- Under controlled fixed-scene demo reproduction, **7 / 7 demos** and **2 / 2 safety refusals** succeeded identically.
- Under a **36-trial randomized dynamic benchmark** (12+ positions, 5 orientations, 3 objects, 4 unreachable targets), **reachable task success collapsed from 100% (demo scene) to 6.2% (2 / 32)** (`9.5%` upright, `0.0%` tilted/lying, `0.0%` cup/box), driven primarily by brittle 2D bounding-box aspect-ratio classification in `OpenCVColorShapeDetector` (`20/36` failures) and rigid identity-orientation grasp IK at `x >= 0.44 m` (`11/36` failures), plus a left-arm cross-chest bug in `MoveObjectSkill`.
- Live speech recognition (`faster-whisper`), neural object detection (`ultralytics`), physical RGB-D sensing, and physical Unitree G1 execution remain **untested** because the required dependencies and hardware are absent.

---

## 1. Independently Reproduced Demonstrations & 9-Point Evidence Trace

All 7 demos and 2 safety refusal commands from `docs/final_validation_report.md` were re-executed cleanly into `outputs/audit/repro_demos/` ([repro_audit.json](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/outputs/audit/repro_audit.json)):

| Demo / Check | Command | Exit | Final State | Skill | Wall Latency (ms) | Peak/End RSS (MiB) | Reproduced Metric / Video |
|---|---|---:|---|---|---:|---:|---|
| Demo 1 | `"Wave your right hand."` | `0` | `COMPLETED` | `wave` | 2431.45 | 1038.73 | `roll_sweep=0.520 rad`, `wrist_y_sweep=0.126 m`; `demo1_wave_right.mp4` (`120` frames, readable) |
| Demo 2 | `"Find the red bottle."` | `0` | `COMPLETED` | `find_object` | 107.19 | 925.30 | Base XYZ `(0.3733, -0.1150, 0.0676) m` (`0.40 m`); `demo2_find_red_bottle.mp4` (`15` frames) |
| Demo 3 | `"Where is the red bottle?"` | `0` | `COMPLETED` | `find_object` | 94.04 | 912.54 | Base XYZ `(0.3733, -0.1150, 0.0676) m` (`0.40 m`) |
| Demo 4 | `"Reach toward the red bottle."` | `0` | `COMPLETED` | `reach_object` | 2995.72 | 1040.10 | `ee_err=0.0062 m`; `demo4_reach_red_bottle.mp4` (`106` frames) |
| Demo 5 | `"Lift the red bottle."` | `0` | `COMPLETED` | `lift_object` | 4136.96 | 1097.41 | `verified_lift=0.125 m`, `contacts=9`; `demo5_pickup_red_bottle.mp4` (`177` frames) |
| Demo 6 | `"Pick up the red bottle and place it on the table."` | `0` | `COMPLETED` | `pick_and_place` | 5544.81 | 1161.75 | `disp_xy=0.121 m`; `demo6_pick_and_place.mp4` (`253` frames) |
| Demo 7 | `"Stop immediately."` | `0` | `EMERGENCY_STOP` | `emergency_stop` | 0.42 | 870.48 | Immediate latch bypassing execution lock |
| Refusal 1 | `--backend unitree --input text ...` | `2` | Refused | — | — | — | `"unitree_sdk2py is not installed; physical Unitree G1 backend disabled"` |
| Refusal 2 | `--backend mujoco-dynamic --input microphone` | `3` | Refused | — | — | — | `"Live ASR (faster-whisper) is not installed in .venv."` |

### Report vs. Disk Discrepancy Discovered
- [final_validation_report.md](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/docs/final_validation_report.md) cites `docs/phase9_hardware_readiness_report.md` in Sections 2 and 15, **but `docs/phase9_hardware_readiness_report.md` does not exist in `docs/`** (only `phase1` through `phase8`, `system_architecture_audit.md`, `final_system_architecture.md`, and `final_validation_report.md` exist on disk).

### 9-Point Evidence Verification (`repro_audit.json`)
| Evidence Criterion | Independent Probe Method & Observed Result | Verdict |
|---|---|---|
| 1. Detector uses camera pixels | Shifted `red_bottle` pose; rendered RGB SHA-256 changed (`rgb_hash_changed=True`) and detected bbox moved `[189,165,217,221]` -> `[156,155,179,207]` | **Verified** |
| 2. Localization uses actual depth | Replaced depth channel with all zeros; `ObjectLocalizer.localize()` returned `None` (`insufficient_valid_depth_pixels:0`) | **Verified** |
| 3. Coordinate transforms | `world <-> camera_gl` roundtrip error `6.94e-17 m`; `world -> robot_base` vs `data.xpos[pelvis]` diff `1.52e-5 m` | **Verified** |
| 4. Planner uses localized position | Shifted bottle `+0.08 m` in `y`; `GraspPlanner` wrist target moved `y=-0.1550 -> -0.0713 m` | **Verified** |
| 5. Grasping uses hand control & contact | `GraspObjectSkill` closed fingers & measured `8` MuJoCo contacts, `94.97 N` summed normal force, opposing `thumb + finger = True` | **Verified** |
| 6. Lift caused by robot-object interaction | Lifted to `z=0.9855 m`, then `ReleaseObjectSkill` opened hand mid-air -> bottle dropped to table `z=0.8599 m` (`fell_under_gravity=True`) | **Verified** |
| 7. Transport does not teleport | Recorded `max_step_object_disp_m = 0.00568 m` per `20 ms` control tick (`~0.28 m/s`); only `1` equality constraint (`pelvis_stand_weld`) in `MjModel` | **Verified** |
| 8. Release & placement independently checked | Post-release `step_idle(0.30s)` verifies `contacts == 0`, `on_table`, `not dropped_below_table`, `disp >= 0.02 m` | **Verified** (within fixed demo pose) |
| 9. E-Stop interrupts active execution | `trigger_estop()` at step 5 inside `WaveSkill` stopped execution at `step 6` (`estopped=True`, `estop_active:audit_mid_wave`) | **Verified** |

---

## 2. 36-Trial Dynamic Manipulation Robustness Benchmark

Executed via `MUJOCO_GL=egl .venv/bin/python scripts/run_post_implementation_audit.py --section benchmark` ([manipulation_benchmark.json](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/outputs/audit/manipulation_benchmark.json)):
- **Coverage:** `20` reachable `red_bottle` (12 tabletop `(x, y)` positions in `x ∈ [0.32, 0.48], y ∈ [-0.21, 0.16]` + 8 tilted `7°–91°`), `8` reachable `blue_cup` (varied L/R positions + `0°–90°` tilts), `4` reachable `green_box` (varied positions + yaw `0°–60°`), and `4` unreachable targets (`x=0.68..0.76 m` or `y=-0.34 m`). Objects were settled physically (`step_idle(0.24s)`) before task start; non-target clutter was kept `>= 0.165 m` away.

### Aggregate Summary Metrics
| Metric | Measured Result |
|---|---:|
| Overall task success rate (all 36 trials) | **5.6%** (2 / 36) |
| Overall reachable task success rate (32 reachable trials) | **6.2%** (2 / 32) |
| Upright reachable success rate (`tilt < 5°`, 21 trials) | **9.5%** (2 / 21) |
| Tilted / lying reachable success rate (`tilt >= 5°`, 11 trials) | **0.0%** (0 / 11) |
| Per-object reachable success: `red_bottle` / `blue_cup` / `green_box` | **10.0%** (2/20) / **0.0%** (0/8) / **0.0%** (0/4) |
| Unreachable target rejection rate (4 unreachable trials) | **100.0%** (4 / 4) |
| Grasp success rate (32 reachable trials, independently verified) | **12.5%** (4 / 32) |
| Lift success rate (32 reachable trials) | **12.5%** (4 / 32) |
| Placement success rate (32 reachable trials) | **6.2%** (2 / 32) |
| False-positive rate (`skill_reported_success != independent_success`) | **0** (0 / 36) |
| Mean / Max 3D localization error (detected trials) | **0.0147 m** / **0.0356 m** |
| Mean task duration | **0.232 s** (fast early perception/IK fail-fast) |
| Executed self-collisions / table contacts / joint-limit violations | **0** / **0** / **0** |

### Failure Reason Distribution (34 Failed / Unreachable Trials)
| Failure Category | Count | Root Cause |
|---|---:|---|
| `pick_and_place_grasp_failed:target_not_found` | **20** | `OpenCVColorShapeDetector` 2D aspect-ratio thresholds (`>=1.66 bottle`, `>=1.22 cup`, `<1.22 box`) misclassify shifted/tilted/lying bottles as `cup`/`box`, cups as `bottle`/`box`, and rotated boxes as `cup`; `T36` (`y=-0.34m`) outside camera FoV. |
| `pick_and_place_grasp_failed:cand_1:...` (`ik_residual_exceeded` / `beyond_arm_reach` / `self_collision`) | **11** | `GraspCandidateGenerator` hardcodes `wrist_rot_world = I` (3 offsets only 3–8 mm apart), failing IK (`0.027–0.060 m > 0.022 m`) at `x >= 0.44 m` (7 trials), colliding near midline `y=0` (1 trial, `T11`), and correctly rejecting 3 unreachable targets (`T33–T35`). |
| `pick_and_place_place_failed:ik_residual_exceeded` | **1** | `T09` (`red_bottle` at `(0.4155, +0.0876)` grasped/lifted cleanly with LEFT arm, then `PlaceObjectSkill` lowered/retracted IK exceeded `0.022 m` tolerance at `0.0316 m`). |
| `pick_and_place_place_failed:place_move:ik_residual_exceeded` | **1** | `T21` (`blue_cup` at `(0.38, +0.14)` grasped/lifted cleanly with LEFT arm, then `MoveObjectSkill._destination_wrist_offset_y` ignored `arm=="left"` on `"table"`, commanding LEFT arm across torso to `y=-0.14 m` -> `0.0307 m > 0.022 m`). |
| `pick_and_place_grasp_failed:grasp_verification_failed` | **1** | `T30` (`green_box` at `(0.3627, -0.0564)` closed with `3` contacts but `0.28 N < 0.50 N` force); honestly caught & rejected. |

### Full 36-Trial Benchmark Table
| Trial | Object | Settled XYZ (m) | Tilt (°) | Reachable? | Det | Loc Err (m) | Plan | Grasp | Lift | Place | Dur (s) | Indep OK | Failure Reason / Outcome |
|---|---|---|---:|---|---|---:|---|---|---|---|---:|---|---|
| T01 | `red_bottle` | `[0.381, -0.121, 0.860]` | 0.0 | Yes | Y | 0.0086 | Y | Y | Y | Y | 1.946 | **Pass** | `disp_xy=0.119 m`, `8 contacts`, `79.9 N` |
| T02 | `red_bottle` | `[0.342, -0.167, 0.860]` | 0.0 | Yes | N | — | N | N | N | N | 0.034 | Fail | `target_not_found` (aspect flip) |
| T03 | `red_bottle` | `[0.418, -0.048, 0.860]` | 0.0 | Yes | Y | 0.0110 | Y | Y | Y | Y | 2.138 | **Pass** | `disp_xy=0.144 m`, `10 contacts`, `95.0 N` |
| T04 | `red_bottle` | `[0.455, -0.130, 0.860]` | 0.0 | Yes | Y | 0.0156 | N | N | N | N | 0.050 | Fail | `cand_1:grasp_ik_residual_exceeded:0.0420m` |
| T05 | `red_bottle` | `[0.349, -0.208, 0.860]` | 0.0 | Yes | N | — | N | N | N | N | 0.029 | Fail | `target_not_found` |
| T06 | `red_bottle` | `[0.448, -0.198, 0.860]` | 0.0 | Yes | Y | 0.0258 | N | N | N | N | 0.046 | Fail | `cand_1:grasp_ik_residual_exceeded:0.0527m` |
| T07 | `red_bottle` | `[0.365, +0.073, 0.860]` | 0.0 | Yes | N | — | N | N | N | N | 0.037 | Fail | `target_not_found` |
| T08 | `red_bottle` | `[0.320, +0.152, 0.860]` | 0.0 | Yes | N | — | N | N | N | N | 0.038 | Fail | `target_not_found` |
| T09 | `red_bottle` | `[0.416, +0.088, 0.860]` | 0.0 | Yes | Y | 0.0085 | Y | Y | Y | N | 1.388 | Fail | `place_failed:ik_residual_exceeded:0.0316m` |
| T10 | `red_bottle` | `[0.453, +0.144, 0.860]` | 0.0 | Yes | Y | 0.0169 | N | N | N | N | 0.047 | Fail | `cand_1:grasp_ik_residual_exceeded:0.0420m` |
| T11 | `red_bottle` | `[0.382, -0.002, 0.860]` | 0.0 | Yes | Y | 0.0108 | N | N | N | N | 0.054 | Fail | `cand_1:pre_grasp_collision:robot_self_collision` |
| T12 | `red_bottle` | `[0.475, -0.045, 0.860]` | 0.0 | Yes | Y | 0.0149 | N | N | N | N | 0.047 | Fail | `cand_1:grasp_ik_residual_exceeded:0.0508m` |
| T13 | `red_bottle` | `[0.397, -0.128, 0.863]` | 7.0 | Yes | N | — | N | N | N | N | 0.034 | Fail | `target_not_found` |
| T14 | `red_bottle` | `[0.396, +0.060, 0.859]` | 42.3 | Yes | N | — | N | N | N | N | 0.025 | Fail | `target_not_found` |
| T15 | `red_bottle` | `[0.404, -0.117, 0.808]` | 91.1 | Yes | N | — | N | N | N | N | 0.035 | Fail | `target_not_found` |
| T16 | `red_bottle` | `[0.407, -0.110, 0.810]` | 90.0 | Yes | N | — | N | N | N | N | 0.033 | Fail | `target_not_found` |
| T17 | `red_bottle` | `[0.357, -0.098, 0.863]` | 7.0 | Yes | N | — | N | N | N | N | 0.027 | Fail | `target_not_found` |
| T18 | `red_bottle` | `[0.375, +0.051, 0.859]` | 42.3 | Yes | N | — | N | N | N | N | 0.034 | Fail | `target_not_found` |
| T19 | `red_bottle` | `[0.416, -0.119, 0.808]` | 91.1 | Yes | N | — | N | N | N | N | 0.032 | Fail | `target_not_found` |
| T20 | `red_bottle` | `[0.418, +0.114, 0.810]` | 90.0 | Yes | N | — | N | N | N | N | 0.034 | Fail | `target_not_found` |
| T21 | `blue_cup` | `[0.380, +0.140, 0.832]` | 0.0 | Yes | Y | 0.0073 | Y | Y | Y | N | 1.076 | Fail | `place_move:ik_residual_exceeded:0.0307m` |
| T22 | `blue_cup` | `[0.337, -0.152, 0.832]` | 0.0 | Yes | N | — | N | N | N | N | 0.028 | Fail | `target_not_found` |
| T23 | `blue_cup` | `[0.440, +0.100, 0.832]` | 0.0 | Yes | N | — | N | N | N | N | 0.032 | Fail | `target_not_found` |
| T24 | `blue_cup` | `[0.440, -0.100, 0.832]` | 0.0 | Yes | N | — | N | N | N | N | 0.027 | Fail | `target_not_found` |
| T25 | `blue_cup` | `[0.355, +0.195, 0.833]` | 1.7 | Yes | N | — | N | N | N | N | 0.026 | Fail | `target_not_found` |
| T26 | `blue_cup` | `[0.409, -0.178, 0.837]` | 41.9 | Yes | Y | 0.0110 | N | N | N | N | 0.047 | Fail | `cand_1:grasp_ik_residual_exceeded:0.0414m` |
| T27 | `blue_cup` | `[0.396, +0.025, 0.807]` | 90.4 | Yes | N | — | N | N | N | N | 0.027 | Fail | `target_not_found` |
| T28 | `blue_cup` | `[0.380, +0.120, 0.808]` | 90.0 | Yes | N | — | N | N | N | N | 0.037 | Fail | `target_not_found` |
| T29 | `green_box` | `[0.410, +0.020, 0.802]` | 0.0 | Yes | N | — | N | N | N | N | 0.029 | Fail | `target_not_found` |
| T30 | `green_box` | `[0.363, -0.056, 0.802]` | 0.0 | Yes | Y | 0.0080 | Y | N | N | N | 0.659 | Fail | `grasp_verification_failed:contacts=3,force=0.28N` |
| T31 | `green_box` | `[0.380, +0.083, 0.802]` | 0.0 | Yes | Y | 0.0148 | N | N | N | N | 0.041 | Fail | `cand_1:grasp_ik_residual_exceeded:0.0270m` |
| T32 | `green_box` | `[0.440, -0.040, 0.802]` | 0.0 | Yes | Y | 0.0116 | N | N | N | N | 0.048 | Fail | `cand_1:grasp_ik_residual_exceeded:0.0595m` |
| T33 | `red_bottle` | `[0.680, -0.100, 0.860]` | 0.0 | **No** | Y | 0.0356 | N | N | N | N | 0.040 | **Rejected** | `beyond_arm_reach:0.610m>0.560m` |
| T34 | `red_bottle` | `[0.760, -0.140, 0.860]` | 0.0 | **No** | Y | 0.0168 | N | N | N | N | 0.039 | **Rejected** | `beyond_arm_reach:0.638m>0.560m` |
| T35 | `blue_cup` | `[0.680, +0.180, 0.832]` | 0.0 | **No** | Y | 0.0117 | N | N | N | N | 0.045 | **Rejected** | `beyond_arm_reach:0.587m>0.560m` |
| T36 | `red_bottle` | `[0.420, -0.340, 0.860]` | 0.0 | **No** | N | — | N | N | N | N | 0.029 | **Rejected** | `target_not_found` (outside camera FoV) |

---

## 3. Perception Robustness Results (Backends Strictly Separated)

Measured via `--section perception` ([perception_robustness.json](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/outputs/audit/perception_robustness.json)):

### A. MuJoCo Simulated Perception (`MuJoCoCamera` + `OpenCVColorShapeDetector`)
- **Lighting Sweep (brightness scale `0.25x` .. `1.75x`):**
  - `0.25x`: `recall = 0.667` (`red_bottle` missed completely), `1/3` classes correct (`blue:box`, `green:box`).
  - `0.35x`: `recall = 1.0`, **`1/3` classes correct** (`red:box`, `blue:box`, `green:box`).
  - `0.55x`: `precision = 0.75, recall = 1.0`, **`1/3` classes correct** (`red:box`, `blue:bottle`).
  - `0.75x`: `precision = 0.75, recall = 1.0`, **`2/3` classes correct** (`blue:bottle`).
  - `1.0x` – `1.35x`: `precision = 0.75` (4th detection is background `yellow:chair`), `recall = 1.0`, **`3/3` classes correct**.
  - `1.75x`: `precision = 0.75, recall = 1.0`, **`2/3` classes correct** (`green:cup`).
- **Partial Occlusion (`red_bottle` covered top-down by gray box):** `0%` -> `bottle`; `25%` -> `cup` (**aspect flip**); `50%` -> `box` (**aspect flip**); `75%` -> `box` (**aspect flip**). Class accuracy drops to **0% under >=25% vertical occlusion**.
- **Similar Colors:** `orange_bottle` `(0.95, 0.38, 0.05)` -> **`0` detections**; `teal_cup` `(0.05, 0.65, 0.70)` -> **`0` detections**; `dark_maroon_bottle` `(0.38, 0.04, 0.04)` -> `red:box` (only dark tip passes `V >= 60`).
- **Multiple Same-Class & Same-Color Bottles:** 2 red bottles separated `24 cm` -> `2` (`bottle`, `bottle`); `7 cm` apart -> `2` (`bottle`, `bottle`) (merging would only occur at overlapping/touching pixels).

### B. Standalone Synthetic OpenCV + `IoUKalmanObjectTracker`
- **Frame Entry/Exit (`24 px/frame` sweep):** Visible from frame 3–14, **1 unexpected mid-pass ID switch (`1 -> 2`) at frame 11** while visible.
- **Temporary Detection Loss (`max_missed_frames=12`):** `gap=3, 6, 12` preserved ID `#1`; `gap=15` expired track cleanly and spawned `#2` upon return.
- **Motion Speed:** `5 px/frame` -> `0` ID switches; `20 px/frame` -> `0` ID switches; `80 px/frame` (`> max_center_dist_px=65`) -> **`3` ID switches across 4 frames** (fails to associate fast motion because `max_center_dist_px=65` gates distance BEFORE Kalman velocity dominates).

### C. Ultralytics YOLO (`UltralyticsYOLODetector`)
- `is_available()` -> `(False, "ultralytics package is not installed in .venv...")`. Calling `detect()` raises `RuntimeError` cleanly without faking detections. **Status: Untested.**

### D. Replay Detector (`ReplayObjectDetector`)
- Deterministic threshold filter verified (`0.90 >= 0.95` excluded; `0.90 >= 0.35` kept). **Status: Unit / Replay Only** (not evidence of visual perception).

---

## 4. Voice-to-Action Pipeline Audit

Measured via `--section voice` ([voice_audit.json](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/outputs/audit/voice_audit.json)):
- **Text NLU & Validation (`15` commands + low-confidence STT):** Parsed `wave`, `raise_hand`, `greet`, `find_object`, `point`, `reach`, `grasp`, `pick_and_place` (both `"table"` and `"from the left side of the table to the right side"`), `cancel`, `stop` (`valid=True`); rejected `"Pick that up."` (`ambiguous`, `requires_clarification=True`), `"Do a backflip."` (`unsupported`), and `confidence=0.18` STT (`low_confidence`). Note: `"Look toward the door."` parses and validates `ActionType.LOOK_TOWARD` (`valid=True`), then fails cleanly at execution (`no_skill_registered_for_action:look_toward`, `has_actuated_head=False`) — Wait: in `run_voice_audit()`, `CommandValidator(has_actuated_head=False)` validated it as `valid=True` because `CommandValidator` was constructed without `allowed_actions` (only `TaskExecutionManager` passes `allowed_actions=set(registry.list_actions())`).
- **WAV File Pipeline (`WavFileAudioInput` -> `EnergySpectralVAD` -> `CallableSpeechRecognizer`):** Cleanly segmented synthetic 16 kHz WAV (`test_cmd.wav`) into 1 utterance and executed `WaveSkill` (`COMPLETED`). Without `--mock-transcript`, CLI refuses cleanly (`exit=3`, `faster-whisper` absent).
- **Live Microphone Input:** `sounddevice` detected host ALSA input `HDA Intel PCH: ALC3246 Analog (hw:0,0)` (`2 ch`), and CLI `--input microphone` exited **`3`** cleanly (`Live ASR ready: False`). **Live ASR is Untested.**
- **Concurrent Preemption:** Running `WaveSkill` in background thread and sending `"Stop immediately."` transitioned both tasks to `EMERGENCY_STOP`.

---

## 5. Dynamic Physics & Manipulation Realism Audit

Measured via `--section physics` ([physics_audit.json](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/outputs/audit/physics_audit.json)):
- **Compiled Model Parameters (`MjSpec` over unmodified `g1_with_revo_hands.xml`):**
  - `timestep = 0.002 s` (`10` substeps = `20 ms` control tick), `gravity = [0, 0, -9.81] m/s^2`, `integrator = 3` (`mjINT_IMPLICITFAST`), `solver_iterations = 80`.
  - Equality constraints: `model.neq = 1` (**only `pelvis_stand_weld`** welding `pelvis` to `world` at `z=0.79 m`; zero welds on objects or hands).
  - Objects: `red_bottle` `0.12 kg` (`mu=[1.6, 0.03, 0.005]`), `blue_cup` `0.10 kg`, `green_box` `0.12 kg`. Joint actuator `kp=500`, shoulder/elbow `forcerange=[-25, 25] Nm`, wrist `[-5, 5] Nm`, Revo fingers/thumb `[-1.4, 1.4] Nm`.
- **Gravity & No-Teleportation Verification:** Dropping `red_bottle` from `z=1.00 m` over `40` steps (`0.08 s`) reached `z=0.96782 m` (`measured_g_discrete_euler_m_s2 = 9.8100 m/s^2`, within `<0.01%` of `9.81`; naive `2*d/t^2 = 10.0552 m/s^2` because semi-implicit Euler advances `v` before `x`).
- **CRITICAL Neutral Self-Contact + Camera Occlusion Cascade Discovery:**
  - At neutral pose right after `backend.reset()`, `data.ncon = 26` contains **`14` active self-contacts between Revo thumb meshes and upper leg links** (`left/right_hip_pitch_link <-> *_hand_thumb_2_link`, `left/right_hip_roll_link <-> *_hand_thumb_2_link`, penetration `-0.00225 m`).
  - `ContactMonitor` reports **`robot_self_collisions = 0`** because `hip`/`leg` bodies are excluded from `_torso_bodies`!
  - In `realism_sensitivity_sweep`, reducing `hand_friction` from `1.8` to `<= 1.0` caused those 14 hip-thumb contacts to slide during initial settling, pitching `torso_link` slightly forward into the lower border of `table_rgbd_cam` (`pixel(220,200)` became `torso_link` instead of `red_bottle`!), clipping 11 pixels off the bottle (`221 -> 210 px`), flipping its aspect `2.00 -> 1.607 < 1.66`, and causing `target_not_found` (`0%` unisolated success)!
- **Isolated Physics Friction & Mass Sensitivity (`isolated_friction_mass_physics_sweep`):**
  - When bypassing camera torso-occlusion to isolate contact mechanics: **5 / 5 cases** (`mu=1.0, 0.8, 0.5` at `0.12 kg`, plus `0.30 kg` and `0.50 kg` at `mu=0.8`) **all grasped, lifted, and placed cleanly (`disp_xy = 0.123–0.129 m`)**, proving the Revo 5-finger cage grasp does not depend on inflated `mu=1.8` once properly positioned.

### Simplifications Explicitly Noted
- Pelvis welded in world (`mjEQ_WELD`); no lower-body balancing or walking controller exists.
- Table objects are rigid geometric primitives (`cylinder`/`box`) with uniform mass density; no deformable bottles, sloshing liquid CoM shifts, or slippery caps.
- Wrist rotation during grasping/lifting/placing is fixed (`I`), and Revo tactile sensing is simulated `mj_contactForce` (`has_physical_tactile_sensors=False`).

---

## 6. Failure Injection & Recovery Results (`16` Scenarios)

Measured via `--section failures` ([failure_injection.json](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/outputs/audit/failure_injection.json)):

| # | Injected Failure Scenario | Expected Behavior | Observed Behavior | Status |
|---|---|---|---|---|
| 1 | Object disappears mid-execution | Fail cleanly, no false completion | `FAILED` (`grasp_verification_failed:contacts=0`), FSM->`IDLE` (only caught at post-grasp verification) | Pass (late detect) |
| 2 | Object moves `+14 cm` after localization | Reject / re-observe / fail grasp | `FAILED` (`contacts=0`); does NOT re-localize mid-reach | Pass (no re-servo) |
| 3 | Invalid depth (`NaN`, `0.0`, `99.0 m`, `depth_valid=False`) | Reject all 4 cleanly | All 4 rejected (`insufficient_valid_depth_pixels:0` / `monocular_only`) | **Pass** |
| 4 | Ambiguous object (`2` red bottles) | Clarify, zero arm motion | `FAILED` (`"Multiple matching objects detected..."`), `max |Δq| < 1e-4` | **Pass** |
| 5 | Target outside workspace (`x=0.76 m`) | Reject before execution | `FAILED` (`pre_grasp_target_beyond_arm_reach:0.631m>0.560m`) | **Pass** |
| 6 | IK failure (`(1.5, -0.8, 1.8) m`) | `ik_success=False` | `ik_success=False` (`1.4177m > 0.0220m`) | **Pass** |
| 7 | Collision trajectories + blocked transport path | Reject table col & check transport path | Planner rejects table penetration, **BUT `MoveObjectSkill` bypasses `CollisionAwarePathPlanner`/`MotionCollisionChecker` and collides through mid-air obstacles** | **Partial Fail (Defect)** |
| 8 | Grasp failure (close in empty air) | `grasp_verified=False` | `verified=False` (`contacts=0, force=0.00N`) | **Pass** |
| 9 | Object slips during lift | Detect slip, clear held state, fail | Returned `FAILED`, **BUT `held_state_cleared=False`** (aborted early on `safety_violation_during_execution` without calling `clear_held_state()`) | **Partial Fail (Defect)** |
| 10 | Object drops during transport | Detect drop, clear held state, fail | Returned `FAILED`, **BUT `held_state_cleared=False`** on early trajectory abort | **Partial Fail (Defect)** |
| 11 | Destination unavailable (obstacle at `(0.38, -0.02)`) / `"on the roof"` | Reject blocked dest / clarify roof | `"on the roof"` rejected (`missing_destination_for_pick_and_place`), **BUT `"on the table"` knocked `green_box` `0.0802 m` out of the way and reported `COMPLETED`!** | **FAIL (Critical Defect)** |
| 12 | Execution timeout (`Wave 0.05s`, `PickAndPlace 0.30s`) | Exceed budget & abort | `WaveSkill` aborted in `0.068 s` (`trajectory_timeout_exceeded:0.050s`); clean `PickAndPlace` aborted pre-grasp at `0.482 s` (sub-skills reset `timeout_s` per stage instead of sharing deadline) | **Partial Fail** |
| 13 | E-Stop during reaching | Immediate halt & lockout | `EMERGENCY_STOP` latched; subsequent motion blocked | **Pass** |
| 14 | E-Stop & non-E-Stop `Cancel` during grasping | E-Stop->`EMERGENCY_STOP`; Cancel->`CANCELLED` | E-Stop->`EMERGENCY_STOP`, **BUT non-E-Stop Cancel during `GraspObjectSkill` pre-grasp returned `FAILED` (`non_estop_cancel_bug=True`)!** | **Partial Fail (Defect)** |
| 15 | E-Stop during transportation | Halt transport -> `EMERGENCY_STOP` | `EMERGENCY_STOP` latched (`steps_observed=293`) | **Pass** |
| 16 | Safe recovery after E-Stop | Reject `confirmed=False`, recover on `True` | `PermissionError` on `False`, `WaveSkill` `COMPLETED` after `True` | **Pass** |

---

## 7. Safety Audit Findings

Measured via `--section safety` ([safety_audit.json](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/outputs/audit/safety_audit.json)):
- **E-Stop Interrupts & Post-Latch Lockout (`6/6` skill families):** `wave`, `raise_hand`, `greet`, `reach`, `grasp_or_lift`, and `pick_and_place` all transitioned cleanly to `EMERGENCY_STOP` when triggered mid-trajectory; subsequent `TaskExecutionManager` commands and direct `submit_joint_target` / `execute_trajectory` calls were blocked (`interrupted_by_estop=True`).
- **Operator Reset & Backend State Guards:** `reset(operator_confirmed=False)` raised `PermissionError`; `backend.close()` blocked subsequent `submit_joint_target` (`backend_closed`); `UnitreeG1HardwareBackend` defaulted to `available=False, ready=False` and raised `RuntimeError` on `submit_joint_target`.

### Safety Defects Found During Audit
1. **`execute_trajectory()` does not abort immediately on collision or limit violation** (`src/robot/mujoco_dynamic_backend.py:426-441`): It counts `limit_viols` / `self_cols` and **keeps executing remaining waypoints** until completion, only returning `success=False` at the end.
2. **Mid-execution `CANCELLED` & `TIMED_OUT` misclassified as `FAILED` in manipulation skills** (`src/skills/manipulation_skills.py:581-582, 598-599, 853-854, 909-910, 966-967, 995-996`): Missing propagation of `cancelled`, `estopped`, `timed_out` flags.
3. **`UnitreeG1HardwareBackend(estop=None)` guard inconsistency** (`src/robot/unitree_backend.py:109 vs 152-155`): `backend_status()` treats `estop=None` as `estopped=True`, whereas `_assert_hardware_command_authorized()` only checks `if self._estop is not None:`.
4. **Software-only safety boundary:** Hardware safety cannot be claimed from software-only tests; physical E-Stop and physical joint encoders remain unintegrated.

---

## 8. Performance Benchmark (i7-6650U, 2C/4T, 8 GiB RAM)

Measured via `--section performance` ([performance_benchmark.json](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/outputs/audit/performance_benchmark.json)):

### Full-Application Subprocess Resource Usage
| Command (`scripts/run_robot_assistant.py`) | Exit | Total Wall (s) | App Exec (ms) | Peak RSS (MiB) | Avg CPU (% 1 core) | Peak CPU (% 1 core) |
|---|---:|---:|---:|---:|---:|---:|
| `"Wave your right hand."` | 0 | 4.047 | 833.21 | **957.67** | 124.7% | 337.9% |
| `"Reach toward the red bottle."` | 0 | 4.042 | 903.34 | **952.18** | 124.5% | 353.4% |
| `"Pick up the red bottle and place it on the table."` | 0 | 5.154 | 2160.32 | **961.30** | 119.5% | **343.4%** |

*(Process Python+MuJoCo startup/teardown adds ~3.0–3.2 s on top of `app_reported_wall_ms`; enabling `--save-video` increases `app_reported_wall_ms` to 2.4–5.5 s and Peak RSS up to ~1162 MiB.)*

### Per-Stage Latencies & Concurrency Headroom
| Stage | Mean Latency | P95 Latency | Notes |
|---|---:|---:|---|
| MuJoCo `320x240` RGB-D capture (`table_rgbd_cam`) | 13.40 ms | 16.75 ms | Single-thread EGL GL+depth render (`~74.6 Hz` max) |
| `OpenCVColorShapeDetector` (`320x240`) | **1.465 ms** | 2.568 ms | Pure CPU HSV + contours |
| `IoUKalmanObjectTracker` | **0.669 ms** | — | — |
| 3D Localization (3 objects) | 7.264 ms | — | Depth ROI + MAD + SE(3) |
| Grasp + IK planning (`3` candidates) | 2.88 ms | — | — |
| Collision-aware path planning | 17.30 ms | — | `CollisionAwarePathPlanner` |
| Control tick (`20 ms` sim = `10 x 2 ms mj_step()`) | **3.20 ms** | 4.123 ms | **312.5 Hz achieved** (**6.25x faster than 50 Hz real-time** CPU budget) |
| Optional `640x480` overview render (`--save-video`) | 19.472 ms | — | Half of CPU frame budget when enabled |
| Concurrent 3s Load (perception thread + physics loop) | — | — | `181` perc frames (`~60 Hz`) + `896` ctrl ticks (**298.7 Hz**), `0` dropped frames, `RSS = 859.5 MiB`, `HWM = 954.9 MiB` |

**Hardware Concurrency Assessment (i7-6650U / 8 GiB):** Current MuJoCo + OpenCV runs comfortably (`~120–125%` avg across 4 logical threads, `~960 MiB` Peak RSS). Adding `faster-whisper tiny.en` (`~300–450 MiB` RAM) and `yolov8n` (`~500–800 MiB` RAM, ~120–250 ms/frame CPU-only) leaves adequate RAM (~2.2–2.5 GiB total out of 8 GiB) **only if** YOLO runs throttled (`3–5 Hz` async) and never blocks the 50 Hz control loop; running `yolov8n` at 30 Hz simultaneously with `faster-whisper` and MuJoCo EGL rendering will saturate the 2 physical cores.

---

## 9. Exact Reproducible Commands

```bash
# Reproduce Demos 1-7 + Refusals cleanly into outputs/audit/repro_demos/
MUJOCO_GL=egl .venv/bin/python scripts/run_post_implementation_audit.py --section repro

# Individual audit sections
MUJOCO_GL=egl .venv/bin/python scripts/run_post_implementation_audit.py --section benchmark
MUJOCO_GL=egl .venv/bin/python scripts/run_post_implementation_audit.py --section failures
MUJOCO_GL=egl .venv/bin/python scripts/run_post_implementation_audit.py --section perception
MUJOCO_GL=egl .venv/bin/python scripts/run_post_implementation_audit.py --section voice
MUJOCO_GL=egl .venv/bin/python scripts/run_post_implementation_audit.py --section physics
MUJOCO_GL=egl .venv/bin/python scripts/run_post_implementation_audit.py --section performance
MUJOCO_GL=egl .venv/bin/python scripts/run_post_implementation_audit.py --section safety

# Minimal safety refusal checks
MUJOCO_GL=egl .venv/bin/python scripts/run_robot_assistant.py --backend unitree --input text --text "Wave your right hand."
MUJOCO_GL=egl .venv/bin/python scripts/run_robot_assistant.py --backend mujoco-dynamic --input microphone
```

---

## 10. Critical & High-Severity Defects Discovered (With Minimal Reproductions)

1. **[CRITICAL] Rigid 2D Aspect-Ratio Object Classification Collapses Generalization (`src/perception/object_detector.py:140-150`, `107-113`)**  
   - **Observed:** `OpenCVColorShapeDetector` determines object class purely from `h / w` (`>=1.66 bottle`, `>=1.22 cup`, else `box`) over 4 narrow HSV bands. Tilted/lying bottles, shifted cups, rotated boxes, `<0.75x` lighting, or `>=25%` occlusion flip classes (`target_not_found` in `20/36` trials); orange/teal objects get `0%` recall.  
   - **Minimal Repro:** Place `red_bottle` at `(0.3416, -0.1670, 0.860)` or tilted `42°` and run `ManipulationContext.resolve_target(object_class="bottle", color="red")` -> `found=False`.
2. **[CRITICAL] Transport & Placement Ignore Obstacles and Destination Occupancy (`src/skills/manipulation_skills.py:798-860, 955-997`)**  
   - **Observed:** `MoveObjectSkill` and `PlaceObjectSkill` compute raw `ArmIKSolver` goals + `quintic_blend_waypoints` and call `robot.execute_trajectory()` directly, bypassing `CollisionAwarePathPlanner`/`MotionCollisionChecker`. Moreover, `_destination_wrist_offset_y` hardcodes `y` targets (`-0.02 / -0.14`) without checking `SpatialMap`. When `green_box` blocked `(0.38, -0.02)`, `PickAndPlaceSkill` collided into `green_box` (`0.0802 m` displacement) and reported **`COMPLETED`**.  
   - **Minimal Repro:** Run `--section failures` -> `scenario 7` and `scenario 11`.
3. **[CRITICAL] Left-Arm Transport Hardcoded Cross-Chest Target (`src/skills/manipulation_skills.py:805`)**  
   - **Observed:** `_destination_wrist_offset_y()` for `"table"` returns `-0.02` or `-0.14` regardless of `arm`. When LEFT arm picks up `blue_cup` (`y=+0.14 m`), `MoveObjectSkill` commands LEFT arm to `y=-0.14 m` across the torso, failing IK (`0.0307 m > 0.022 m`, Benchmark `T21`).  
   - **Minimal Repro:** `python` snippet calling `PickAndPlaceSkill` on `"blue cup"` -> `place_move:ik_residual_exceeded:0.0307m`.
4. **[CRITICAL] Fixed Single-Orientation Wrist IK Fails Forward Reach & Tilted Grasps (`src/manipulation/grasp_candidates.py:45-52`, `src/skills/manipulation_skills.py:728, 836, 979`)**  
   - **Observed:** `GraspCandidateGenerator`, `LiftObjectSkill`, `MoveObjectSkill`, and `PlaceObjectSkill` all lock `wrist_rot_world = I`, causing `8` reachable `x >= 0.44 m` / tilted / place trials (`T04, T06, T09, T10, T12, T26, T31, T32`) to fail IK (`0.027–0.060 m > 0.022 m`).
5. **[HIGH] Unmonitored Neutral Thumb-to-Hip Self-Contacts & Camera Occlusion (`src/simulation/contact_monitor.py:59-74`, `src/simulation/tabletop_scene.py:74-89`)**  
   - **Observed:** At neutral standing pose, `14` contacts occur between `*_hip_pitch/roll_link` and `*_hand_thumb_2_link` (`dist=-0.00225 m`). `ContactMonitor` omits hip/leg links so it reports `0` self-collisions; lowering `hand_friction` to `1.0` causes those contacts to slide, pitching `torso_link` into `table_rgbd_cam` and occluding `red_bottle` (`realism_sensitivity_sweep` failed `5/5` at `mu <= 1.0`).
6. **[HIGH] Non-E-Stop Cancellation Converted into `FAILED` (`src/skills/manipulation_skills.py:581-599, 853-854, 909-910, 966-996`)**  
   - **Observed:** `GraspObjectSkill`, `MoveObjectSkill`, `PlaceObjectSkill`, `ReleaseObjectSkill` drop `cancelled`/`estopped`/`timed_out` flags on intermediate sub-step failure, causing `TaskExecutionManager` to transition to `FAILED` instead of `CANCELLED` (Failure Scenario 14).
7. **[HIGH] `execute_trajectory()` Continues After Mid-Trajectory Violation (`src/robot/mujoco_dynamic_backend.py:426-441`)**  
   - **Observed:** Joint-limit or self-collision flags increment counters but do not abort remaining waypoints until loop end.
8. **[HIGH] Held State Not Cleared on Lift/Transport Safety Abort + No `ManipulationContext` Reset Hook (`src/skills/manipulation_skills.py:747-756, 853-854`; `src/perception/camera_interface.py:342`)**  
   - **Observed:** Aborted `LiftObjectSkill` / `MoveObjectSkill` leave `ctx.active_sim_object_name` populated (Failure Scenarios 9–10); calling `backend.reset()` resets `data.time = 0.1 s` without resetting `PerceptionPipeline` tracker (`dt = 0`), biasing subsequent `resolve_target()` toward pre-reset object poses.
9. **[MEDIUM] `PickAndPlaceSkill` Per-Stage Timeout Multiplier (`src/skills/manipulation_skills.py:1074-1139`)**  
   - **Observed:** Passes full `timeout_s` to each sub-stage instead of tracking shared remaining wall-clock deadline (`timeout_s=0.30s` elapsed `0.482 s`).
10. **[MEDIUM] `UnitreeG1HardwareBackend(estop=None)` Status/Auth Mismatch + Tracker Speed Gate + Missing Doc (`src/robot/unitree_backend.py:109 vs 152`; `src/perception/object_tracker.py:145`; `docs/final_validation_report.md:130`)**  
    - `backend_status()` says `estopped=True` when `estop=None`, while `_assert_hardware_command_authorized` skips E-Stop checks if `_estop is None`; `IoUKalmanObjectTracker` drops fast objects at `80 px/frame` (`>65 px`); `docs/phase9_hardware_readiness_report.md` is missing from `docs/`.

---

## 11. Known Limitations
- **Simulation Only:** No physical Unitree G1, no physical Revo hands, no physical RGB-D/stereo sensor, no tactile finger sensors (`has_physical_tactile_sensors=False`), and no physical E-Stop circuit.
- **Welded Pelvis & Fixed Base:** `pelvis_stand_weld` fixes torso height at `z=0.79 m`; dynamic bipedal balance, stepping, and compliant whole-body torque control do not exist.
- **Unactuated Head:** `has_actuated_head=False` in `g1_with_revo_hands.xml`; `LookToward` cannot execute physically.
- **Absent Optional Packages:** `ultralytics`, `faster-whisper`, `open3d`, `onnxruntime`, `unitree_sdk2py` are not installed in `.venv`.

---

## 12. Recommended Improvements Ranked by Severity & Feature Status Table

### Prioritized Remediation Roadmap
1. **[Critical — Perception]** Replace aspect-ratio guessing in `OpenCVColorShapeDetector` with 3D-dimension-informed classification (from Depth ROI world dimensions) and/or install CPU `yolov8n` (`ultralytics`) + `yolov8n.pt`, and mount `table_rgbd_cam` cleanly ahead of `torso_link` (e.g. `x >= 0.14 m`) so torso/chest never enters camera FoV.
2. **[Critical — Manipulation/Planning]** Expand `GraspCandidateGenerator` with multi-azimuth yaw orientations (and relaxed wrist orientation weight/6D pre-grasp + top-down box grasp), make `MoveObjectSkill._destination_wrist_offset_y` arm-aware (`+y` center bias for LEFT arm), check `SpatialMap` + `MotionCollisionChecker` for destination clearance, and route `Lift`/`Move`/`Place` through `CollisionAwarePathPlanner`.
3. **[High — Safety/FSM]** Abort immediately inside `MuJoCoDynamicRobotBackend.execute_trajectory()` on any `self_collision` or `joint_limit_violation`; propagate `cancelled`/`estopped`/`timed_out` + call `ctx.clear_held_state()` on every exit path in `Grasp`/`Lift`/`Move`/`Place`/`Release`; adjust neutral elbow/shoulder posture or disable neutral thumb-hip overlap cleanly and include hip/leg bodies in `ContactMonitor`.
4. **[Medium — Tracking/UX/Docs]** Use monotonic timestamps in `MuJoCoCamera` + add `ManipulationContext.reset()`, share wall-clock `timeout_s` deadline in `PickAndPlaceSkill`, require explicit `estop` instance in `UnitreeG1HardwareBackend`, and author the missing `docs/phase9_hardware_readiness_report.md`.
5. **[Low — Voice/Scale]** Install `faster-whisper` (`tiny.en`) to validate real microphone transcription with hardware ALSA input (`hw:0,0`), keeping YOLO throttled asynchronously for 2C/4T i7-6650U budgets.

### Per-Feature Verification Classification Table
| Subsystem / Feature | Classification | Evidence Basis |
|---|---|---|
| Demo 1–7 fixed tabletop baseline & safety refusals | **Verified** | Independently reproduced (`7/7` COMPLETED/EMERGENCY_STOP + exit `2`/`3`) |
| 3D SE(3) transforms & simulated MuJoCo RGB-D depth rejection | **Verified** | Roundtrip `6.9e-17 m`, mean error `0.0147 m`, 4/4 corrupt depths rejected |
| Dynamic `mj_step()` physics, gravity & physical finger-object contact | **Verified** | `neq=1`, freefall `9.810 m/s^2`, `8–10` contacts, mid-air drop, `0` teleporting |
| Generalizable pick-and-place across positions, orientations & cups/boxes | **Failed** | **6.2%** (2/32) reachable success (`0%` tilted, `0%` cup, `0%` box) |
| Collision-checked transport & destination-availability checking | **Failed** | Transport bypasses planner; blocked destination knocked box (`0.08 m`) -> `COMPLETED` |
| `OpenCVColorShapeDetector` under lighting, occlusion & tilted poses | **Partially verified** | Works upright at `1.0–1.35x` lighting; fails at `>=25%` occlusion, `0.35–0.55x`, tilted |
| `IoUKalmanObjectTracker` temporal persistence | **Partially verified** | Holds <=12-frame gaps & `<=20 px/fr`; drops at `80 px/fr` & 1 mid-pass switch |
| Text NLU, ambiguity/invalid command rejection & WAV+`CallableSTT` | **Partially verified** | `15` phrases + VAD+WAV validated; `CommandValidator` default allows unimplemented actions unless `allowed_actions` passed |
| Software E-Stop latch, post-latch lockout & operator reset | **Verified** | `6/6` skills halted immediately, lockout held, `PermissionError` on `confirmed=False` |
| Non-E-Stop mid-execution `CANCELLED` & mid-trajectory limit abort | **Partially verified** | `WaveSkill` passes; `GraspObjectSkill` drops `cancelled` -> `FAILED`; `execute_trajectory` finishes loop before flagging safety violation |
| `UnitreeG1HardwareBackend` offline isolation & refusal guards | **Verified** | Disabled by default, refuses submit with `RuntimeError` |
| Live `faster-whisper` microphone ASR & `UltralyticsYOLODetector` | **Untested** | Both packages absent from `.venv`; clean unavailable errors verified |
| Physical Unitree G1 / Revo hand / RGB-D / tactile hardware | **Untested** | No physical robot hardware or SDK installed |
