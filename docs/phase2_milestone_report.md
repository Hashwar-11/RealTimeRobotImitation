# Phase 2 Milestone Report — Robot Abstraction, Motion Skills, and Task Execution FSM

**Status:** COMPLETE (Kinematic MuJoCo Simulation Validated; Do NOT Claim Physical Hardware or Dynamic Physics Validation)  
**Target Robot:** Unitree G1 (39 controlled upper-body/Revo joints) with Revo 5-finger hands (`assets/unitree_g1/scene_with_revo_hands.xml`)  
**Regression Verification:** `MUJOCO_GL=egl .venv/bin/pytest -q` -> **100 passed in 120.05s** (`72` existing imitation tests + `7` Phase 1 tests + `21` Phase 2 tests, `0` failed, `0` skipped)

---

## 1. What Was Implemented

Phase 2 connects Phase 1 voice/NLU (`src/voice/`, `src/language/`, `src/safety/`) to a clean robot hardware abstraction layer (`src/robot/`), a reusable skill library (`src/skills/`), and a deterministic 15-state task execution FSM (`src/task_manager/`), validated end-to-end against MuJoCo simulation without modifying the existing imitation pipeline in `src/imitation/`.

- **Robot Abstraction Layer (`src/robot/`):**
  - Typed status, state, pre-execution feasibility, and execution telemetry dataclasses (`BackendStatus`, `RobotState`, `FeasibilityCheckResult`, `ExecutionFeedback`).
  - Abstract `RobotInterface` decoupling motion skills and FSM control from simulation/hardware details.
  - `MuJoCoKinematicRobotBackend` wrapping `UnitreeG1Simulator`, `UnitreeG1Retargeter`, `AdaptiveTrajectoryGenerator` (with internal `SafetySupervisor`), and `JointPDController`, enforcing:
    - Model-derived asymmetric left vs right Revo 5-finger joint bounds and safe margins (`left_hand_index_0_joint` closes negative at `-1.5458 rad`, `right_hand_index_0_joint` closes positive at `+1.5458 rad`).
    - Pre-execution finiteness, MJCF joint-limit, and MuJoCo upper-body self-collision checks (`check_configuration_feasibility`).
    - Step-by-step E-Stop, cancellation, and timeout supervision inside `execute_trajectory`.
    - Explicit reporting of `simulation_mode="kinematic_mujoco"`, `is_dynamic_physics=False`, and `has_actuated_head=False`.
  - `UnitreeG1HardwareBackend` safety-disabled shell reporting `available=False`, `ready=False`, `simulation_mode="disabled_hardware"` and raising `RuntimeError` on motion commands until Phase 9 SDK2/hardware validation.

- **Reusable Motion Skill Library (`src/skills/`):**
  - `BaseSkill`, `SkillParameterSpec`, `SkillExecutionResult`, quintic minimum-jerk interpolation helper (`quintic_blend_waypoints`), and `SkillRegistry` (`create_default_skill_registry`).
  - `RaiseHandSkill` (`left`, `right`, `both`): raises arm(s) cleanly above shoulder height with open Revo hand(s) and verifies actual wrist elevation above shoulder (`>= 0.08 m`) and joint tracking accuracy (`<= 0.12 rad`).
  - `WaveSkill` (`left`, `right`): lifts arm smoothly, executes raised-cosine-tapered sinusoidal oscillation on `shoulder_roll` and `wrist_yaw` with open Revo hand, returns smoothly to neutral, and verifies swept oscillation (`>= 0.18 rad`), lateral wrist sweep (`>= 0.04 m`), and wrist elevation (`>= 0.08 m`).
  - `GreetSkill` (`right`, `left`): composes `RaiseHandSkill` followed by `WaveSkill` without duplicating trajectory generation, respecting E-Stop, cancellation, and shared timeout budgets.

- **Deterministic 15-State Task Execution Manager (`src/task_manager/`):**
  - `TaskState` enum and `TaskStateMachine` enforcing `ALLOWED_TRANSITIONS` over all 15 states (`IDLE`, `LISTENING`, `TRANSCRIBING`, `UNDERSTANDING`, `VALIDATING`, `OBSERVING`, `LOCALIZING`, `PLANNING`, `FEASIBILITY_CHECK`, `EXECUTING`, `VERIFYING`, `COMPLETED`, `FAILED`, `CANCELLED`, `EMERGENCY_STOP`) and raising `InvalidStateTransitionError` on illegal jumps.
  - `TaskExecutionManager` with UUID task records, concurrent conflicting motion rejection (`concurrent_motion_command_rejected`), WAV/audio streaming (`execute_audio_stream`), non-STT-gated `trigger_emergency_stop()` / `cancel_active_task()` interruption, and operator-confirmed E-Stop reset (`reset_emergency_stop(operator_confirmed=True)`).

- **End-to-End Voice Demonstration Script (`scripts/run_voice_demo.py`):**
  - Supports `--backend mujoco|unitree`, `--input microphone|wav|text`, `--file`, `--text`, optional `--mock-transcript` (strictly for offline WAV testing when `faster-whisper` is absent), `--save-log`, and `--save-video`.

---

## 2. Files Created & Modified

### Created
- `src/robot/__init__.py`
- `src/robot/robot_state.py`
- `src/robot/robot_interface.py`
- `src/robot/mujoco_backend.py`
- `src/robot/unitree_backend.py`
- `src/skills/__init__.py`
- `src/skills/base_skill.py`
- `src/skills/raise_hand.py`
- `src/skills/wave.py`
- `src/skills/greet.py`
- `src/skills/registry.py`
- `src/task_manager/__init__.py`
- `src/task_manager/state_machine.py`
- `src/task_manager/executor.py`
- `scripts/run_voice_demo.py`
- `tests/unit/test_phase2_robot_skills_fsm.py`
- `tests/integration/test_phase2_voice_to_mujoco.py`
- `outputs/phase2_demo/wave_right_log.json`
- `outputs/phase2_demo/greet_log.json`
- `outputs/phase2_demo/greet_demo.mp4` (127 rendered frames)
- `docs/phase2_milestone_report.md`

### Modified
- `docs/system_architecture_audit.md` (updated Section 7 phase statuses cleanly; all prior audit findings preserved)

---

## 3. Existing Functionality Reused

| Existing Component | Location | How Reused in Phase 2 |
|---|---|---|
| `UnitreeG1Simulator` | `src/imitation/sim.py` | Kinematic state updates (`apply_controlled_joints` with `enforce_collision_guard=True`), actual joint readback (`get_controlled_state`), penetration check (`_has_executed_upper_body_penetration`), offscreen rendering (`render_bgr`) |
| `UnitreeG1Retargeter` | `src/imitation/retargeting.py` | Canonical 39 controlled joint list/indices/limits, `neutral_controlled_q()`, MJCF head actuation detection (`has_actuated_head`), upper-body MuJoCo self-collision check (`_has_upper_body_self_collision`) |
| `AdaptiveTrajectoryGenerator` & `SafetySupervisor` | `src/imitation/trajectory.py` | Online 3rd-order jerk/accel/vel/position safety clamping and buffered limits (`safe_lower`, `safe_upper`) inside `MuJoCoKinematicRobotBackend` |
| `JointPDController` | `src/imitation/controller.py` | Closed-loop torque-saturated PD + feedforward velocity actuator tracking |
| Phase 1 Voice, Language & E-Stop | `src/voice/`, `src/language/`, `src/safety/` | `WavFileAudioInput`, `EnergySpectralVAD`, `CallableSpeechRecognizer`, `NaturalLanguageCommandParser`, `CommandValidator`, `EmergencyStopController` |

---

## 4. Tests Added & Exact Results

| Suite / Command | Cases | Result | Duration |
|---|---:|---|---|
| `MUJOCO_GL=egl .venv/bin/pytest tests/unit/test_phase2_robot_skills_fsm.py tests/integration/test_phase2_voice_to_mujoco.py -v` | 21 | **21 passed, 0 failed, 0 skipped** | 11.71s |
| `MUJOCO_GL=egl .venv/bin/pytest -q` (full regression suite) | 100 | **100 passed, 0 failed, 0 skipped** | 120.05s |

### Phase 2 Coverage Breakdown (21 Tests)
- **Unit & MuJoCo Skill/FSM Tests (`tests/unit/test_phase2_robot_skills_fsm.py`, 13 tests):**
  - Robot interface & backend status reporting (`simulation_mode="kinematic_mujoco"`, `is_dynamic_physics=False`, `controlled_dof=39`, `has_actuated_head=False`), left/right Revo sign asymmetry, disabled hardware guard (`UnitreeG1HardwareBackend`).
  - `SkillRegistry` registration, action lookup, and duplicate registration rejection.
  - `WaveSkill` left and right execution & verification in MuJoCo.
  - `RaiseHandSkill` left and right execution & verification in MuJoCo.
  - `GreetSkill` composite execution verifying both `raise_hand` and `wave` sub-skills.
  - Pre-execution rejection of out-of-range joint targets and genuine MuJoCo cross-arm upper-body self-collision poses.
  - Mid-trajectory cancellation (`CANCELLED -> IDLE`, E-Stop remains unlatched).
  - Step timeout enforcement (`timed_out=True`, `FAILED -> IDLE`).
  - Illegal transition rejection (`IDLE -> EXECUTING`, `LISTENING -> COMPLETED`, `EMERGENCY_STOP -> EXECUTING`, unconfirmed `EMERGENCY_STOP -> IDLE`).
  - Concurrent conflicting motion rejection (`concurrent_motion_command_rejected`) while another skill executes in a worker thread.
  - Mid-execution Emergency Stop interruption latching `EMERGENCY_STOP`, blocking new motion commands, rejecting unconfirmed reset (`PermissionError`), and resuming validated motion only after `operator_confirmed=True`.
- **Voice-to-Simulation Integration Tests (`tests/integration/test_phase2_voice_to_mujoco.py`, 8 tests):**
  - Synthesized voiced WAV -> `WavFileAudioInput` -> `EnergySpectralVAD` -> `CallableSpeechRecognizer` -> NLU -> Validator -> `TaskExecutionManager` -> MuJoCo for `"Wave your right hand."`, `"Wave your left hand."`, `"Raise your right hand."`, `"Raise your left hand."`, `"Greet me."`, and `"Stop."`.
  - Ambiguous (`"Raise your hand."`), unsupported (`"Fly to the moon right now."`), and disabled-phase (`"Pick up the red bottle."`) commands rejected cleanly with zero robot motion.
  - End-to-end `scripts/run_voice_demo.py` CLI tests for `--input text`, `--input wav --mock-transcript`, and `--backend unitree` refusal (exit code `2`).

---

## 5. Kinematic MuJoCo Simulation Validation & Skill Metrics

> **Simulation Scope Note:** All simulation results below come from **kinematic MuJoCo execution** (`UnitreeG1Simulator.apply_controlled_joints()` without `mj_step()` dynamic integration). They do **not** constitute rigid-body dynamic simulation (`mj_step()`) or physical Unitree G1 hardware validation.

Measured directly in MuJoCo (`assets/unitree_g1/scene_with_revo_hands.xml`):

| Skill / Command | Steps | Wrist Above Shoulder (m) | Shoulder Roll Sweep (rad) | Wrist Lateral Sweep (m) | Max Tracking Error / RMSE (rad) | Joint Limit Violations | Self-Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RaiseHandSkill` (left) | 75 | 0.1330 | N/A | N/A | 0.000908 arm peak err | 0 | 0 |
| `RaiseHandSkill` (right) | 75 | 0.1330 | N/A | N/A | 0.000908 arm peak err | 0 | 0 |
| `WaveSkill` (left, `duration_s=2.0`) | 205 | 0.1230 | 0.5177 | 0.1254 | N/A | 0 | 0 |
| `WaveSkill` (right, `run_voice_demo.py`) | 205 | 0.1230 | 0.5177 | 0.1254 | 0.0693 max / 0.00229 RMSE | 0 | 0 |
| `GreetSkill` (`Greet me.`, `run_voice_demo.py`) | 254 (69 raise + 185 wave) | 0.1330 (raise), 0.1231 (wave) | 0.5177 | 0.1253 | 0.0693 max / 0.00229 RMSE | 0 | 0 |

---

## 6. Known Limitations

1. **Kinematic MuJoCo Simulation Only (`is_dynamic_physics=False`):** `UnitreeG1Simulator.apply_controlled_joints()` updates `data.qpos` and checks MuJoCo contacts via `mj_kinematics` + `mj_collision`, without advancing `mj_step()` rigid-body contact dynamics. Dynamic physics is deferred to Phase 5–7 object contact/manipulation.
2. **No Installed Live ASR Model in `.venv`:** `faster-whisper` and local Whisper weights are not installed in `.venv`. Running `scripts/run_voice_demo.py --backend mujoco --input microphone` detects this explicitly and exits cleanly with code `3` without fabricating live ASR output; WAV pipeline tests use `CallableSpeechRecognizer` explicitly labelled as simulated/test transcription.
3. **Physical Unitree G1 Hardware Disabled:** `UnitreeG1HardwareBackend` intentionally refuses all execution (`available=False`, `ready=False`, exit code `2`) until Phase 9 SDK2 & physical E-Stop integration.
4. **No Actuated Head/Neck Joints:** Confirmed from `scene_with_revo_hands.xml` (`has_actuated_head=False`); head orientation imitation (`look_toward`) remains gated/warned.
5. **Software E-Stop Scope:** `EmergencyStopController` provides immediate non-STT-gated software interruption of trajectories and FSM latching, and does **not** replace a physical hardware safety relay / emergency-stop switch.

---

## 7. Remaining Work (Next Phases)

- **Phase 3 (Next — awaits user confirmation):** `src/perception/` visual object detection (YOLO + lightweight fallback), multi-frame tracking, target object selection, and multi-object ambiguity clarification.
- **Phases 4–8:** RGB-D calibration & metric 3D localization, collision-aware reach planning, dynamic `mj_step()` tabletop grasping & lifting/placing with Revo 5-finger hands, and end-to-end voice-to-manipulation integration.
- **Phase 9:** Physical Unitree G1 SDK2 integration and operator safety checklist.

---

## 8. Exact Commands to Reproduce

```bash
# 1. Run Phase 2 unit and integration tests
MUJOCO_GL=egl .venv/bin/pytest tests/unit/test_phase2_robot_skills_fsm.py tests/integration/test_phase2_voice_to_mujoco.py -v

# 2. Run the full repository regression suite (100 tests)
MUJOCO_GL=egl .venv/bin/pytest -q

# 3. Reproduce MuJoCo text-to-skill logs & rendered video
MUJOCO_GL=egl .venv/bin/python scripts/run_voice_demo.py --backend mujoco --input text --text "Wave your right hand." --save-log outputs/phase2_demo/wave_right_log.json
MUJOCO_GL=egl .venv/bin/python scripts/run_voice_demo.py --backend mujoco --input text --text "Greet me." --save-log outputs/phase2_demo/greet_log.json --save-video outputs/phase2_demo/greet_demo.mp4

# 4. Verify honest microphone ASR availability check (exits 3 when faster-whisper is missing)
MUJOCO_GL=egl .venv/bin/python scripts/run_voice_demo.py --backend mujoco --input microphone
```
