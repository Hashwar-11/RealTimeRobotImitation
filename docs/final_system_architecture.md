# Final System Architecture — Voice-Controlled, Vision-Guided Unitree G1 Humanoid System

## 1. End-to-End Data & Control Flow

```mermaid
flowchart TD
    VOICE["Voice Input (`src/voice/`)\nMic / WAV / Buffer + EnergySpectralVAD + FasterWhisper/Callable"]
    NLU["Language & Validator (`src/language/`)\n15 ActionTypes + Ambiguity/Confidence Gating"]
    TM["TaskExecutionManager & 15-State FSM (`src/task_manager/`)\nTaskPlanner + Concurrency Lock + Timeout + Logs"]
    PERC["Visual Perception (`src/perception/`)\nMuJoCo/Video/Webcam + Detector (YOLO/OpenCV) + IoU-Kalman + SceneQuery"]
    SPAT["Spatial Localization (`src/spatial/`)\n4x4 SE(3) TransformTree + Depth ROI + SpatialMap"]
    MP["Motion Planning (`src/motion_planning/`)\nTargetGenerator + Workspace + 7-DoF IK + CollisionChecker + Path/TrajPlanner"]
    GRASP["5-Finger Revo Grasping (`src/manipulation/`)\nGeometry + Asymmetric L/R Revo Signs + GraspPlanner + Contact Verifier"]
    SKILLS["Skill Library (`src/skills/`)\nWave, RaiseHand, Greet, FindObject, Point, Reach, Grasp, Lift, Move, Place, Release, PickAndPlace"]
    ROB["Robot HAL (`src/robot/`)\nMuJoCoKinematic | MuJoCoDynamic (mj_step + simulation/) | Disabled Unitree Hardware"]
    ESTOP["Independent Safety & Watchdog (`src/safety/`)\nEmergencyStopController + HardwareWatchdog + SafetySupervisor"]

    VOICE --> NLU --> TM
    TM -->|"Vision tasks: OBSERVING->LOCALIZING"| PERC --> SPAT
    SPAT --> SKILLS
    TM -->|"TaskPlanner select_skill"| SKILLS
    SKILLS --> MP --> GRASP --> ROB
    ESTOP -->|"Immediate Halt (Bypass STT/LLM)"| ROB
    ESTOP -->|"Force EMERGENCY_STOP"| TM
    ROB -->|"Telemetry + Real MuJoCo Contacts"| TM
```

## 2. Subsystem Boundaries & Preserved Legacy Pipeline
- **`src/imitation/` (Preserved Unmodified During Master Project):** `UnitreeG1Simulator`, `UnitreeG1Retargeter`, `AdaptiveTrajectoryGenerator`, `SafetySupervisor`, `JointPDController`, and the human imitation pipeline remain cleanly decoupled and reused through `src/robot/` without regression.
- **Simulation Fidelity Separation:**
  - `MuJoCoKinematicRobotBackend`: Reuses `UnitreeG1Simulator.apply_controlled_joints()` (`is_dynamic_physics=False`). Used for fast kinematic gesture verification.
  - `MuJoCoDynamicRobotBackend`: Built over `src/simulation/tabletop_scene.py` via `MjSpec`, running full `mujoco.mj_step()` dynamic rigid-body physics (`is_dynamic_physics=True`) with pelvis standing weld (`z=0.79 m`), tabletop (`top_z=0.78 m`), free-body objects, and real Revo thumb/finger/palm contact friction (`condim=4`).
- **Physical Hardware Isolation:** `UnitreeG1HardwareBackend` (`src/robot/unitree_backend.py`) remains non-actuating by default until `unitree_sdk2py`, camera calibration, and 9 staged safety checks pass under operator supervision.
