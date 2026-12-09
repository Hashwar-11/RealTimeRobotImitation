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

### 1. Live Webcam Mimicking (Default)
```bash
uv run humanoid-imitate
```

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
