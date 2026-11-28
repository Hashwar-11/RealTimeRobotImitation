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
6. Automated Reliability Benchmarking, Dataset Curation & Readiness Analytics
   ├── src/imitation/benchmark.py          : 15-scenario deterministic motion reliability benchmark (JSON/CSV/MD)
   ├── src/imitation/dataset.py            : Hardened Schema v2.0 validator, 4-pillar quality assessor & atomic staging export
   ├── src/imitation/analytics.py          : Dataset Readiness Audit, duplicate clustering, leakage-free splitting & 6-panel dashboard
   ├── src/imitation/metrics.py            : Lifecycle TrajectoryRecorder (start/pause/resume/stop/save/discard) & 6-panel plots
   ├── src/imitation/imitation_learning.py : Supervised Behavioral Cloning (Linear Ridge baseline + 2-Layer ReLU MLP)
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

### 6. Run Dataset Readiness Audit & Demonstration Analytics (Inventory, Diversity, Duplicates, Leakage-Free Splits)
```bash
uv run humanoid-imitate \
  --analyze-dataset outputs/demo_dataset_curated \
  --readiness-json outputs/curated_readiness_report.json \
  --readiness-report outputs/curated_readiness_report.md \
  --split-manifest outputs/curated_split_manifest.json \
  --readiness-plot outputs/curated_readiness_dashboard.png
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

## Dataset Readiness Audit & Demonstration Analytics Report (`src/imitation/analytics.py`)

Before training a Behavioral Cloning policy, `uv run humanoid-imitate --analyze-dataset <path>` audits the collected dataset across 6 orthogonal readiness dimensions (`ReadinessThresholds` engineering heuristics), performs SHA-256 and 64-step resampled trajectory near-duplicate clustering, generates a leakage-free episode-level `train / val / test` split manifest, and renders a 6-panel visual analytics dashboard.

### 1. Curated Schema v2.0 Export Audit (`outputs/demo_dataset_curated`)
- **Generated Artifacts:** [outputs/curated_readiness_report.md](outputs/curated_readiness_report.md), [outputs/curated_readiness_report.json](outputs/curated_readiness_report.json), [outputs/curated_split_manifest.json](outputs/curated_split_manifest.json), [outputs/curated_readiness_dashboard.png](outputs/curated_readiness_dashboard.png)
- **Overall Readiness Verdict:** **`INSUFFICIENT_DATA`** (Single episode cannot populate disjoint 3-way train/val/test partitions)

| Readiness Dimension | Status | Measured Value | Heuristic Threshold | Audit Finding |
|---|---|---|---|---|
| `dataset_size_unique_episodes` | **INSUFFICIENT** | `1` unique accepted episode (`1` file) | `ready >= 10`, `limited >= 3` | Minimum 3 unique clusters required for disjoint train/val/test partitions |
| `demonstration_duration_and_frames` | **INSUFFICIENT** | `5.52 s` (`139` valid frames) | `ready >= 45s / 1000f`, `limited >= 10s / 250f` | Below 10.0s / 250-frame minimum for a multi-episode baseline |
| `signal_completeness_and_integrity` | **READY** | `100.0%` control/sim completeness, `0` corruptions | `0` corruptions, `ready >= 95%` | All 24 control/kinematic/force signals 100% finite; missing hands (`40.3%` L, `14.4%` R) cleanly masked by `hand_scores` |
| `joint_coverage_and_motion_diversity` | **LIMITED** | `39 / 39` active joints (`100.0%`), `40.6%` mean limit utilization, `702` reversals | `active_fraction >= 35%` | All 39 joints achieve $\text{ROM} \ge 0.05\text{ rad}$, but `1` joint (`waist_roll_joint`, $\text{std} = 0.0132\text{ rad}$) has low variation due to off-screen hip lock |
| `temporal_and_state_action_alignment` | **READY** | Nominal `25.00 FPS` (`dt = 40.00 ± 0.00 ms`), `0` sync anomalies | `0` monotonic/dup/drift anomalies, verified causal chain | Presentation timeline (`timestamps`) separated from CPU wall-clock (`control_timestamps`, mean `67.91 ms`); `Ref->Actual` mean lag `0.0112 rad` |
| `duplicate_contamination_and_split_feasibility` | **INSUFFICIENT** | `1` unique cluster, `0.0%` contamination, `split_feasible = False` | `>= 3` unique clusters, `0` cross-partition leakage | Preserves episode in `train` (`139` frames) with `0` leakage, but flags 3-way holdout split as infeasible |

### 2. Full `outputs/` Directory Audit (Raw + Managed + Curated Files)
- **Generated Artifacts:** [outputs/all_outputs_readiness_report.md](outputs/all_outputs_readiness_report.md), [outputs/all_outputs_readiness_report.json](outputs/all_outputs_readiness_report.json), [outputs/all_outputs_split_manifest.json](outputs/all_outputs_split_manifest.json), [outputs/all_outputs_readiness_dashboard.png](outputs/all_outputs_readiness_dashboard.png)
- **Exact Duplicate Contamination Detected (`50.0%`):** Found `4` episode `.npz` files (`89.17 s`, `1,733` frames), but cryptographic SHA-256 and trajectory-content hashing identified that **3 of the 4 files are exact duplicates** of the same `input1.mp4` demonstration (`outputs/input1_traj.npz`, `outputs/demo_dataset/episodes/ep_20261128_131346_dfd312.npz`, and `outputs/demo_dataset_curated/episodes/ep_20261128_131346_dfd312.npz`), reducing the dataset to **`2` unique demonstrations** (`78.13 s`, `1,455` unique frames).
- **Legacy Schema v1.0 Incompatibility Detected:** The second unique recording (`outputs/trajectory_20261126_180138.npz`, `1,316` frames, `72.61 s`) was recorded under legacy **Schema v1.0** (`schema_version_distribution = {'2.0': 3, '1.0': 1}`), which lacks `q_ref`, `v_ref`, `a_ref`, `j_ref`, `q_ctrl_cmd`, `control_timestamps`, and `frame_indices` (`same_step_causal_chain_verified = False`, `440` irregular wall-clock intervals, `14` dropped frame intervals).
- **Recommended Next Steps Before BC Training:**
  1. Collect at least **9 additional distinct Schema v2.0 demonstrations** (`~40–60 s` of accepted motion) so `DemonstrationDatasetManager` exports $\ge 10$ unique clusters for a leakage-free `70 / 15 / 15` train/val/test split.
  2. Do not mix legacy Schema v1.0 files (`trajectory_20261126_180138.npz`) with Schema v2.0 episodes, or upgrade them by replaying through `--replay-episode`.
  3. Either record full-torso demonstrations where hips are visible to exercise `waist_roll_joint`, or freeze/mask `waist_roll_joint` during upper-body BC policy training.

---

## Known Limitations & Unresolved Issues

1. **Monocular 3D Depth & Uncalibrated Intrinsics:** `human_pose_3d` relies on MediaPipe's monocular metric world estimation rather than stereo depth or AprilTag extrinsic calibration; `human_pose_2d` is recorded alongside `human_pose_3d` so future multi-view or depth-calibrated pipelines can re-triangulate 3D poses offline.
2. **Kinematic Upper-Body Execution on Welded Standing Base:** While `q_actual` and `q_dot_actual` are read from MuJoCo `data.qpos`/`data.qvel` after closed-loop `JointPDController` integration and `mj_kinematics` + `mj_collision`, full multi-substep `mj_step` contact dynamics with external manipulable objects is not yet enabled by default (`simulated_contact_forces_n` is `0.0 N` in free-air demonstrations).
3. **Hand Self-Collision Capsule Overlaps:** Adjacent finger collision capsules in `g1_with_revo_hands.xml` report geom overlaps during tight fist closure; adding `<exclude>` pairs for adjacent finger links in the MJCF will clean up self-collision counts.

---

## Running Automated Unit, Benchmark & Dataset Regression Tests

```bash
uv run pytest -v
```
