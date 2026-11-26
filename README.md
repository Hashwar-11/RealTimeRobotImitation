# HumanPlus+ Real-Time Humanoid Shadowing (HST) & Autonomous Imitation (HIT)

Full-stack **HumanPlus (`MarkFzp/humanplus`)** system upgraded for a **51-DoF Whole-Body + Revo 5-Finger Dexterous Humanoid** in **MuJoCo**, featuring:
1. **Live Webcam / Phone Camera Whole-Body Shadowing (HST):** Single RGB camera tracking with WHAM-inspired gravity-stabilized body frame & bone-length consistency, HaMeR/MANO-inspired 5-finger tendon coupling & kinematic next-state hand prediction, 12-DoF lower-body squat/CoM balance reflex, and critically-damped 2nd-order PD motor dynamics.
2. **Binocular Egocentric Stereo Vision (`ego_left_cam` | `ego_right_cam`):** Stereo RGB cameras mounted inside the humanoid's head looking at the hands and bimanual tabletop workspace, displayed live as a Picture-in-Picture (PIP) overlay.
3. **Humanoid Imitation Transformer (HIT):** Visuomotor Action-Chunking Transformer with Multi-Head Self-Attention and Exponential Temporal Ensembling ($w_i = \exp(-m \cdot i)$) that learns from `.npz` teleoperation demos and controls the humanoid **100% autonomously without a webcam**.

---

## Controlled Whole-Body Humanoid Joints (51 DoF + 3D Root)

- **Lower-Body Balance & Squat (12 DoF):** bilateral `hip_pitch`, `hip_roll`, `hip_yaw`, `knee`, `ankle_pitch`, `ankle_roll` + 3D Pelvis Root `(X, Y, Z)`
- **Waist / Torso (3 DoF):** `waist_yaw`, `waist_roll`, `waist_pitch`
- **Arms & Wrists (14 DoF):** bilateral `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`, `wrist_roll`, `wrist_pitch`, `wrist_yaw`
- **Revo 5-Finger Hands (22 DoF / 11 per hand):** bilateral `thumb_0/1/2`, `index_0/1`, `middle_0/1`, `ring_0/1`, `pinky_0/1`

---

## Quick Start

### 1. Live Webcam Shadowing (Default)
```bash
uv run humanoid-imitate
```
- Connect a USB webcam or phone camera (`--camera 0`, `--camera 2`, or `--video http://192.168.1.5:8080/video`).
- Press **`a`** at any time in the live window to switch between **Live Human Shadowing (HST)** and **Autonomous Visuomotor Execution (HIT)**!

### Interactive Keyboard Controls
| Key | Action |
|---|---|
| `a` | Toggle **Live Webcam Shadowing (HST)** vs. **Autonomous Execution (HIT)** |
| `e` | Toggle **Binocular Egocentric Stereo Camera PIP** overlay (`L \| R`) |
| `c` | Cycle 3D camera viewpoint (`front_34`, `front`, `closeup_upper`, `side`) |
| `m` | Toggle Mirror vs. Anatomical mode |
| `r` | Start / stop recording `.npz` demonstration (poses + joints + binocular visual embeddings) |
| `q` / `ESC` | Quit and print evaluation summary |

### 2. Run on a Recorded Video & Export Demonstration Dataset
```bash
uv run humanoid-imitate --video Videos/input1.mp4 --output-video outputs/input1_retargeted.mp4 --save-trajectory outputs/input1_traj.npz
```

### 3. Train HST Shadowing & HIT Action-Chunking Transformer Policies
```bash
# Train HST temporal residual policy
uv run humanoid-imitate --train-hst outputs/input1_traj.npz --hst-policy outputs/temporal_policy.npz

# Train HIT autonomous visuomotor action-chunking policy
uv run humanoid-imitate --train-hit outputs/input1_traj.npz --hit-policy outputs/hit_policy.npz
```

### 4. Run 100% Autonomous HIT Mode (No Webcam Required)
```bash
uv run humanoid-imitate --autonomous-hit --hit-policy outputs/hit_policy.npz
```

### 5. Run Automated Tests
```bash
uv run pytest -v
```
