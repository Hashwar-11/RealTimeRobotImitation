# Phase 6 Milestone Report — Five-Finger Revo Grasp Planning

**Validation Classification Summary:**
- `estimate_object_geometry`, `compute_revo_hand_posture`, `RevoHandController`, `GraspCandidateGenerator`, `GraspValidator`, `GraspPlanner`, `GraspVerifier`: **Unit Tested** & **Dynamic MuJoCo Contact Simulation Tested** (3/3 in `tests/unit/test_phase6_grasp_planning.py`).
- Physical Revo 5-finger tactile/hardware grasping: **Not Tested on Physical Hardware** (system explicitly sets `has_physical_tactile_sensors=False` and `verification_source="mujoco_simulated_contact"`).

---

## 1. Key Engineering Finding (G1 + Revo MJCF Contact & Torque Analysis)
1. **Unmodified Asset Preservation + Dynamic Thumb Collision:** Inspecting `assets/unitree_g1/g1_with_revo_hands.xml` revealed Revo finger primitive shapes AND thumb STL meshes (`*_hand_thumb_0/1/2_link`) had `contype=0, conaffinity=0`. Enabling `condim=4` frictional contact on the palm box, finger primitives, AND thumb meshes programmatically via `MjSpec` in `src/simulation/tabletop_scene.py` yielded real multi-finger + opposing thumb contacts without modifying the original asset file.
2. **Asymmetric L/R Signs & Actuator Torque Match:** Verified opposite joint closure conventions directly from MJCF ranges (`left_hand_index_0_joint` closes negative `< -0.7`, `right_hand_index_0_joint` closes positive `> 0.7`, and mirrored `thumb_2` signs). Cylinder-matched closure (~`0.85 rad` fingers, `±0.55 rad` `thumb_1`, `±0.95 rad` `thumb_2`) holds the `6 cm` bottle cleanly with opposing thumb contact without exceeding the `±1.4 Nm` thumb actuator torque stop.

## 2. What Was Implemented (`src/manipulation/`)
- [grasp_types.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/manipulation/grasp_types.py), [object_geometry.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/manipulation/object_geometry.py).
- [finger_kinematics.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/manipulation/finger_kinematics.py) & [hand_controller.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/manipulation/hand_controller.py).
- [grasp_candidates.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/manipulation/grasp_candidates.py), [grasp_validator.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/manipulation/grasp_validator.py), [grasp_planner.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/manipulation/grasp_planner.py).
- [grasp_verifier.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/manipulation/grasp_verifier.py): Checks real `data.ncon` + `mj_contactForce` + object displacement rather than trusting finger closure commands.

## 3. Measured Results
- `tests/unit/test_phase6_grasp_planning.py`: **3 passed** (10 passed in 18.24s across Phase 5+6+7 run):
  - All 11 left/right finger joints stay strictly inside `SafetySupervisor` limits across `open`, `cylindrical_close`, `box_close`, `hold`, and `release`.
  - Valid grasp plans generated for `red_bottle` (right arm) and `blue_cup` (left arm); oversized (`0.18 m > 0.105 m`) and unreachable (`1.35 m`) objects strictly rejected.
  - Empty-air hand closure reports `contact_detected=False, success=False`; real tabletop `red_bottle` grasp reports opposing thumb + finger contact force (`> 1 N`, up to `72–98 N` during lift) with `verification_source="mujoco_simulated_contact"`.

## 4. Reproduction Command
```bash
MUJOCO_GL=egl .venv/bin/pytest tests/unit/test_phase6_grasp_planning.py -v
```
