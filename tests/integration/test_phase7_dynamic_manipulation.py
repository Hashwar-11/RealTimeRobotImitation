"""Integration tests for Phase 7 real `mj_step()` dynamic MuJoCo manipulation trials."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from robot import MuJoCoDynamicRobotBackend
from skills import (
    FindObjectSkill,
    GraspObjectSkill,
    LiftObjectSkill,
    ManipulationContext,
    PickAndPlaceSkill,
    PointSkill,
    ReachObjectSkill,
)


@pytest.fixture()
def manip_env():
    backend = MuJoCoDynamicRobotBackend()
    ctx = ManipulationContext(backend)
    try:
        yield backend, ctx
    finally:
        ctx.close()
        backend.close()


def test_dynamic_find_point_and_reach_red_bottle_and_chair(manip_env) -> None:
    backend, ctx = manip_env
    assert backend.backend_status().is_dynamic_physics is True

    # 1. Vision-based Find nearest & Find red bottle
    res_find = FindObjectSkill(ctx).execute(backend, {"object_class": "bottle", "color": "red"})
    assert res_find.success is True and res_find.verified is True
    assert res_find.metrics["sim_body_name"] == "red_bottle"

    res_near = FindObjectSkill(ctx).execute(backend, {"object_class": "object", "spatial": "nearest"})
    assert res_near.success is True and res_near.verified is True

    # 2. Point toward chair
    res_pt = PointSkill(ctx).execute(backend, {"object_class": "chair"})
    assert res_pt.success is True and res_pt.verified is True
    assert res_pt.metrics["final_ee_error_m"] < 0.05

    backend.reset()
    ctx.clear_held_state()

    # 3. Reach toward red bottle
    res_reach = ReachObjectSkill(ctx).execute(backend, {"object_class": "bottle", "color": "red"})
    assert res_reach.success is True and res_reach.verified is True
    assert res_reach.metrics["final_ee_error_m"] < 0.045


def test_dynamic_grasp_and_physical_lift_red_bottle(manip_env) -> None:
    backend, ctx = manip_env

    # Grasp using real RGB-D perception + Revo 5-finger closing
    res_g = GraspObjectSkill(ctx).execute(backend, {"object_class": "bottle", "color": "red"})
    assert res_g.success is True and res_g.verified is True
    ver = res_g.metrics["grasp_verification"]
    assert ver["verification_source"] == "mujoco_simulated_contact"
    assert ver["has_physical_tactile_sensors"] is False
    assert ver["contact_count"] >= 2
    assert ver["normal_force_n"] >= 0.5

    # Lift physically under gravity (-9.81 m/s^2) via mj_step() contact friction
    res_l = LiftObjectSkill(ctx).execute(backend, {"object_class": "bottle", "color": "red"})
    assert res_l.success is True and res_l.verified is True
    assert res_l.metrics["lift_height_m"] >= 0.06
    st = backend.object_manager.get_state("red_bottle")
    assert st.dropped_below_table is False
    assert st.lift_above_initial_m >= 0.06


def test_dynamic_full_pick_and_place_red_bottle(manip_env) -> None:
    backend, ctx = manip_env

    res_pnp = PickAndPlaceSkill(ctx).execute(
        backend,
        {"object_class": "bottle", "color": "red", "destination": "center_table"},
    )
    assert res_pnp.success is True and res_pnp.verified is True
    assert float(res_pnp.metrics["lift_height_m"]) >= 0.06
    assert float(res_pnp.metrics["displacement_xy_m"]) >= 0.02

    st_final = backend.object_manager.get_state("red_bottle")
    assert st_final.dropped_below_table is False
    assert ctx.workspace_bounds.is_on_table(st_final.position_world_m, tol_m=0.05)


def test_honest_failure_on_missing_object(manip_env) -> None:
    backend, ctx = manip_env
    res_missing = PickAndPlaceSkill(ctx).execute(
        backend,
        {"object_class": "apple", "color": "orange", "destination": "table"},
    )
    assert res_missing.success is False
    assert "not_found" in res_missing.failure_reason or "no_matching" in res_missing.failure_reason
