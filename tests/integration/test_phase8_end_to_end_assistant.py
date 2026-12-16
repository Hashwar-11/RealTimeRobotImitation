"""End-to-end Phase 8 voice-to-manipulation and Phase 9 hardware safety integration tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import wave

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from language import ActionType, CommandValidator, NaturalLanguageCommandParser
from robot import (
    HardwareSafetyConfig,
    HardwareWatchdog,
    MuJoCoDynamicRobotBackend,
    UnitreeG1HardwareBackend,
)
from safety import EmergencyStopController
from skills import ManipulationContext, create_default_skill_registry
from task_manager import TaskExecutionManager, TaskState
from voice import CallableSpeechRecognizer, EnergySpectralVAD, TranscriptionResult, VADConfig, WavFileAudioInput


def _write_wav(path: Path, sr: int = 16000) -> Path:
    t = np.arange(int(0.55 * sr), dtype=np.float32) / float(sr)
    voice = 0.22 * np.sin(2.0 * np.pi * 180.0 * t) + 0.14 * np.sin(2.0 * np.pi * 520.0 * t)
    audio = np.concatenate([np.zeros(int(0.1 * sr), dtype=np.float32), voice, np.zeros(int(0.45 * sr), dtype=np.float32)])
    pcm16 = np.clip(audio * 32767.0, -32767.0, 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def test_extended_natural_language_commands_parsing_and_validation() -> None:
    parser = NaturalLanguageCommandParser()
    validator = CommandValidator()

    p1 = parser.parse("Pick up the bottle and place it on the table.")
    v1 = validator.validate(p1)
    assert v1.valid is True and v1.command is not None
    assert v1.command.action == ActionType.PICK_AND_PLACE
    assert v1.command.target_object is not None and v1.command.target_object.object_class == "bottle"
    assert v1.command.destination is not None and v1.command.destination.label == "table"

    p2 = parser.parse("Find the nearest object and tell me what it is.")
    v2 = validator.validate(p2)
    assert v2.valid is True and v2.command is not None
    assert v2.command.action == ActionType.FIND_OBJECT
    assert v2.command.target_object is not None
    assert v2.command.target_object.attributes.get("spatial") == "nearest"

    p3 = parser.parse("Move the object from the left side of the table to the right side.")
    v3 = validator.validate(p3)
    assert v3.valid is True and v3.command is not None
    assert v3.command.action == ActionType.PICK_AND_PLACE
    assert v3.command.target_object is not None
    assert v3.command.target_object.attributes.get("spatial") == "left"
    assert v3.command.destination is not None and "right" in v3.command.destination.label


def test_phase9_hardware_backend_isolation_and_watchdog() -> None:
    hw = UnitreeG1HardwareBackend(config=HardwareSafetyConfig())
    assert hw.sdk_installed() is False
    st = hw.backend_status()
    assert st.available is False
    assert st.ready is False
    assert st.simulation_mode == "disabled_hardware"
    assert len(hw.staged_validation_protocol()) == 9

    with pytest.raises(RuntimeError, match="unitree_sdk2py"):
        hw.submit_joint_target(np.zeros(39))

    wd = HardwareWatchdog(timeout_s=0.02)
    assert wd.check()[0] is False
    wd.feed()
    assert wd.check()[0] is True


def test_end_to_end_voice_to_dynamic_mujoco_demos(tmp_path: Path) -> None:
    estop = EmergencyStopController()
    backend = MuJoCoDynamicRobotBackend(estop=estop)
    ctx = ManipulationContext(backend)
    try:
        reg = create_default_skill_registry(manipulation_context=ctx)
        mgr = TaskExecutionManager(
            robot=backend,
            registry=reg,
            estop=estop,
            parser=NaturalLanguageCommandParser(),
            validator=CommandValidator(has_actuated_head=False, allowed_actions=set(reg.list_actions())),
            manipulation_context=ctx,
        )

        # Demo 1: Gesture via WAV + VAD + CallableRecognizer
        wav_file = _write_wav(tmp_path / "wave.wav")
        recs_wav = mgr.execute_audio_stream(
            WavFileAudioInput(wav_file, chunk_duration_ms=30),
            EnergySpectralVAD(VADConfig(energy_threshold=0.015, min_speech_ms=200, silence_hangover_ms=300)),
            CallableSpeechRecognizer(
                lambda _a, _sr: TranscriptionResult("Wave your right hand.", 0.96, "en", is_complete=True)
            ),
            source_type="wav",
        )
        assert len(recs_wav) == 1 and recs_wav[0].final_state == TaskState.COMPLETED.value

        backend.reset()
        ctx.clear_held_state()

        # Demo 2 & 3: Visual object detection & 3D localization via full FSM (OBSERVING -> LOCALIZING -> ...)
        r_find = mgr.execute_text("Find the red bottle.")
        assert r_find.final_state == TaskState.COMPLETED.value
        assert any(s["to_state"] == TaskState.OBSERVING.value for s in r_find.state_history)
        assert any(s["to_state"] == TaskState.LOCALIZING.value for s in r_find.state_history)
        assert r_find.verification_result is not None and r_find.verification_result["verified"] is True

        r_near = mgr.execute_text("Find the nearest object and tell me what it is.")
        assert r_near.final_state == TaskState.COMPLETED.value

        r_chair = mgr.execute_text("Point toward the chair.")
        assert r_chair.final_state == TaskState.COMPLETED.value

        backend.reset()
        ctx.clear_held_state()

        # Demo 4: Reach toward the red bottle
        r_reach = mgr.execute_text("Reach toward the red bottle.")
        assert r_reach.final_state == TaskState.COMPLETED.value

        backend.reset()
        ctx.clear_held_state()

        # Demo 6: Full Pick and Place ("Pick up the red bottle and place it on the table.")
        r_pnp = mgr.execute_text("Pick up the red bottle and place it on the table.")
        assert r_pnp.final_state == TaskState.COMPLETED.value
        assert r_pnp.verification_result is not None and r_pnp.verification_result["verified"] is True

        # Demo 7: Emergency Stop
        r_stop = mgr.execute_text("Stop immediately.")
        assert r_stop.final_state == TaskState.EMERGENCY_STOP.value
        assert estop.is_estopped is True
    finally:
        ctx.close()
        backend.close()


def test_unified_assistant_cli_smoke(tmp_path: Path) -> None:
    import run_robot_assistant

    log_f = tmp_path / "assistant_find.json"
    rc = run_robot_assistant.main(
        [
            "--backend",
            "mujoco-dynamic",
            "--input",
            "text",
            "--text",
            "Find the red bottle.",
            "--camera",
            "simulated",
            "--save-log",
            str(log_f),
        ]
    )
    assert rc == 0
    payload = json.loads(log_f.read_text(encoding="utf-8"))
    assert payload["backend_status"]["is_dynamic_physics"] is True
    assert payload["tasks"][0]["final_state"] == "COMPLETED"

    rc_hw = run_robot_assistant.main(
        ["--backend", "unitree", "--input", "text", "--text", "Wave your right hand."]
    )
    assert rc_hw == 2
