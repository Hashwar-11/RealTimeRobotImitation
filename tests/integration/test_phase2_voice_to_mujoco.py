"""Integration tests wiring Phase 1 WAV/VAD/NLU into Phase 2 TaskExecutionManager & MuJoCo."""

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

from language import CommandValidator, NaturalLanguageCommandParser
from robot import MuJoCoKinematicRobotBackend
from safety import EmergencyStopController
from skills import create_default_skill_registry
from task_manager import TaskExecutionManager, TaskState
from voice import (
    CallableSpeechRecognizer,
    EnergySpectralVAD,
    TranscriptionResult,
    VADConfig,
    WavFileAudioInput,
)


def _write_voiced_command_wav(path: Path, sample_rate_hz: int = 16000) -> Path:
    """Synthesizes leading silence + 0.6s speech-like harmonic bursts + trailing silence WAV."""
    n_sil_pre = int(0.15 * sample_rate_hz)
    n_voice = int(0.60 * sample_rate_hz)
    n_sil_post = int(0.50 * sample_rate_hz)
    t = np.arange(n_voice, dtype=np.float32) / float(sample_rate_hz)
    # Mix harmonic voice components so ZCR sits inside speech band (~0.03-0.12).
    voice = 0.22 * np.sin(2.0 * np.pi * 180.0 * t) + 0.14 * np.sin(2.0 * np.pi * 520.0 * t)
    audio = np.concatenate(
        [
            np.zeros(n_sil_pre, dtype=np.float32),
            voice.astype(np.float32),
            np.zeros(n_sil_post, dtype=np.float32),
        ]
    )
    pcm16 = np.clip(audio * 32767.0, -32767.0, 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(pcm16.tobytes())
    return path


@pytest.mark.parametrize(
    ("transcript", "expected_skill", "expected_state"),
    [
        ("Wave your right hand.", "wave", TaskState.COMPLETED.value),
        ("Wave your left hand.", "wave", TaskState.COMPLETED.value),
        ("Raise your right hand.", "raise_hand", TaskState.COMPLETED.value),
        ("Raise your left hand.", "raise_hand", TaskState.COMPLETED.value),
        ("Greet me.", "greet", TaskState.COMPLETED.value),
        ("Stop.", "emergency_stop", TaskState.EMERGENCY_STOP.value),
    ],
)
def test_end_to_end_wav_to_mujoco_simulation(
    tmp_path: Path,
    transcript: str,
    expected_skill: str,
    expected_state: str,
) -> None:
    wav_path = _write_voiced_command_wav(tmp_path / "cmd.wav")
    estop = EmergencyStopController()
    robot = MuJoCoKinematicRobotBackend(estop=estop)
    try:
        mgr = TaskExecutionManager(
            robot=robot,
            registry=create_default_skill_registry(),
            estop=estop,
            parser=NaturalLanguageCommandParser(),
            validator=CommandValidator(has_actuated_head=False),
        )
        audio_src = WavFileAudioInput(wav_path, chunk_duration_ms=30)
        vad = EnergySpectralVAD(
            VADConfig(
                sample_rate_hz=16000,
                energy_threshold=0.015,
                min_speech_ms=200,
                silence_hangover_ms=300,
            )
        )
        recognizer = CallableSpeechRecognizer(
            lambda _a, _sr: TranscriptionResult(
                transcription=transcript,
                confidence=0.95,
                language="en",
                is_complete=True,
            ),
            backend_name="test_wav_callable_asr",
        )

        records = mgr.execute_audio_stream(audio_src, vad, recognizer, source_type="wav")
        assert len(records) == 1
        rec = records[0]
        assert rec.selected_skill == expected_skill
        assert rec.final_state == expected_state
        if expected_state == TaskState.COMPLETED.value:
            assert rec.feasibility_ok is True
            assert rec.verification_result is not None
            assert rec.verification_result["verified"] is True
        else:
            assert estop.is_estopped is True
    finally:
        robot.close()


def test_ambiguous_and_unsupported_commands_do_not_move_robot(tmp_path: Path) -> None:
    robot = MuJoCoKinematicRobotBackend()
    try:
        mgr = TaskExecutionManager(robot=robot, registry=create_default_skill_registry())
        q_before = robot.get_joint_positions()

        ambig = mgr.execute_text("Raise your hand.")
        assert ambig.final_state == TaskState.FAILED.value
        assert np.allclose(robot.get_joint_positions(), q_before)

        unsup = mgr.execute_text("Fly to the moon right now.")
        assert unsup.final_state == TaskState.FAILED.value
        assert np.allclose(robot.get_joint_positions(), q_before)

        # Object-manipulation command without Phase 3 perception/skills registered is cleanly rejected in Phase 2.
        unreg = mgr.execute_text("Pick up the red bottle.")
        assert unreg.final_state == TaskState.FAILED.value
        assert "action_not_enabled" in unreg.failure_reason
        assert np.allclose(robot.get_joint_positions(), q_before)
    finally:
        robot.close()


def test_run_voice_demo_cli_text_and_wav_modes(tmp_path: Path) -> None:
    import run_voice_demo

    log_text = tmp_path / "text_demo.json"
    rc_text = run_voice_demo.main(
        [
            "--backend",
            "mujoco",
            "--input",
            "text",
            "--text",
            "Raise your right hand.",
            "--save-log",
            str(log_text),
        ]
    )
    assert rc_text == 0
    payload_t = json.loads(log_text.read_text(encoding="utf-8"))
    assert payload_t["backend_status"]["simulation_mode"] == "kinematic_mujoco"
    assert payload_t["backend_status"]["is_dynamic_physics"] is False
    assert payload_t["tasks"][0]["final_state"] == "COMPLETED"
    assert payload_t["tasks"][0]["verification_result"]["verified"] is True

    wav_path = _write_voiced_command_wav(tmp_path / "raise_left.wav")
    log_wav = tmp_path / "wav_demo.json"
    rc_wav = run_voice_demo.main(
        [
            "--backend",
            "mujoco",
            "--input",
            "wav",
            "--file",
            str(wav_path),
            "--mock-transcript",
            "Raise your left hand.",
            "--save-log",
            str(log_wav),
        ]
    )
    assert rc_wav == 0
    payload_w = json.loads(log_wav.read_text(encoding="utf-8"))
    assert payload_w["tasks"][0]["transcription"]["backend"] == "simulated_callable_asr"
    assert payload_w["tasks"][0]["selected_skill"] == "raise_hand"
    assert payload_w["tasks"][0]["skill_params"]["arm"] == "left"
    assert payload_w["tasks"][0]["final_state"] == "COMPLETED"

    # Unitree hardware backend must remain safety-disabled with non-zero exit code.
    rc_hw = run_voice_demo.main(["--backend", "unitree", "--input", "text", "--text", "Wave your right hand."])
    assert rc_hw == 2
