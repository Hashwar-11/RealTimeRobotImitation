# Phase 1 Milestone Report — Voice Input, VAD, Speech Recognition, Natural Language Understanding & E-Stop

## 1. What Was Implemented
- Completed Phase 0 repository & MJCF architecture audit in [`docs/system_architecture_audit.md`](system_architecture_audit.md).
- Implemented Phase 1 modular subsystems as clean sibling packages alongside untouched `src/imitation/`:
  - **Voice Configuration:** Flat YAML/JSON loader with stdlib fallback (works with or without `pyyaml`) in [`src/voice/config.py`](../src/voice/config.py) and defaults in [`config/voice.yaml`](../config/voice.yaml) (`16 kHz` mono, `push_to_talk`, CPU `int8` `tiny.en`, `local_files_only=true`).
  - **Audio Capture Abstraction:** Non-blocking bounded-queue `SoundDeviceAudioInput` (`list_devices()`, push-to-talk, continuous mode) plus deterministic `BufferAudioInput` and `WavFileAudioInput` in [`src/voice/audio_input.py`](../src/voice/audio_input.py).
  - **Voice Activity Detection:** Adaptive noise-floor RMS + speech-band ZCR `EnergySpectralVAD` with overhang silence termination, short impulse rejection, and incomplete-utterance detection on truncation, plus an explicit local-only `SileroOnnxVAD` adapter in [`src/voice/vad.py`](../src/voice/vad.py).
  - **Speech Recognition Interface:** `TranscriptionResult` structured schema (`{transcription, confidence, language, is_complete, latency_ms}`), CPU `int8` `FasterWhisperRecognizer` with strict `local_files_only=True` offline cache guard, and `CallableSpeechRecognizer` test replay adapter in [`src/voice/speech_recognition.py`](../src/voice/speech_recognition.py).
  - **Natural Language Schema, Parser & Validator:** 14 typed `ActionType` categories (`wave`, `raise_hand`, `point`, `greet`, `look_toward`, `find_object`, `reach`, `grasp`, `lift`, `hold`, `place`, `release`, `stop`, `cancel`), `ArmSide`, `ObjectSpec`, `DestinationSpec`, `TaskCommand`, ambiguity/low-confidence/incomplete/unsupported rejection, optional `StructuredLLMBackend` hook that rejects raw joint/motor fields, and Unitree G1 capability validation (`has_actuated_head=False` warning on `look_toward`) in [`src/language/`](../src/language/).
  - **Independent Safety Latch:** Thread-safe `EmergencyStopController` with callback hooks and operator-confirmed reset, decoupled from STT, in [`src/safety/emergency_stop.py`](../src/safety/emergency_stop.py).
  - **CLI Tool:** [`scripts/listen_and_transcribe.py`](../scripts/listen_and_transcribe.py) supporting `--list-devices`, `--text`, `--wav`, and microphone capture modes.

## 2. Files Created
- [`docs/system_architecture_audit.md`](system_architecture_audit.md)
- [`docs/phase1_milestone_report.md`](phase1_milestone_report.md)
- [`config/voice.yaml`](../config/voice.yaml)
- [`src/voice/__init__.py`](../src/voice/__init__.py)
- [`src/voice/config.py`](../src/voice/config.py)
- [`src/voice/audio_input.py`](../src/voice/audio_input.py)
- [`src/voice/vad.py`](../src/voice/vad.py)
- [`src/voice/speech_recognition.py`](../src/voice/speech_recognition.py)
- [`src/language/__init__.py`](../src/language/__init__.py)
- [`src/language/task_schema.py`](../src/language/task_schema.py)
- [`src/language/command_parser.py`](../src/language/command_parser.py)
- [`src/language/command_validator.py`](../src/language/command_validator.py)
- [`src/safety/__init__.py`](../src/safety/__init__.py)
- [`src/safety/emergency_stop.py`](../src/safety/emergency_stop.py)
- [`scripts/listen_and_transcribe.py`](../scripts/listen_and_transcribe.py)
- [`tests/unit/test_phase1_voice_and_language.py`](../tests/unit/test_phase1_voice_and_language.py)

## 3. Files Modified
- **None** in `src/imitation/`, `assets/`, `pyproject.toml`, `README.md`, `outputs/demo_dataset*`, or existing BC checkpoints during Phases 0–1.

## 4. Existing Functionality Reused
- Existing `.venv` PortAudio dependency (`sounddevice==0.5.6`) for ALSA microphone device enumeration (`hw:0,0`).
- Existing `pythonpath = ["src"]` configuration in `pyproject.toml`.
- Existing 72 imitation/retargeting/sim tests executed as the unmodified regression gate.

## 5. Tests Added
In [`tests/unit/test_phase1_voice_and_language.py`](../tests/unit/test_phase1_voice_and_language.py) (`7` unit tests):
1. `test_voice_config_loads_yaml_and_validates`
2. `test_wav_and_buffer_audio_inputs_and_device_listing`
3. `test_energy_spectral_vad_segmentation_noise_rejection_and_incomplete_flush`
4. `test_stt_structured_output_and_offline_faster_whisper_guard`
5. `test_command_parser_all_prompt_examples_and_14_actions`
6. `test_parser_ambiguity_uncertainty_unsupported_and_llm_safety_guard`
7. `test_emergency_stop_controller_and_cli_script`

## 6. Tests Executed
1. Phase 1 unit tests: `MUJOCO_GL=egl .venv/bin/pytest tests/unit/test_phase1_voice_and_language.py -v`
2. Full regression suite: `MUJOCO_GL=egl .venv/bin/pytest -q`
3. Live CLI smoke checks: `.venv/bin/python scripts/listen_and_transcribe.py --text "Pick up the red bottle."` and `--list-devices`

## 7. Actual Test Results
- **Unit tests (Phase 1 only):** `7 passed in 0.87s` (`100%` pass, `n=7`, synthetic audio + deterministic text/replay tests).
- **Full regression suite:** **`79 passed in 112.92s (0:01:52)`** (`72` existing tests + `7` Phase 1 tests, `0` failed, `0` skipped).
- **Host audio device discovery:** Enumerated `8` ALSA capture entries including hardware input `index=0: HDA Intel PCH: ALC3246 Analog (hw:0,0)` (`2` channels, `44100 Hz`).

## 8. Performance Measurements (Intel Core i7-6650U CPU)
- `EnergySpectralVAD.process_chunk()` (`480` samples / `30 ms` chunk, `n=165` chunks): **mean `0.0265 ms`**, **P95 `0.0446 ms`**.
- `NaturalLanguageCommandParser` + `CommandValidator` (`n=450` parse+validate calls across 9 command templates): **mean `0.0276 ms`**, **P95 `0.0536 ms`**.
- Live `faster-whisper` CPU ASR latency was **not measured** because `faster-whisper` is not yet installed in `.venv` (honestly reported, not estimated).

## 9. Known Limitations
1. **`faster-whisper` / `onnxruntime` not installed in `.venv`:** Offline safety checks verify `FasterWhisperRecognizer` and `SileroOnnxVAD` refuse auto-download and raise clear errors when packages/models are absent; live microphone transcription requires installing `faster-whisper` + caching a local `tiny.en` model.
2. **Task execution (`TaskManager`, skills, MuJoCo motion dispatch) is not wired yet:** Scheduled for Phase 2 (`Wave`, `RaiseHand`, `Stop` in MuJoCo).
3. **Grammar coverage:** Deterministic parser covers the specified 14 action families and attributes (`color`, `material`, `size`, `closest`/`nearest`); arbitrary unseen phrasing outside those patterns either awaits an optional `StructuredLLMBackend` or returns `UNSUPPORTED`.

## 10. Remaining Work
- **Phase 2:** `src/robot/` (Unitree G1 MuJoCo adapter + physical interface), `src/skills/` (`WaveSkill`, `RaiseHandSkill`, `GreetSkill`), `src/task_manager/` (15-state FSM, timeouts, cancellation), and live MuJoCo execution tests.
- **Phases 3–9:** Object detection/tracking, RGB-D/stereo 3D localization + calibration, tabletop dynamic manipulation scene, Revo 5-finger grasp/lift/place, full voice-to-manipulation integration, and operator-gated hardware prep.

## 11. Exact Commands to Reproduce
```bash
MUJOCO_GL=egl .venv/bin/pytest tests/unit/test_phase1_voice_and_language.py -v
MUJOCO_GL=egl .venv/bin/pytest -q
.venv/bin/python scripts/listen_and_transcribe.py --text "Pick up the red bottle."
.venv/bin/python scripts/listen_and_transcribe.py --list-devices
```
