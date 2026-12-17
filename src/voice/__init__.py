"""Voice Input, Voice Activity Detection (VAD), and Speech Recognition subsystem."""

from voice.audio_input import (
    AudioCaptureError,
    AudioChunk,
    AudioDeviceInfo,
    AudioInputSource,
    BufferAudioInput,
    SoundDeviceAudioInput,
    WavFileAudioInput,
)
from voice.capture import CaptureReport, capture_audio_segments
from voice.config import VoiceConfig
from voice.speech_recognition import (
    ASRAvailability,
    CallableSpeechRecognizer,
    FasterWhisperRecognizer,
    SpeechRecognizer,
    TranscriptionResult,
    create_speech_recognizer,
)
from voice.vad import (
    EnergySpectralVAD,
    SileroOnnxVAD,
    SpeechSegment,
    VADConfig,
    VADDiagnostics,
    VADFrameDecision,
    VoiceActivityDetector,
    create_vad,
)

__all__ = [
    "ASRAvailability",
    "AudioCaptureError",
    "AudioChunk",
    "AudioDeviceInfo",
    "AudioInputSource",
    "BufferAudioInput",
    "CallableSpeechRecognizer",
    "CaptureReport",
    "EnergySpectralVAD",
    "FasterWhisperRecognizer",
    "SileroOnnxVAD",
    "SoundDeviceAudioInput",
    "SpeechRecognizer",
    "SpeechSegment",
    "TranscriptionResult",
    "VADConfig",
    "VADDiagnostics",
    "VADFrameDecision",
    "VoiceActivityDetector",
    "VoiceConfig",
    "WavFileAudioInput",
    "capture_audio_segments",
    "create_speech_recognizer",
    "create_vad",
]
