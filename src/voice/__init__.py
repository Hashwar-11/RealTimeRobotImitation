"""Voice Input, Voice Activity Detection (VAD), and Speech Recognition subsystem."""

from voice.audio_input import (
    AudioChunk,
    AudioDeviceInfo,
    AudioInputSource,
    BufferAudioInput,
    SoundDeviceAudioInput,
    WavFileAudioInput,
)
from voice.config import VoiceConfig
from voice.speech_recognition import (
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
    VADFrameDecision,
    VoiceActivityDetector,
    create_vad,
)

__all__ = [
    "AudioChunk",
    "AudioDeviceInfo",
    "AudioInputSource",
    "BufferAudioInput",
    "CallableSpeechRecognizer",
    "EnergySpectralVAD",
    "FasterWhisperRecognizer",
    "SileroOnnxVAD",
    "SoundDeviceAudioInput",
    "SpeechRecognizer",
    "SpeechSegment",
    "TranscriptionResult",
    "VADConfig",
    "VADFrameDecision",
    "VoiceActivityDetector",
    "VoiceConfig",
    "WavFileAudioInput",
    "create_speech_recognizer",
    "create_vad",
]
