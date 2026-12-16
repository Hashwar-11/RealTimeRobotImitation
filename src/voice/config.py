"""Configuration loader for voice input, VAD, speech recognition, and validation thresholds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("null", "Null", "NULL", "~", ""):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _load_flat_yaml_or_json(text: str, suffix: str) -> dict[str, Any]:
    if suffix.lower() == ".json":
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("JSON config root must be an object")
        return data

    try:
        import yaml  # type: ignore[import-untyped]

        loaded = yaml.safe_load(text) or {}
        if not isinstance(loaded, dict):
            raise ValueError("YAML config root must be a mapping")
        return loaded
    except ImportError:
        pass

    result: dict[str, Any] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            raise ValueError(f"Invalid config syntax on line {line_no}: {raw_line!r}")
        key, raw_val = stripped.split(":", 1)
        # Strip inline comments only outside quotes
        in_quote = False
        quote_char = ""
        cleaned_chars: list[str] = []
        for ch in raw_val:
            if ch in ('"', "'"):
                if not in_quote:
                    in_quote = True
                    quote_char = ch
                elif ch == quote_char:
                    in_quote = False
            elif ch == "#" and not in_quote:
                break
            cleaned_chars.append(ch)
        result[key.strip()] = _parse_scalar("".join(cleaned_chars))
    return result


@dataclass(frozen=True)
class VoiceConfig:
    """Validated configuration for audio capture, VAD, speech recognition, and NLU."""

    sample_rate_hz: int = 16000
    channels: int = 1
    chunk_duration_ms: int = 30
    device: int | str | None = None
    listening_mode: str = "push_to_talk"  # "push_to_talk" or "continuous"
    max_queue_chunks: int = 64

    vad_backend: str = "energy_spectral"  # "energy_spectral" or "silero_onnx"
    vad_energy_threshold: float = 0.015
    vad_min_speech_ms: int = 250
    vad_silence_hangover_ms: int = 450
    vad_max_utterance_s: float = 8.0
    silero_model_path: str | None = None

    stt_backend: str = "faster_whisper"
    stt_model_size: str = "tiny.en"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    stt_language: str | None = "en"
    stt_local_files_only: bool = True
    stt_download_root: str | None = None
    stt_cpu_threads: int = 2

    min_transcription_confidence: float = 0.65
    min_parse_confidence: float = 0.70
    has_actuated_head: bool = False

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be > 0, got {self.sample_rate_hz}")
        if self.channels != 1:
            raise ValueError(f"Only mono capture (channels=1) is supported, got {self.channels}")
        if self.chunk_duration_ms <= 0:
            raise ValueError(f"chunk_duration_ms must be > 0, got {self.chunk_duration_ms}")
        if self.listening_mode not in ("push_to_talk", "continuous"):
            raise ValueError(f"Invalid listening_mode: {self.listening_mode!r}")
        if self.vad_max_utterance_s <= 0.2:
            raise ValueError("vad_max_utterance_s must be > 0.2")

    @property
    def chunk_samples(self) -> int:
        return int(round(self.sample_rate_hz * (self.chunk_duration_ms / 1000.0)))

    @classmethod
    def from_file(cls, path: str | Path) -> VoiceConfig:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Voice config file not found: {p}")
        data = _load_flat_yaml_or_json(p.read_text(encoding="utf-8"), p.suffix)
        valid_fields = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**valid_fields)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
