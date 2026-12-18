"""ASR (faster-whisper) and TTS (Piper) loaded lazily from models/, plus offline fakes."""

from __future__ import annotations

import importlib
import io
import math
import struct
import threading
import wave
from pathlib import Path
from typing import Any

from techdocs.core.config import Settings
from techdocs.core.errors import AudioDecodeError, ModelUnavailableError
from techdocs.core.lang import detect_language
from techdocs.core.logging import get_logger
from techdocs.core.protocols import Transcript
from techdocs.core.types import Language
from techdocs.index.rerank import local_model_path

log = get_logger(__name__)

WHISPER_LANG = {Language.RU: "ru", Language.KK: "kk", Language.EN: "en"}


def wav_duration(audio: bytes) -> float:
    try:
        with wave.open(io.BytesIO(audio)) as w:
            return float(w.getnframes()) / float(w.getframerate())
    except (wave.Error, EOFError):
        return 0.0


def silent_wav(seconds: float, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        n = int(seconds * rate)
        # quiet 220 Hz tone so the file is audibly "something" in the UI
        w.writeframes(b"".join(struct.pack("<h", int(800 * math.sin(i / 11.5))) for i in range(n)))
    return buf.getvalue()


def decode_16k_mono(audio: bytes) -> Any:
    """Bytes -> float32 16 kHz mono; faster-whisper's own decoder breaks on PyAV>=15."""
    import numpy as np

    try:
        import soundfile as sf

        data, rate = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if rate != 16000 and len(mono):
            n = int(len(mono) * 16000 / rate)
            mono = np.interp(np.linspace(0, len(mono) - 1, n), np.arange(len(mono)), mono)
        return mono.astype(np.float32)
    except Exception:  # webm/opus from the browser: soundfile can't read it
        import av

        chunks: list[Any] = []
        try:
            with av.open(io.BytesIO(audio), mode="r") as container:
                res = av.AudioResampler(format="s16", layout="mono", rate=16000)
                for frame in container.decode(audio=0):
                    chunks.extend(f.to_ndarray().reshape(-1) for f in res.resample(frame))
                chunks.extend(f.to_ndarray().reshape(-1) for f in res.resample(None))
        except (av.error.FFmpegError, ValueError) as e:
            raise AudioDecodeError(f"cannot decode audio: {e}") from e
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return (np.concatenate(chunks).astype(np.float32) / 32768.0).astype(np.float32)


class FasterWhisperASR:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as e:  # pragma: no cover
                    raise ModelUnavailableError("pip install -e .[voice]") from e
                path = local_model_path(self.s, self.s.whisper_model)
                device = self.s.whisper_device
                if device == "auto":
                    import ctranslate2

                    device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
                ctype = "float16" if device == "cuda" else "int8"
                try:
                    self._model = WhisperModel(path, device=device, compute_type=ctype)
                except Exception:  # CUDA libs missing -> CPU int8
                    self._model = WhisperModel(path, device="cpu", compute_type="int8")
                    device = "cpu"
                log.info("asr_loaded", path=path, device=device)
        return self._model

    def _run(self, pcm: Any, lang: Language | None) -> tuple[str, Any]:
        segments, info = self._load().transcribe(
            pcm,
            language=WHISPER_LANG[lang] if lang else None,
            beam_size=1,
            vad_filter=True,
            initial_prompt=self.s.whisper_prompt or None,
        )
        return " ".join(s.text.strip() for s in segments).strip(), info

    def transcribe(self, audio: bytes, lang: Language | None = None) -> Transcript:
        pcm = decode_16k_mono(audio)
        try:
            text, info = self._run(pcm, lang)
        except RuntimeError as e:
            # CUDA device visible but cuBLAS/cuDNN DLLs absent: only fails at first encode
            if not any(k in str(e).lower() for k in ("cublas", "cudnn", "cuda")):
                raise
            log.warning("asr_cuda_failed_fallback_cpu", error=str(e)[:160])
            from faster_whisper import WhisperModel

            path = local_model_path(self.s, self.s.whisper_model)
            with self._lock:
                self._model = WhisperModel(path, device="cpu", compute_type="int8")
            text, info = self._run(pcm, lang)
        detected = {"kk": Language.KK, "en": Language.EN}.get(info.language, Language.RU)
        return Transcript(text=text, lang=lang or detected, duration_s=float(info.duration))


class PiperTTS:
    """One Piper voice per language; English falls back to the Russian voice (no en voice)."""

    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self._voices: dict[str, Any] = {}
        self._lock = threading.Lock()

    def voice_path(self, lang: Language) -> Path:
        name = self.s.piper_voice_kk if lang == Language.KK else self.s.piper_voice_ru
        return Path(self.s.models_dir) / "piper" / f"{name}.onnx"

    def _voice(self, lang: Language) -> Any:
        path = self.voice_path(lang)
        with self._lock:
            if path.name not in self._voices:
                if not path.exists():
                    raise ModelUnavailableError(f"Piper voice missing: {path}")
                try:
                    piper_mod: Any = importlib.import_module("piper_tts")
                except ImportError:  # pragma: no cover - older package name
                    piper_mod = importlib.import_module("piper")
                self._voices[path.name] = piper_mod.PiperVoice.load(path)
                log.info("tts_loaded", voice=path.name)
        return self._voices[path.name]

    def synthesize(self, text: str, lang: Language) -> bytes:
        voice = self._voice(lang)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            voice.synthesize_wav(text, w)
        return buf.getvalue()


class FakeASR:
    """Returns ``text`` (or the WAV's embedded transcript for tests); never loads a model."""

    def __init__(self, text: str = "Что означает код ошибки E-32 на LF-1000?") -> None:
        self.text = text
        self.calls = 0

    def transcribe(self, audio: bytes, lang: Language | None = None) -> Transcript:
        self.calls += 1
        marker = b"TRANSCRIPT:"
        text = self.text
        if marker in audio:
            text = audio.split(marker, 1)[1].decode("utf-8", "ignore").strip("\x00 ")
        return Transcript(
            text=text, lang=lang or detect_language(text), duration_s=wav_duration(audio)
        )


class FakeTTS:
    def __init__(self) -> None:
        self.calls = 0

    def synthesize(self, text: str, lang: Language) -> bytes:
        self.calls += 1
        return silent_wav(min(0.05 * len(text), 3.0))
