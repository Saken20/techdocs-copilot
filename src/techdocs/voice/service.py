"""Voice round-trip: ASR -> short RAG answer -> TTS, with per-stage timings."""

from __future__ import annotations

import asyncio
import time

from pydantic import BaseModel, Field

from techdocs.answer.service import AnswerService
from techdocs.core.protocols import ASR, TTS
from techdocs.core.telemetry import span
from techdocs.core.types import Answer, Language


class VoiceResult(BaseModel):
    transcript: str
    lang: Language
    answer: Answer
    audio_wav: bytes = Field(repr=False)
    timings_ms: dict[str, float]


class VoiceService:
    def __init__(self, asr: ASR, tts: TTS, answers: AnswerService) -> None:
        self.asr = asr
        self.tts = tts
        self.answers = answers

    async def round_trip(self, audio: bytes, lang: Language | None = None) -> VoiceResult:
        t: dict[str, float] = {}
        with span("voice.round_trip"):
            t0 = time.perf_counter()
            with span("voice.asr"):
                tr = await asyncio.to_thread(self.asr.transcribe, audio, lang)
            t["asr"] = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            ans = await self.answers.answer(tr.text, lang=lang or tr.lang, short=True)
            t["rag"] = (time.perf_counter() - t1) * 1000
            t2 = time.perf_counter()
            with span("voice.tts"):
                wav = await asyncio.to_thread(self.tts.synthesize, ans.text, ans.lang)
            t["tts"] = (time.perf_counter() - t2) * 1000
        # "end of speech -> start of answer audio" = whole pipeline (no streaming yet)
        t["round_trip"] = (time.perf_counter() - t0) * 1000
        return VoiceResult(
            transcript=tr.text,
            lang=ans.lang,
            answer=ans,
            audio_wav=wav,
            timings_ms={k: round(v, 1) for k, v in t.items()},
        )
