"""Voice round-trip eval: Piper-synthesized ru/kk test questions -> Whisper -> RAG -> Piper.

``python -m evals.voice [--n 8] [--llm fake|live]``. The questions are TTS-generated, not
recorded by people, so WER here is optimistic for clean audio and pessimistic for codes that
the kk voice cannot pronounce. Results: ``evals/runs/voice.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from evals.metrics import fact_match, load_questions, mean, pct, wer
from evals.run import RUNS_DIR, offline
from techdocs.app import Container, build_container
from techdocs.core.logging import configure_logging
from techdocs.core.types import Language


def pick(n: int) -> list[dict[str, Any]]:
    qs = [q for q in load_questions(split="test") if q["answerable"]]
    out: list[dict[str, Any]] = []
    for lang in ("ru", "kk"):
        out += [q for q in qs if q["lang"] == lang][:n]
    return out


async def run(c: Container, qs: list[dict[str, Any]], wav_dir: Path) -> list[dict[str, Any]]:
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for q in qs:
        lang = Language(q["lang"])
        audio = await asyncio.to_thread(c.tts.synthesize, q["question"], lang)
        (wav_dir / f"{q['id']}_q.wav").write_bytes(audio)
        res = await c.voice.round_trip(audio, lang)
        (wav_dir / f"{q['id']}_a.wav").write_bytes(res.audio_wav)
        a = res.answer
        rows.append(
            {
                "id": q["id"],
                "lang": q["lang"],
                "category": q["category"],
                "question": q["question"],
                "transcript": res.transcript,
                "wer": round(wer(q["question"], res.transcript), 3),
                "found": a.found,
                "answer": a.text,
                "fact_match": fact_match(a.text, q["must_include"]) if a.found else 0.0,
                "timings_ms": res.timings_ms,
            }
        )
        sys.stderr.write(f"{q['id']} {q['lang']} wer={rows[-1]['wer']} {res.timings_ms}\n")
    return rows


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for lang in sorted({r["lang"] for r in rows}):
        rs = [r for r in rows if r["lang"] == lang]
        t = {k: [r["timings_ms"][k] for r in rs] for k in ("asr", "rag", "tts", "round_trip")}
        out[lang] = {
            "n": len(rs),
            "wer_mean": mean(r["wer"] for r in rs),
            "answer_fact_match": mean(r["fact_match"] for r in rs),
            **{f"{k}_p50_ms": pct(v, 0.5) for k, v in t.items()},
            "round_trip_p95_ms": pct(t["round_trip"], 0.95),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evals.voice")
    ap.add_argument("--n", type=int, default=8, help="questions per language")
    ap.add_argument("--llm", choices=["fake", "live"], default="live")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    configure_logging("WARNING", json=True)
    with tempfile.TemporaryDirectory() as tmp:
        c = offline(Path(tmp)) if args.llm == "fake" else build_container()
        try:
            wav_dir = Path(c.settings.var_dir) / "voice_eval"
            rows = asyncio.run(run(c, pick(args.n), wav_dir))
        finally:
            c.close()
    data = {"summary": summary(rows), "items": rows, "tts_generated_questions": True}
    if args.llm == "live":
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        (RUNS_DIR / "voice.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=1), "utf-8"
        )
    sys.stdout.write(json.dumps(data["summary"], ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
