"""DoD demo: error code -> checklist with page+bbox, diagram question, v2 incremental reindex,
voice round-trip in ru and kk. ``python -m techdocs.demo [--offline]``."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from techdocs.app import Container, build_container
from techdocs.core.config import DATA_DIR, Settings, get_settings
from techdocs.core.logging import configure_logging
from techdocs.core.types import Answer, Language

QUESTIONS = {
    "error_checklist": "Как устранить ошибку E-32 на LF-1000? Нужен чек-лист.",
    "diagram": "Что обозначено как B1 на схеме «Схема электрическая принципиальная» LF-1000?",
    "v2_new_code": "Что означает код ошибки E-61 на LF-1000?",
}
VOICE = {
    Language.RU: "Что означает код ошибки E-32 на LF-1000?",
    Language.KK: "LF-1000 жабдығында E-32 қатесі нені білдіреді?",
}


def out(title: str, data: Any) -> None:
    sys.stdout.write(f"\n=== {title} ===\n{json.dumps(data, ensure_ascii=False, indent=1)}\n")


def brief(a: Answer) -> dict[str, Any]:
    return {
        "found": a.found,
        "text": a.text,
        "checklist": a.checklist.model_dump() if a.checklist else None,
        "citations": [
            {"doc": c.doc_id, "page": c.page, "bbox": [round(v, 1) for v in c.bbox]}
            for c in a.citations
        ],
        "pipeline": a.pipeline,
        "latency_ms": a.latency_ms,
    }


async def run(c: Container, *, voice: bool, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    out("1. error code -> checklist", brief(await c.answers.answer(QUESTIONS["error_checklist"])))
    out("2. diagram question", brief(await c.answers.answer(QUESTIONS["diagram"])))

    ing = c.ingestor(graph_llm=False)
    v1 = Path(c.settings.docs_dir) / "lf1000-errors.pdf"
    v2 = DATA_DIR / "docs_v2" / "lf1000-errors.pdf"
    before = brief(await c.answers.answer(QUESTIONS["v2_new_code"]))
    rep, _ = await ing.ingest_file(v2, "lf1000-errors")
    c.refresh()
    after = brief(await c.answers.answer(QUESTIONS["v2_new_code"]))
    back, _ = await ing.ingest_file(v1, "lf1000-errors")
    c.refresh()
    out(
        "3. incremental reindex (docs_v2/lf1000-errors.pdf, then back to v1)",
        {
            "to_v2": rep.__dict__,
            "back_to_v1": back.__dict__,
            "E-61 before": before["found"],
            "E-61 after v2": after,
        },
    )

    if not voice:
        return
    for lang, q in VOICE.items():
        audio = c.tts.synthesize(q, lang)  # stand-in for the engineer's recorded question
        (outdir / f"question_{lang.value}.wav").write_bytes(audio)
        res = await c.voice.round_trip(audio, lang)
        (outdir / f"answer_{lang.value}.wav").write_bytes(res.audio_wav)
        out(
            f"4. voice round-trip ({lang.value})",
            {
                "transcript": res.transcript,
                "answer": res.answer.text,
                "citations": brief(res.answer)["citations"],
                "timings_ms": res.timings_ms,
            },
        )


def offline_container(tmp: Path) -> Container:
    s = Settings(
        _env_file=None,
        model_provider="fake",
        qdrant_url=None,
        qdrant_path=":memory:",
        database_url="sqlite://",
        var_dir=tmp,
        graph_llm_extract=False,
    )
    c = Container(s)
    asyncio.run(c.ingestor().ingest_dir(s.docs_dir, only=None))
    return c


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="techdocs.demo")
    ap.add_argument("--offline", action="store_true", help="fake models, temp in-memory index")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="where to write demo WAVs")
    args = ap.parse_args(argv)
    # Windows consoles default to cp1251/cp1252 and choke on kk/ru text and symbols
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    s = get_settings()
    configure_logging("WARNING", json=True)
    with tempfile.TemporaryDirectory() as tmp:
        c = offline_container(Path(tmp)) if args.offline else build_container(s)
        try:
            outdir = args.out or Path(c.settings.var_dir) / "demo"
            asyncio.run(run(c, voice=not args.no_voice, outdir=outdir))
        finally:
            c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
