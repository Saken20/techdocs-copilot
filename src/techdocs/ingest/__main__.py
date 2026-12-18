"""CLI: ``python -m techdocs.ingest [--docs DIR] [--only ID ...] [--force] [--no-vlm]``."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from techdocs.app import build_container
from techdocs.core.config import get_settings
from techdocs.core.logging import configure_logging


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="techdocs.ingest")
    ap.add_argument("--docs", type=Path, default=None, help="directory with PDFs")
    ap.add_argument("--only", nargs="*", help="doc ids to (re)ingest")
    ap.add_argument("--force", action="store_true", help="re-parse even if sha256 is unchanged")
    ap.add_argument("--no-vlm", action="store_true", help="skip VLM diagram/OCR reading")
    ap.add_argument("--no-graph-llm", action="store_true", help="rules-only graph extraction")
    ap.add_argument("--report", type=Path, default=None, help="write JSON report here")
    args = ap.parse_args(argv)
    # Windows consoles default to cp1251/cp1252 and choke on kk/ru text and symbols
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    s = get_settings()
    configure_logging(s.log_level, json=s.log_json)
    c = build_container(s)
    try:
        ing = c.ingestor(
            use_vlm=False if args.no_vlm else None,
            graph_llm=False if args.no_graph_llm else None,
        )
        rep = asyncio.run(ing.ingest_dir(args.docs or s.docs_dir, only=args.only, force=args.force))
        out = rep.to_dict()
        out["graph"] = c.store.graph_stats()
        out["chunks_total"] = c.store.count_chunks()
        out["vectors_total"] = c.vectors.count()
        text = json.dumps(out, ensure_ascii=False, indent=1)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(text, encoding="utf-8")
        summary = {k: out[k] for k in ("seconds", "totals", "parse", "graph", "chunks_total")}
        sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    finally:
        c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
