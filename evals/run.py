"""Eval runner: ``python -m evals.run [--llm fake|live] [--pipeline X|all] [--split dev|test]``.

Per-question records go to ``evals/runs/<llm>-<split>-<pipeline>[-retrieval].jsonl`` and are
resumable (already scored ids are skipped). Live runs then regenerate ``evals/results.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from evals.judge import HeuristicJudge, Judge, LLMJudge
from evals.metrics import best_iou, fact_match, first_hit_rank, load_questions, page_ok
from techdocs.answer.service import context_for, format_context
from techdocs.app import Container, build_container
from techdocs.core.config import PIPELINES, PipelineName
from techdocs.core.logging import configure_logging
from techdocs.core.types import Answer, RetrievedChunk
from techdocs.index.text import ASM_RE, CODE_RE, PART_RE, PROC_RE

EVALS_DIR = Path(__file__).resolve().parent
RUNS_DIR = EVALS_DIR / "runs"
_ID_RES = (CODE_RE, PART_RE, PROC_RE, ASM_RE)


def ids_in(text: str) -> set[str]:
    return {
        m.replace("E", "E-") if m[1:].isdigit() else m for r in _ID_RES for m in r.findall(text)
    }


def locs(c: Container, r: RetrievedChunk) -> list[dict[str, Any]]:
    prov = r.chunk.meta.get("provenance") or []
    chunks = [c.retriever.chunks[p] for p in prov if p in c.retriever.chunks] or [r.chunk]
    return [{"doc_id": x.doc_id, "page": x.page, "bbox": list(x.bbox)} for x in chunks]


def base_record(q: dict[str, Any], pipeline: str) -> dict[str, Any]:
    keys = ("id", "split", "category", "lang", "template", "intent", "answerable")
    return {**{k: q[k] for k in keys}, "pipeline": pipeline}


async def eval_retrieval(c: Container, q: dict[str, Any], pipeline: PipelineName) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = await c.retriever.retrieve(q["question"], pipeline)
    rec = base_record(q, pipeline)
    rec["rank"] = first_hit_rank([locs(c, x) for x in r.chunks], q["gold"], c.settings.top_k)
    rec["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    rec["reformulations"] = sum(1 for t in r.trace if t.get("step") == "search") - 1
    return rec


async def eval_answer(
    c: Container, judge: Judge, q: dict[str, Any], pipeline: PipelineName
) -> dict[str, Any]:
    a: Answer = await c.answers.answer(q["question"], pipeline=pipeline)
    rec = base_record(q, pipeline)
    gold = q["gold"]
    rec["rank"] = first_hit_rank([locs(c, x) for x in a.retrieved], gold, c.settings.top_k)
    cites = [{"doc_id": x.doc_id, "page": x.page, "bbox": list(x.bbox)} for x in a.citations]
    ctx = context_for(a.retrieved[: c.settings.answer_context_chunks], a.lang)
    context = format_context(ctx)
    fm = fact_match(a.text, q["must_include"]) if a.found and q["answerable"] else 0.0
    grounded = ids_in(a.text) <= ids_in(context + " " + q["question"])
    rec.update(
        found=a.found,
        text=a.text,
        checklist=a.checklist is not None,
        citations=cites,
        cite_page_ok=any(page_ok(x, gold) for x in cites),
        cite_page_share=sum(page_ok(x, gold) for x in cites) / len(cites) if cites else 0.0,
        cite_iou=round(best_iou(cites, gold), 3),
        fact_match=fm,
        ids_grounded=grounded,
        latency_ms=a.latency_ms,
        reformulations=sum(1 for t in a.trace if t.get("step") == "search") - 1,
        judge_correct=None,
        judge_faithful=None,
        judge_reason="",
    )
    if a.found:
        if isinstance(judge, HeuristicJudge):
            judge.signals = (fm == 1.0, grounded)
        ref = q["answer"] if q["answerable"] else None
        try:
            v = await judge.grade(q["question"], ref, a.text, context, q["must_include"])
            rec["judge_correct"] = v.correct if q["answerable"] else False
            rec["judge_faithful"] = v.faithful
            rec["judge_reason"] = v.reason[:200]
        except Exception as e:  # a failed judgement is recorded, not guessed
            rec["judge_reason"] = f"judge_error: {str(e)[:120]}"
    return rec


def run_path(
    llm: str, split: str, pipeline: str, retrieval_only: bool, runs: Path, tag: str = ""
) -> Path:
    suffix = ("-retrieval" if retrieval_only else "") + (f"-{tag}" if tag else "")
    return runs / f"{llm}-{split}-{pipeline}{suffix}.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


async def run_one(
    c: Container,
    judge: Judge,
    questions: list[dict[str, Any]],
    pipeline: PipelineName,
    path: Path,
    retrieval_only: bool,
) -> list[dict[str, Any]]:
    done = {r["id"] for r in read_jsonl(path)}
    todo = [q for q in questions if q["id"] not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with path.open("a", encoding="utf-8") as f:
        for i, q in enumerate(todo, start=1):
            if retrieval_only:
                rec = await eval_retrieval(c, q, pipeline)
            else:
                rec = await eval_answer(c, judge, q, pipeline)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                el = time.perf_counter() - t0
                sys.stderr.write(f"[{pipeline}] {i}/{len(todo)} {el:.0f}s\n")
    keep = {q["id"] for q in questions}
    return [r for r in read_jsonl(path) if r["id"] in keep]


def offline(tmp: Path) -> Container:
    from techdocs.demo import offline_container

    return offline_container(tmp)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evals.run")
    ap.add_argument("--llm", choices=["fake", "live"], default="live")
    ap.add_argument("--fake", action="store_true", help="alias for --llm fake")
    ap.add_argument("--pipeline", default="hybrid_rerank_graph", help="name or 'all'")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--retrieval-only", action="store_true", help="hit@5/MRR without answers")
    ap.add_argument("--limit", type=int, default=0, help="first N questions (smoke runs)")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for tuning experiments (not reported)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    llm = "fake" if args.fake else args.llm
    configure_logging("WARNING", json=True)
    pipes: list[PipelineName] = (
        list(PIPELINES) if args.pipeline == "all" else [p for p in PIPELINES if p == args.pipeline]
    )
    if not pipes:
        ap.error(f"unknown pipeline {args.pipeline}")
    questions = load_questions(split=args.split)
    if args.limit:
        questions = questions[: args.limit]

    from evals.metrics import summarize

    with tempfile.TemporaryDirectory() as tmp:
        c = offline(Path(tmp)) if llm == "fake" else build_container()
        runs = Path(tmp) / "runs" if llm == "fake" else RUNS_DIR
        judge: Judge = HeuristicJudge() if llm == "fake" else LLMJudge(c.llm)

        async def go() -> None:  # one loop: async model clients bind to it
            for p in pipes:
                path = run_path(llm, args.split, p, args.retrieval_only, runs, args.tag)
                rows = await run_one(c, judge, questions, p, path, args.retrieval_only)
                s = summarize(rows)
                sys.stdout.write(f"{p}: {json.dumps(s, ensure_ascii=False, default=str)}\n")

        try:
            asyncio.run(go())
        finally:
            c.close()
    if llm == "live" and not args.no_report:
        from evals.report import write_results

        write_results()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
