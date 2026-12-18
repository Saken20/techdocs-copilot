"""Builds the generated block of ``evals/results.md`` and ``evals/manual_review.md`` from runs.

Hand-written text outside the BEGIN/END markers (caveats, analysis) is preserved.
"""

from __future__ import annotations

import json
from typing import Any

from evals.metrics import load_questions, rescore, slice_by, summarize
from evals.run import EVALS_DIR, RUNS_DIR, read_jsonl
from techdocs.core.config import PIPELINES

RESULTS = EVALS_DIR / "results.md"
MANUAL = EVALS_DIR / "manual_review.md"
BEGIN, END = "<!-- BEGIN GENERATED -->", "<!-- END GENERATED -->"
DEFAULT = "hybrid_rerank_graph"


def f2(v: Any) -> str:
    return "–" if v is None else f"{v:.2f}"


def sec(v: Any) -> str:
    return "–" if v is None else f"{v / 1000:.1f} s"


def rows_for(split: str, pipeline: str) -> tuple[list[dict[str, Any]], bool]:
    """Answer-level records if present, else retrieval-only ones (flag = has answers)."""
    ans = read_jsonl(RUNS_DIR / f"live-{split}-{pipeline}.jsonl")
    if ans:
        return rescore(ans), True
    return read_jsonl(RUNS_DIR / f"live-{split}-{pipeline}-retrieval.jsonl"), False


def table(head: list[str], body: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def headline(s: dict[str, Any]) -> str:
    spec = [
        ("Retrieval hit@5", "hit@5", "≥ 0.85", s["n_answerable"]),
        ("Retrieval MRR@5", "mrr@5", "–", s["n_answerable"]),
        ("Answer correctness (LLM judge)", "correct_judge", "≥ 0.8", s["n_answerable"]),
        ("Answer fact match (stemmed must-include)", "fact_match", "–", s["n_answerable"]),
        ("Faithfulness (LLM judge, answered)", "faithful_judge", "≥ 0.9", None),
        ("Identifier grounding (codes/parts in context)", "ids_grounded", "–", None),
        ("Citation page accuracy (any cite on gold page)", "citation_page_acc", "≥ 0.9", None),
        ("Citation bbox IoU (best cite vs gold row)", "citation_bbox_iou", "–", None),
        ("«Not found» precision", "not_found_precision", "≥ 0.85", None),
        ("«Not found» recall (unanswerable refused)", "not_found_recall", "–", None),
        ("False refusal rate (answerable)", "false_refusal_rate", "–", s["n_answerable"]),
    ]
    body = [[name, f2(s.get(k)), tgt, str(n or "")] for name, k, tgt, n in spec]
    body.append(["Answer latency p50 / p95", f"{sec(s.get('latency_p50_ms'))} / "
                 f"{sec(s.get('latency_p95_ms'))}", "–", ""])  # fmt: skip
    return table(["Metric", "Value", "Target", "n"], body)


def ablation(split: str) -> str:
    body = []
    for p in PIPELINES:
        rows, _ = rows_for(split, p)
        if not rows:
            continue
        s = summarize(rows)
        cols = ["hit@5", "mrr@5", "correct_judge", "fact_match", "faithful_judge",
                "citation_page_acc", "not_found_precision", "not_found_recall"]  # fmt: skip
        body.append([f"`{p}`", *[f2(s.get(c)) for c in cols], sec(s.get("latency_p50_ms"))])
    head = ["Pipeline", "hit@5", "MRR@5", "Correct (judge)", "Fact match", "Faithful",
            "Cite page", "NF prec.", "NF recall", "p50 latency"]  # fmt: skip
    return table(head, body)


def ablation_by_category(split: str) -> str:
    """Fact match (hit@5) per category and pipeline: where each stage helps or hurts."""
    data = {p: slice_by(rows_for(split, p)[0], "category") for p in PIPELINES}
    data = {p: v for p, v in data.items() if v}
    cats = sorted({c for v in data.values() for c in v} - {"unanswerable"})
    body = [
        [c, *[f"{f2(v[c].get('fact_match'))} ({f2(v[c]['hit@5'])})" for v in data.values()]]
        for c in cats
    ]
    return table(["category", *[f"`{p}`" for p in data]], body)


def slices(rows: list[dict[str, Any]], key: str) -> str:
    body = []
    for k, s in slice_by(rows, key).items():
        body.append([k, str(s["n"]), f2(s["hit@5"]), f2(s.get("correct_judge")),
                     f2(s.get("fact_match")), f2(s.get("citation_page_acc")),
                     f2(s.get("not_found_recall"))])  # fmt: skip
    head = [key, "n", "hit@5", "Correct (judge)", "Fact match", "Cite page", "NF recall"]
    return table(head, body)


def dev_vs_test() -> str:
    body = []
    for split in ("dev", "test"):
        rows, _ = rows_for(split, DEFAULT)
        if rows:
            s = summarize(rows)
            body.append([split, str(s["n"]), f2(s["hit@5"]), f2(s.get("correct_judge")),
                         f2(s.get("fact_match")), f2(s.get("not_found_precision"))])  # fmt: skip
    return table(["Split", "n", "hit@5", "Correct (judge)", "Fact match", "NF prec."], body)


def voice() -> str:
    p = RUNS_DIR / "voice.json"
    if not p.exists():
        return "_not run_"
    data = json.loads(p.read_text("utf-8"))["summary"]
    body = [
        [lang, str(s["n"]), f2(s["wer_mean"]), f2(s["answer_fact_match"]), sec(s["asr_p50_ms"]),
         sec(s["rag_p50_ms"]), sec(s["tts_p50_ms"]), sec(s["round_trip_p50_ms"]),
         sec(s["round_trip_p95_ms"])]
        for lang, s in data.items()
    ]  # fmt: skip
    head = ["Lang", "n", "WER", "Answer fact match", "ASR p50", "RAG p50", "TTS p50",
            "Round trip p50", "Round trip p95"]  # fmt: skip
    return table(head, body)


def load() -> str:
    p = RUNS_DIR / "load.json"
    if not p.exists():
        return "_not run_"
    body = [
        [str(x["users"]), f"{x['duration_s']} s", str(x["requests"]), str(x["failures"]),
         sec(x["p50_ms"]), sec(x["p95_ms"]), f2(x["rps"]), f2(x["answers_per_min"])]
        for x in json.loads(p.read_text("utf-8"))["levels"]
    ]  # fmt: skip
    head = ["Users", "Run", "Requests", "Failed (>180 s)", "p50", "p95", "req/s",
            "Answers/min"]  # fmt: skip
    return table(head, body)


def generated() -> str:
    test, has_ans = rows_for("test", DEFAULT)
    parts = ["## Headline: test split, `hybrid_rerank_graph` (default pipeline)\n"]
    parts.append(headline(summarize(test)) if test and has_ans else "_not run_")
    parts += ["\n## Ablation (test split)\n", ablation("test")]
    parts += ["\n### Ablation by category: fact match (hit@5)\n", ablation_by_category("test")]
    if test and has_ans:
        parts += [
            "\n## Slices by question category (test, default pipeline)\n",
            slices(test, "category"),
            "\n## Slices by language (test, default pipeline)\n",
            slices(test, "lang"),
        ]
    parts += ["\n## Dev vs test (default pipeline)\n", dev_vs_test()]
    parts += ["\n## Voice round-trip (TTS-generated questions, test split)\n", voice()]
    parts += ["\n## Load test (Locust, POST /api/ask, one RTX 3050 4 GB)\n", load()]
    return "\n".join(parts)


def _has_verdicts(text: str) -> bool:
    rows = [x for x in text.splitlines() if x.startswith("| ") and x[2:3].isdigit()]
    return any(x.rstrip().rsplit("|", 2)[1].strip() for x in rows)


def write_manual_review(force: bool = False) -> None:
    if MANUAL.exists() and not force and _has_verdicts(MANUAL.read_text("utf-8")):
        return  # never overwrite the user's verdicts
    qs = {q["id"]: q for q in load_questions() if q["manual_review"]}
    recs = {r["id"]: r for r in read_jsonl(RUNS_DIR / f"live-test-{DEFAULT}.jsonl")}
    if not set(qs) <= set(recs):
        return
    lines = [
        "# Manual review: 30 test answers (`hybrid_rerank_graph`, live qwen3:1.7b)\n",
        "Fill **Verdict** with `ok` / `partial` / `wrong` (and a note if useful). The LLM-judge "
        "column is the automatic verdict, shown for comparison.\n",
        "| # | id | lang | category | Question | Reference | System answer | Citations "
        "| Judge | Verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def cell(t: str) -> str:
        return t.replace("|", "\\|").replace("\n", "<br>")

    for i, (qid, q) in enumerate(sorted(qs.items()), start=1):
        r = recs.get(qid)
        ans = cell(r["text"]) if r else "_not run_"
        cites = "; ".join(f"{c['doc_id']} p.{c['page']}" for c in r["citations"]) if r else ""
        judge = "" if not r else ("not found" if not r["found"] else
                                  "correct" if r["judge_correct"] else "incorrect")  # fmt: skip
        lines.append(f"| {i} | {qid} | {q['lang']} | {q['category']} | {cell(q['question'])} | "
                     f"{cell(q['answer'])} | {ans} | {cites} | {judge} |  |")  # fmt: skip
    MANUAL.write_text("\n".join(lines) + "\n", "utf-8")


def write_results() -> None:
    block = f"{BEGIN}\n{generated()}\n{END}"
    if RESULTS.exists():
        text = RESULTS.read_text("utf-8")
        if BEGIN in text and END in text:
            pre, rest = text.split(BEGIN, 1)
            text = pre + block + rest.split(END, 1)[1]
        else:
            text = text.rstrip() + "\n\n" + block + "\n"
    else:
        text = f"# TechDocs Copilot: eval results\n\n{block}\n"
    RESULTS.write_text(text, "utf-8")
    write_manual_review()


if __name__ == "__main__":
    write_results()
    print(RESULTS)
