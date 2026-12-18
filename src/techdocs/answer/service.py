"""Answer generation: cited short answers, procedure checklists, honest "not found" (kk/ru/en)."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

from techdocs.core.config import PipelineName, Settings
from techdocs.core.lang import detect_language
from techdocs.core.logging import get_logger
from techdocs.core.protocols import LLM
from techdocs.core.telemetry import span
from techdocs.core.types import (
    Answer,
    BBox,
    Citation,
    Language,
    ProcedureChecklist,
    RetrievedChunk,
    bbox_union,
)
from techdocs.index.text import CODE_RE, overlap
from techdocs.retrieval.retriever import Retrieval, Retriever

log = get_logger(__name__)

NOT_FOUND = {
    Language.RU: "В документации ответ не найден.",
    Language.KK: "Құжаттамада жауап табылмады.",
    Language.EN: "Not found in the documentation.",
}
LANG_NAME = {Language.RU: "Russian", Language.KK: "Kazakh", Language.EN: "English"}
NOT_FOUND_TOKEN = "NOT_FOUND"

_PROCEDURE_Q = re.compile(
    r"процедур|пошагов|чек-?лист|как (выполнить|заменить|провести|устранить|проверить)|"
    r"что делать|step|procedure|checklist|how (do i|to) (fix|perform|replace|check)|"
    r"қалай орындал|рәсім|қадам",
    re.I,
)
_CITE = re.compile(r"\[(\d{1,2})\]")
# small models often paraphrase NOT_FOUND instead of emitting the token
_REFUSAL = re.compile(
    r"нет (информации|данных|сведений)|не содерж|no information|does not (contain|mention)|"
    r"not (mentioned|provided)|ақпарат (жоқ|берілмеген)|мәлімет жоқ|көрсетілмеген",
    re.I,
)

ANSWER_SYSTEM = (
    "You are a copilot for field service engineers. Answer ONLY from the numbered context "
    "fragments. Be brief (1-3 sentences), keep codes, part numbers and values exactly as in "
    "the context, and cite fragments like [1]. Answer in {lang}. If the context does not "
    f"contain the answer, reply exactly {NOT_FOUND_TOKEN}."
)
CHECKLIST_SYSTEM = (
    "You are a copilot for field service engineers. Using ONLY the numbered context, produce "
    "the procedure as a step-by-step checklist in {lang}: keep the original step order, "
    "safety warnings go to 'caution', list tools, and put indices of used fragments into "
    "'citations'. Do not invent steps."
)


def _refused(text: str) -> bool:
    return (
        not text
        or NOT_FOUND_TOKEN in text.upper().replace(" ", "_")
        or bool(_REFUSAL.search(text[:160]))
    )


def context_for(chunks: list[RetrievedChunk], lang: Language) -> list[RetrievedChunk]:
    """Graph summary first, then fragments in the question's language (small models follow
    the language of the first fragments); ru questions drop kk fragments if enough remain."""
    if lang == Language.RU:
        rest = [c for c in chunks if c.chunk.lang != Language.KK]
        chunks = rest if len(rest) >= 2 else chunks
    return sorted(chunks, key=lambda c: (c.source != "graph", c.chunk.lang != lang))


def wants_checklist(question: str) -> bool:
    return bool(_PROCEDURE_Q.search(question))


def format_context(chunks: Sequence[RetrievedChunk], max_chars: int = 1200) -> str:
    parts = []
    for i, r in enumerate(chunks, start=1):
        c = r.chunk
        head = f"[{i}] {c.meta.get('title', c.doc_id)}, стр. {c.page}"
        if c.section and c.section != "graph":
            head += f" — {c.section}"
        parts.append(f"{head}\n{c.text[:max_chars]}")
    return "\n\n".join(parts)


def refine_bbox(r: RetrievedChunk, text: str) -> BBox:
    """Narrow the highlight to the chunk lines that best match the answer/question."""
    lines = r.chunk.meta.get("lines") or []
    if len(lines) < 2:
        return r.chunk.bbox
    scored = [(overlap(t, text), i) for i, (t, _) in enumerate(lines)]
    top = max(s for s, _ in scored)
    if top <= 0:
        return r.chunk.bbox
    picked = [i for s, i in scored if s >= 0.6 * top][:6]
    return bbox_union([tuple(lines[i][1]) for i in picked])


def make_citations(
    r: RetrievedChunk, text: str, chunks: dict[str, RetrievedChunk]
) -> list[Citation]:
    prov = [p for p in r.chunk.meta.get("provenance") or [] if p in chunks]
    if prov:  # graph summary: cite its source rows instead
        return [make_citation(chunks[p], text) for p in prov[:4]]
    return [make_citation(r, text)]


def make_citation(r: RetrievedChunk, text: str) -> Citation:
    c = r.chunk
    return Citation(
        doc_id=c.doc_id,
        page=c.page,
        bbox=refine_bbox(r, text),
        chunk_id=c.chunk_id,
        quote=c.text[:200],
    )


def _checklist_text(cl: ProcedureChecklist) -> str:
    out = [cl.title]
    out += [f"{s.n}. {s.action}" + (f" ⚠ {s.caution}" if s.caution else "") for s in cl.steps]
    if cl.tools:
        out.append("Инструмент / Tools: " + ", ".join(cl.tools))
    return "\n".join(out)


class AnswerService:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLM) -> None:
        self.s = settings
        self.retriever = retriever
        self.llm = llm

    def _not_found(self, q: str, lang: Language, r: Retrieval, t0: float, why: str) -> Answer:
        return Answer(
            question=q,
            lang=lang,
            text=NOT_FOUND[lang],
            found=False,
            pipeline=r.pipeline,
            retrieved=r.chunks,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            trace=[*r.trace, {"step": "not_found", "reason": why}],
        )

    async def answer(
        self,
        question: str,
        *,
        pipeline: PipelineName | None = None,
        lang: Language | None = None,
        short: bool = False,
    ) -> Answer:
        t0 = time.perf_counter()
        lang = lang or detect_language(question)
        with span("answer", lang=lang.value, short=short) as sp:
            unknown = self.retriever.unknown_ids(question)
            if unknown:  # asking about a model/code/part that no document mentions
                r = Retrieval(question, pipeline or self.s.pipeline, [])
                return self._not_found(question, lang, r, t0, f"unknown_ids {unknown}")
            r = await self.retriever.retrieve(question, pipeline)
            if not r.chunks:
                return self._not_found(question, lang, r, t0, "no_chunks")
            if r.best_score is not None and r.best_score < self.s.not_found_threshold:
                return self._not_found(question, lang, r, t0, f"low_score {r.best_score:.3f}")
            ctx_chunks = context_for(r.chunks[: self.s.answer_context_chunks], lang)
            by_id = {x.chunk.chunk_id: x for x in self.retriever_chunks(r)}
            context = format_context(ctx_chunks)
            user = f"Контекст:\n{context}\n\nВопрос: {question}"
            checklist: ProcedureChecklist | None = None
            if wants_checklist(question) and not short:
                try:
                    checklist, _ = await self.llm.chat_structured(
                        [
                            {
                                "role": "system",
                                "content": CHECKLIST_SYSTEM.format(lang=LANG_NAME[lang]),
                            },
                            {"role": "user", "content": user},
                        ],
                        ProcedureChecklist,
                        tag="checklist",
                    )
                except Exception as e:  # fall back to a plain cited answer
                    log.warning("checklist_failed", error=str(e)[:200])
            if checklist is not None:
                text = _checklist_text(checklist)
                idx = [i for i in checklist.citations if 1 <= i <= len(ctx_chunks)] or [1]
            else:
                sys = ANSWER_SYSTEM.format(lang=LANG_NAME[lang])
                if short:
                    sys += " This answer will be spoken aloud: one short sentence, no brackets."
                msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
                text = (await self.llm.chat(msgs, tag="answer")).content.strip()
                if not _refused(text) and detect_language(text, default=lang) != lang:
                    # context in another language drags small models along; ask once more
                    msgs.append({"role": "assistant", "content": text})
                    msgs.append({"role": "user", "content": f"Rewrite in {LANG_NAME[lang]}."})
                    text = (await self.llm.chat(msgs, tag="answer_lang")).content.strip()
                if _refused(text):
                    return self._not_found(question, lang, r, t0, "llm_not_found")
                idx = [int(m) for m in _CITE.findall(text) if 1 <= int(m) <= len(ctx_chunks)]
                idx = idx or [self._best_support(text, ctx_chunks)]
                if short:
                    text = _CITE.sub("", text).strip()
            focus = f"{question} {text}"
            cites: list[Citation] = []
            for i in dict.fromkeys(idx):
                for cit in make_citations(ctx_chunks[i - 1], focus, by_id):
                    if all(c.chunk_id != cit.chunk_id for c in cites):
                        cites.append(cit)
            sp.set_attribute("techdocs.citations", len(cites))
        return Answer(
            question=question,
            lang=lang,
            text=text,
            found=True,
            citations=cites,
            checklist=checklist,
            pipeline=r.pipeline,
            retrieved=r.chunks,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            trace=r.trace,
        )

    def retriever_chunks(self, r: Retrieval) -> list[RetrievedChunk]:
        """Retrieved chunks plus graph provenance rows (for citing graph summaries)."""
        out = list(r.chunks)
        if r.graph:
            out += [
                RetrievedChunk(chunk=self.retriever.chunks[c], score=0.0, source="graph")
                for c in r.graph.chunk_ids
                if c in self.retriever.chunks
            ]
        return out

    @staticmethod
    def _best_support(text: str, chunks: Sequence[RetrievedChunk]) -> int:
        codes = set(CODE_RE.findall(text))
        best, best_i = -1.0, 1
        for i, r in enumerate(chunks, start=1):
            s = overlap(text, r.chunk.text) + (
                1.0 if codes & set(CODE_RE.findall(r.chunk.text)) else 0
            )
            if s > best:
                best, best_i = s, i
        return best_i
