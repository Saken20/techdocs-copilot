"""LLM-as-judge for correctness + faithfulness, with a deterministic offline stand-in."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from techdocs.core.protocols import LLM

JUDGE_SYSTEM = (
    "You grade answers of a technical-documentation assistant for service engineers. "
    "Return two booleans.\n"
    "correct: true if the ANSWER conveys the same key facts as the REFERENCE (error meaning, "
    "codes, part numbers, values, steps). Wording and language (ru/kk/en) may differ. "
    "False if a key fact is missing, wrong, or the answer is about something else. "
    "Every KEY FACT (or its translation) must be present for correct=true.\n"
    "faithful: true if every factual claim in the ANSWER is stated in the CONTEXT. "
    "False if the ANSWER adds codes, numbers, parts or steps that are not in the CONTEXT.\n"
    "Be strict and brief."
)


class Verdict(BaseModel):
    correct: bool
    faithful: bool
    reason: str = ""


class Judge(Protocol):
    async def grade(
        self,
        question: str,
        reference: str | None,
        answer: str,
        context: str,
        key_facts: list[str] | None = None,
    ) -> Verdict: ...


class LLMJudge:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    async def grade(
        self,
        question: str,
        reference: str | None,
        answer: str,
        context: str,
        key_facts: list[str] | None = None,
    ) -> Verdict:
        facts = "; ".join(key_facts or []) or "-"
        ref = reference or "(the documentation has no answer; any factual answer is incorrect)"
        user = (
            f"QUESTION: {question}\n\nREFERENCE: {ref}\nKEY FACTS: {facts}\n\n"
            f"CONTEXT:\n{context[:5000]}\n\nANSWER: {answer}"
        )
        v, _ = await self.llm.chat_structured(
            [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
            Verdict,
            tag="judge",
            max_tokens=200,
        )
        return v


class HeuristicJudge:
    """Offline judge: correct = all required facts present, faithful = ids grounded.

    Set by evals.run from precomputed signals, so CI exercises the plumbing without a model.
    """

    def __init__(self) -> None:
        self.signals: tuple[bool, bool] = (False, False)

    async def grade(
        self,
        question: str,
        reference: str | None,
        answer: str,
        context: str,
        key_facts: list[str] | None = None,
    ) -> Verdict:
        c, f = self.signals
        return Verdict(correct=c, faithful=f, reason="heuristic")
