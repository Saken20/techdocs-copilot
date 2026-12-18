"""Incremental ingest: unchanged files are skipped, changed files re-embed only new chunks."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from techdocs.core.logging import get_logger
from techdocs.core.protocols import LLM, Embedder
from techdocs.core.telemetry import span
from techdocs.graph.extract import extract_llm, extract_rules
from techdocs.index.search import VectorIndex
from techdocs.index.text import find_models, index_text
from techdocs.ingest.pdf import ParseStats, PdfParser
from techdocs.store.db import Store

log = get_logger(__name__)


@dataclass
class DocReport:
    doc_id: str
    status: str  # new | updated | unchanged | removed
    added: int = 0
    removed: int = 0
    kept: int = 0
    relations: int = 0
    seconds: float = 0.0


@dataclass
class IngestReport:
    docs: list[DocReport] = field(default_factory=list)
    stats: ParseStats = field(default_factory=ParseStats)
    seconds: float = 0.0

    def totals(self) -> dict[str, int]:
        out = {"docs": len(self.docs), "added": 0, "removed": 0, "kept": 0, "relations": 0}
        for d in self.docs:
            out["added"] += d.added
            out["removed"] += d.removed
            out["kept"] += d.kept
            out["relations"] += d.relations
            out[d.status] = out.get(d.status, 0) + 1
        return out

    def to_dict(self) -> dict[str, object]:
        return {
            "seconds": round(self.seconds, 1),
            "totals": self.totals(),
            "parse": asdict(self.stats),
            "docs": [asdict(d) for d in self.docs],
        }


def _merge(total: ParseStats, s: ParseStats) -> None:
    for k, v in asdict(s).items():
        setattr(total, k, getattr(total, k) + v)


class Ingestor:
    def __init__(
        self,
        *,
        store: Store,
        vectors: VectorIndex,
        embedder: Embedder,
        parser: PdfParser,
        llm: LLM | None = None,
        manifest_path: Path | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.store = store
        self.vectors = vectors
        self.embedder = embedder
        self.parser = parser
        self.llm = llm
        self.manifest_path = manifest_path
        self.on_change = on_change

    async def ingest_file(
        self, path: Path, doc_id: str | None = None, *, force: bool = False
    ) -> tuple[DocReport, ParseStats]:
        t0 = time.perf_counter()
        doc_id = doc_id or path.stem
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        prev = self.store.doc(doc_id)
        if prev and prev.sha256 == sha and not force:
            kept = len(self.store.chunk_ids(doc_id))
            return DocReport(doc_id, "unchanged", kept=kept), ParseStats()
        with span("ingest.doc", doc_id=doc_id) as sp:
            parsed = await self.parser.parse(path, doc_id)
            old = self.store.chunk_ids(doc_id)
            new = {c.chunk_id: c for c in parsed.chunks}
            added = [c for cid, c in new.items() if cid not in old]
            removed = sorted(old - new.keys())
            if added:
                vecs = await self.embedder.embed([index_text(c) for c in added])
                self.vectors.upsert(added, vecs)
            self.vectors.delete(removed)
            # rows are rewritten (cheap) so moved-but-identical chunks get fresh page/bbox
            self.store.delete_doc_chunks(doc_id)
            self.store.add_chunks(parsed.chunks)
            self.store.upsert_doc(parsed.record)

            ents, rels = extract_rules(parsed.chunks)
            kept_llm = [
                r
                for r in self.store.relations(doc_id=doc_id)
                if r.method == "llm" and r.chunk_id in new and r.chunk_id in old
            ]
            if self.llm is not None:
                e2, r2 = await extract_llm(self.llm, added)
                ents += e2
                rels += r2
            self.store.upsert_entities(ents)
            self.store.replace_relations(doc_id, rels + kept_llm)
            rep = DocReport(
                doc_id,
                "updated" if prev else "new",
                added=len(added),
                removed=len(removed),
                kept=len(new) - len(added),
                relations=len(rels) + len(kept_llm),
                seconds=round(time.perf_counter() - t0, 2),
            )
            sp.set_attribute("techdocs.added", rep.added)
            sp.set_attribute("techdocs.removed", rep.removed)
        if not parsed.record.model:
            self.resolve_models()
        log.info("doc_ingested", **asdict(rep))
        return rep, parsed.stats

    async def ingest_dir(
        self,
        docs_dir: Path,
        *,
        only: list[str] | None = None,
        force: bool = False,
        prune: bool = True,
    ) -> IngestReport:
        t0 = time.perf_counter()
        report = IngestReport()
        files = sorted(docs_dir.glob("*.pdf"))
        if only:
            files = [f for f in files if f.stem in only]
        for f in files:
            rep, stats = await self.ingest_file(f, force=force)
            report.docs.append(rep)
            _merge(report.stats, stats)
            save = getattr(self.parser.cache, "save", None)
            if save:
                save()  # keep VLM results even if a later file fails
        if prune and not only:
            present = {f.stem for f in files}
            for d in self.store.docs():
                if d.doc_id not in present:
                    ids = sorted(self.store.chunk_ids(d.doc_id))
                    self.vectors.delete(ids)
                    self.store.delete_doc(d.doc_id)
                    report.docs.append(DocReport(d.doc_id, "removed", removed=len(ids)))
        self.resolve_models()
        report.seconds = time.perf_counter() - t0
        self.write_manifest()
        if self.on_change:
            self.on_change()
        return report

    def resolve_models(self) -> list[str]:
        """Untitled docs (scans) get the known model their text mentions most."""
        docs = self.store.docs()
        known = sorted({d.model for d in docs if d.model})
        fixed: list[str] = []
        for d in docs:
            if d.model:
                continue
            chunks = self.store.doc_chunks(d.doc_id)
            text = " ".join(c.text for c in chunks)
            # OCR may miss the model name; file names like kl500-bulletin still carry it
            found = find_models(text, known) or find_models(d.doc_id, known)
            if not found:
                continue
            flat = (text + d.doc_id).upper().replace("-", "").replace(" ", "")
            model = max(found, key=lambda m: flat.count(m.replace("-", "")))
            new = [c.model_copy(update={"meta": {**c.meta, "model": model}}) for c in chunks]
            self.store.delete_doc_chunks(d.doc_id)
            self.store.add_chunks(new)
            self.store.upsert_doc(replace(d, model=model))
            self.vectors.set_model(d.doc_id, model)
            ents, rels = extract_rules(new)
            llm_rels = [r for r in self.store.relations(doc_id=d.doc_id) if r.method == "llm"]
            self.store.upsert_entities(ents)
            self.store.replace_relations(d.doc_id, rels + llm_rels)
            fixed.append(d.doc_id)
        if fixed:
            log.info("models_resolved", docs=fixed)
        return fixed

    def write_manifest(self) -> None:
        if self.manifest_path is None:
            return
        data = {
            d.doc_id: {"sha256": d.sha256, "chunks": sorted(self.store.chunk_ids(d.doc_id))}
            for d in self.store.docs()
        }
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(data, indent=1), encoding="utf-8")
