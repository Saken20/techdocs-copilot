"""Generate the synthetic, seeded TechDocs corpus (CC0).

Usage: python data/generate.py [--out data]

Writes docs/*.pdf + docs/*.gt.json (fact boxes, verified with PyMuPDF), docs_v2/ (one
revised document), corpus.json, catalog.json (ground-truth graph, evals only) and
questions.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))

import synth_docs as sd
from synth_questions import build_questions
from synth_render import Fact, register_fonts
from synth_spec import SEED, Model, build_models

SCAN_DPI = 150


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def verify(pdf: bytes, facts: list[Fact]) -> None:
    """Every fact anchor must be extractable from its bbox on its page."""
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        for f in facts:
            page = doc[f.page - 1]
            got = _norm(page.get_textbox(pymupdf.Rect(f.bbox)))
            if _norm(f.anchor) not in got:
                raise AssertionError(f"{f.fact_id}: anchor {f.anchor!r} not in bbox text {got!r}")


def rasterize(pdf: bytes, seed: int) -> bytes:
    """Image-only copy of a PDF (simulated scan); page size kept so fact boxes still hold."""
    rng = random.Random(seed)
    out = pymupdf.open()
    with pymupdf.open(stream=pdf, filetype="pdf") as src:
        for page in src:
            pix = page.get_pixmap(dpi=SCAN_DPI, colorspace=pymupdf.csGRAY)
            img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            img = img.filter(ImageFilter.GaussianBlur(0.6))
            px = img.load()
            assert px is not None
            for _ in range(img.width * img.height // 400):  # speckle noise
                x, y = rng.randrange(img.width), rng.randrange(img.height)
                px[x, y] = rng.choice((0, 90, 200))
            img = img.point(lambda v: int(v * 0.92 + 12))  # yellowed paper, lower contrast
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=70)
            new = out.new_page(width=page.rect.width, height=page.rect.height)
            new.insert_image(new.rect, stream=buf.getvalue())
    out.set_metadata({})
    data = out.tobytes(garbage=3, deflate=True, no_new_id=True)
    out.close()
    return data


def _write_doc(
    out_dir: Path,
    doc_id: str,
    pdf: bytes,
    facts: list[Fact],
    info: dict[str, Any],
    *,
    model: str,
    title: str,
    scanned: bool,
) -> dict[str, Any]:
    verify(pdf, facts)
    if scanned:
        pdf = rasterize(pdf, seed=int(hashlib.sha256(doc_id.encode()).hexdigest()[:8], 16))
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        pages = d.page_count
        if scanned:
            assert all(not p.get_text().strip() for p in d), doc_id
    (out_dir / f"{doc_id}.pdf").write_bytes(pdf)
    meta = {
        "doc_id": doc_id,
        "file": f"{doc_id}.pdf",
        "title": title,
        "model": model,
        "lang": info["lang"],
        "kind": info["kind"],
        "scanned": scanned,
        "has_schematic": info["kind"] == "schematic",
        "pages": pages,
        "sha256": hashlib.sha256(pdf).hexdigest(),
    }
    sidecar = {
        **meta,
        "coords": "pymupdf top-left points, page 1-based",
        "facts": [f.to_json() for f in facts],
    }
    (out_dir / f"{doc_id}.gt.json").write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return meta


def _title(pdf: bytes) -> str:
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        return str(d.metadata.get("title") or "")


def build_corpus(out: Path) -> tuple[list[Model], list[dict[str, Any]], dict[str, Fact]]:
    register_fonts()
    docs_dir = out / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    for old in docs_dir.glob("*"):
        old.unlink()
    models = build_models(SEED)
    builders: list[tuple[str, Callable[[Model], sd.Built], bool]] = [
        ("manual", sd.manual, False),
        ("errors", sd.errors, False),
        ("parts", sd.parts, False),
        ("procedures", sd.procedures, False),
        ("guide-kk", lambda m: sd.guide(m, "kk"), False),
        ("guide-en", lambda m: sd.guide(m, "en"), False),
        ("sch-electrical", sd.schematic_electrical, False),
        ("sch-sensors", sd.schematic_sensors, False),
        ("sch-assembly", sd.schematic_assembly, False),
        ("bulletin", sd.bulletin, True),
    ]
    manifest: list[dict[str, Any]] = []
    facts: dict[str, Fact] = {}
    for m in models:
        for _name, fn, scanned in builders:
            pdf, fs, info = fn(m)
            doc_id = fs[0].doc_id if fs else f"{m.slug}-{_name}"
            manifest.append(
                _write_doc(
                    docs_dir, doc_id, pdf, fs, info, model=m.mid, title=_title(pdf), scanned=scanned
                )
            )
            facts.update({f.fact_id: f for f in fs})
    for doc_id, (mid, _t, _f) in sd.FORM_FIELDS.items():
        pdf, fs, info = sd.form_scan(doc_id)
        manifest.append(
            _write_doc(docs_dir, doc_id, pdf, fs, info, model=mid, title=_title(pdf), scanned=True)
        )
        facts.update({f.fact_id: f for f in fs})

    # v2 revision of one document for the incremental reindex demo/test
    v2_dir = out / "docs_v2"
    v2_dir.mkdir(exist_ok=True)
    lf = models[0]
    pdf, fs, info = sd.errors(lf, v2=True)
    meta = _write_doc(
        v2_dir, f"{lf.slug}-errors", pdf, fs, info, model=lf.mid, title=_title(pdf), scanned=False
    )
    v1 = {f.fact_id: f.text for f in facts.values() if f.doc_id == meta["doc_id"]}
    v2 = {f.fact_id: f.text for f in fs}
    changes = {
        "doc_id": meta["doc_id"],
        "changed": sorted(k for k in v1 if k in v2 and v1[k] != v2[k]),
        "added": sorted(k for k in v2 if k not in v1),
        "removed": sorted(k for k in v1 if k not in v2),
        "unchanged_pages": [2],
    }
    (v2_dir / "CHANGES.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return models, manifest, facts


def catalog(models: list[Model]) -> dict[str, Any]:
    """Ground-truth graph for graph-extraction evals (never read by the runtime)."""
    return {
        "models": [
            {
                "model": m.mid,
                "kind": m.kind.ru,
                "assemblies": [
                    {
                        "id": a.aid,
                        "name": a.name.ru,
                        "parts": [{"pn": p.pn, "name": p.name.ru} for p in a.parts],
                    }
                    for a in m.assemblies
                ],
                "error_codes": [
                    {
                        "code": e.code,
                        "assembly": e.assembly,
                        "part": e.part,
                        "procedure": e.procedure,
                        "fault": e.fault.ru,
                    }
                    for e in m.codes
                ],
                "procedures": [
                    {"id": p.pid, "name": p.name.ru, "assembly": p.assembly, "steps": len(p.steps)}
                    for p in m.procedures
                ],
            }
            for m in models
        ]
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args(argv)
    out: Path = args.out
    models, manifest, facts = build_corpus(out)
    (out / "corpus.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out / "catalog.json").write_text(
        json.dumps(catalog(models), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    questions = build_questions(models, facts, seed=SEED)
    with (out / "questions.jsonl").open("w", encoding="utf-8") as fh:
        for q in questions:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    scans = sum(d["scanned"] for d in manifest)
    schem = sum(d["has_schematic"] for d in manifest)
    print(
        f"docs={len(manifest)} scans={scans} schematics={schem} facts={len(facts)} "
        f"questions={len(questions)} unanswerable={sum(not q['answerable'] for q in questions)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
