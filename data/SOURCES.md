# Data sources and licence

All documents in `data/docs/` and `data/docs_v2/` are **synthetic**, produced by
`python data/generate.py` (seed `20261218`, reportlab + PyMuPDF). Equipment models
(LF-1000, ES-30, KV-220, KL-500), part numbers, error codes, companies, serial numbers and
dates are invented. No real manuals, customer data or third-party content are included.

Licence: **CC0 1.0** (public domain dedication) for the generated PDFs, sidecars and
`questions.jsonl`.

| Set | Count | Notes |
|---|---|---|
| PDFs | 42 | ru 33, kk 5, en 4 (per `corpus.json`); 1-2 pages each |
| Scans | 6 | image-only pages (150 dpi, blur + speckle noise), no text layer |
| Schematics | 12 | vector drawings with labelled components + legend tables |
| Revised doc | 1 | `docs_v2/lf1000-errors.pdf` (1 row changed, 1 added; page 2 identical) |
| Questions | 281 | 245 answerable + 36 unanswerable; dev 101 / test 180 by template |

Ground truth: each `docs/<doc_id>.gt.json` lists facts with `page` (1-based) and `bbox`
(PyMuPDF top-left points). The generator asserts that each fact's anchor text is extracted
from its bbox (`page.get_textbox`) before rasterising scans, so scan boxes come from the
identical vector layout. `catalog.json` is the ground-truth equipment graph, for evals only.

Fonts: the PDFs embed a system TTF (DejaVu Sans on Linux, Arial on Windows; override with
`TECHDOCS_FONT`). Regenerating on another OS gives the same questions and facts but
slightly different boxes, so evals always read boxes from the committed sidecars.
