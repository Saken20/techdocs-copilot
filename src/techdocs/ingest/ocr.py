"""OCR engines: RapidOCR with its bundled ONNX models only (downloads are blocked) and a fake."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from techdocs.core.errors import ModelUnavailableError
from techdocs.core.protocols import OCRLine

_BUNDLED_DET = "PP-OCRv6_det_small.onnx"
_BUNDLED_REC = "PP-OCRv6_rec_small.onnx"


def _block_downloads() -> None:
    from rapidocr.utils import download_file

    def _refuse(*_: Any, **__: Any) -> None:
        raise ModelUnavailableError("rapidocr tried to download a model; only bundled ones allowed")

    download_file.DownloadFile.run = staticmethod(_refuse)  # type: ignore[method-assign]


class RapidOCREngine:
    """Line detection (language-agnostic) + optional recognition.

    The bundled PP-OCRv6 recogniser has no Cyrillic, so for ru/kk scans the ingest uses
    ``detect_only`` boxes and lets the VLM read each block (see README).
    """

    def __init__(self, *, detect_only: bool = True) -> None:
        self.detect_only = detect_only
        self._engine: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._engine is None:
                try:
                    import rapidocr
                    from rapidocr import RapidOCR
                except ImportError as e:  # pragma: no cover
                    raise ModelUnavailableError("pip install -e .[ocr]") from e
                _block_downloads()
                models = Path(rapidocr.__file__).parent / "models"
                self._engine = RapidOCR(
                    params={
                        "Global.use_cls": False,
                        "Global.log_level": "warning",
                        "Det.model_path": str(models / _BUNDLED_DET),
                        "Rec.model_path": str(models / _BUNDLED_REC),
                    }
                )
        return self._engine

    def recognize(self, image_png: bytes) -> list[OCRLine]:
        eng = self._load()
        res = eng(image_png, use_cls=False, use_rec=not self.detect_only)
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            return []
        txts = getattr(res, "txts", None) or [""] * len(boxes)
        scores = getattr(res, "scores", None) or [1.0] * len(boxes)
        out: list[OCRLine] = []
        for box, txt, sc in zip(boxes, txts, scores, strict=False):
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            out.append(
                OCRLine(
                    text=str(txt), bbox=(min(xs), min(ys), max(xs), max(ys)), confidence=float(sc)
                )
            )
        return out


class FakeOCR:
    """Returns preset lines (pixel boxes); used by tests and offline runs."""

    def __init__(self, lines: list[OCRLine] | None = None) -> None:
        self.lines = lines or []
        self.calls = 0

    def recognize(self, image_png: bytes) -> list[OCRLine]:
        self.calls += 1
        return list(self.lines)
