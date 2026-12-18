"""Cross-encoder reranker (bge-reranker-v2-m3, loaded lazily) and an offline fake."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from techdocs.core.config import Settings
from techdocs.core.errors import ModelUnavailableError
from techdocs.core.logging import get_logger
from techdocs.index.text import overlap

log = get_logger(__name__)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


def local_model_path(settings: Settings, repo_id: str) -> str:
    """models/<name> when present (approved offline copy), else the hub id."""
    p = Path(settings.models_dir) / repo_id.split("/")[-1]
    return p.as_posix() if p.exists() else repo_id


class CrossEncoderReranker:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as e:  # pragma: no cover
                    raise ModelUnavailableError("pip install -e .[rerank]") from e
                path = local_model_path(self.settings, self.settings.reranker_model)
                device = resolve_device(self.settings.reranker_device)
                kw: dict[str, Any] = {"device": device, "max_length": 512}
                if device == "cuda":
                    kw["model_kwargs"] = {"torch_dtype": "float16"}
                self._model = CrossEncoder(path, **kw)
                log.info("reranker_loaded", path=path, device=device)
        return self._model

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        model = self._load()
        raw = model.predict([(query, p) for p in passages], batch_size=8, convert_to_numpy=True)
        # bge-reranker emits logits; sigmoid maps them to a [0, 1] relevance
        return [1.0 / (1.0 + math.exp(-float(x))) for x in raw]


class FakeReranker:
    """Query-token coverage; deterministic and good enough for offline tests."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [overlap(query, p) for p in passages]
