from __future__ import annotations

import hashlib
import importlib
import logging
import math
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

logger = logging.getLogger(__name__)


class SearchEngine:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 8,
        max_seq_length: int = 256,
        fallback_dimensions: int = 384,
    ) -> None:
        self.batch_size = batch_size
        self.fallback_dimensions = fallback_dimensions
        self.backend_name = "lexical-fallback"
        self.model: Any | None = None

        requested_backend = os.getenv("ATELIER_SEARCH_BACKEND", "auto").strip().lower()
        if requested_backend == "lexical":
            return

        model = self._load_semantic_model(model_name, max_seq_length)
        if model is None:
            logger.warning(
                "Semantic search backend is unavailable; using lexical fallback search for '%s'.",
                model_name,
            )
            return

        self.model = model
        self.backend_name = f"semantic:{model_name}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        cleaned_texts = [self._normalize_text(text) or "" for text in texts]
        if not cleaned_texts:
            return []

        if self.model is None:
            return [self._fallback_embedding(text) for text in cleaned_texts]

        embeddings = self.model.encode(
            cleaned_texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    @staticmethod
    def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
        if not left or not right or len(left) != len(right):
            return 0.0

        numerator = sum(lhs * rhs for lhs, rhs in zip(left, right))
        left_norm = sum(value * value for value in left) ** 0.5
        right_norm = sum(value * value for value in right) ** 0.5
        if not left_norm or not right_norm:
            return 0.0

        return numerator / (left_norm * right_norm)

    @staticmethod
    def _normalize_text(text: str | None) -> str:
        return " ".join((text or "").split())

    def _fallback_embedding(self, text: str) -> list[float]:
        vector = [0.0] * self.fallback_dimensions
        tokens = self._tokenize(text)
        if not tokens:
            return vector

        for token, count in Counter(tokens).items():
            bucket = self._hash_token(token) % self.fallback_dimensions
            vector[bucket] += float(count)

        norm = math.sqrt(sum(value * value for value in vector))
        if not norm:
            return vector

        return [value / norm for value in vector]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    @staticmethod
    def _hash_token(token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big")

    @staticmethod
    def _load_semantic_model(model_name: str, max_seq_length: int) -> Any | None:
        if not SearchEngine._semantic_backend_available():
            return None

        try:
            sentence_transformers = importlib.import_module("sentence_transformers")
            torch = importlib.import_module("torch")
        except ImportError:
            return None

        torch.set_num_threads(1)
        if hasattr(torch, "set_num_interop_threads"):
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        try:
            model = sentence_transformers.SentenceTransformer(model_name, device="cpu")
        except Exception as exc:  # pragma: no cover - depends on external model availability.
            logger.warning(
                "Could not initialize sentence-transformers model '%s'.",
                model_name,
                exc_info=exc,
            )
            return None

        model.max_seq_length = max_seq_length
        return model

    @staticmethod
    def _semantic_backend_available() -> bool:
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import importlib;"
                    "importlib.import_module('sentence_transformers');"
                    "importlib.import_module('torch')"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        if probe.returncode == 0:
            return True

        if probe.stderr:
            logger.warning("Semantic backend probe failed: %s", probe.stderr.strip())
        elif probe.stdout:
            logger.warning("Semantic backend probe failed: %s", probe.stdout.strip())
        else:
            logger.warning(
                "Semantic backend probe failed with return code %s.",
                probe.returncode,
            )
        return False
