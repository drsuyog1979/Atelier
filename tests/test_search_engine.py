from __future__ import annotations

import os
import unittest
from unittest import mock

from app.search_engine import SearchEngine


class SearchEngineFallbackTests(unittest.TestCase):
    def test_uses_lexical_fallback_when_sentence_transformers_is_unavailable(self) -> None:
        with mock.patch.dict(os.environ, {"ATELIER_SEARCH_BACKEND": "lexical"}):
            engine = SearchEngine(fallback_dimensions=32)

        self.assertEqual(engine.backend_name, "lexical-fallback")
        self.assertIsNone(engine.model)

    def test_fallback_embeddings_are_normalized_and_rank_related_text_higher(self) -> None:
        with mock.patch.dict(os.environ, {"ATELIER_SEARCH_BACKEND": "lexical"}):
            engine = SearchEngine(fallback_dimensions=64)

        query = engine.embed_query("deep work focus")
        related = engine.embed_query("focus and deep work")
        unrelated = engine.embed_query("banana orchard weather")

        self.assertEqual(len(query), 64)
        self.assertAlmostEqual(engine.cosine_similarity(query, query), 1.0, places=6)
        self.assertGreater(
            engine.cosine_similarity(query, related),
            engine.cosine_similarity(query, unrelated),
        )


if __name__ == "__main__":
    unittest.main()
