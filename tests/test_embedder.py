import numpy as np
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gdpr_rag.embedder import Embedder


def test_embedder_embed():
    with patch("gdpr_rag.embedder.TextEmbedding") as MockTE:
        mock_model = MagicMock()
        mock_model.embed.return_value = iter([
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            np.array([0.4, 0.5, 0.6], dtype=np.float32),
        ])
        MockTE.return_value = mock_model
        emb = Embedder()
        vecs = emb.embed(["hello", "world"])
        assert vecs.shape == (2, 3)
        np.testing.assert_allclose(vecs[0], [0.1, 0.2, 0.3])


def test_embedder_embed_query():
    with patch("gdpr_rag.embedder.TextEmbedding") as MockTE:
        mock_model = MagicMock()
        mock_model.embed.return_value = iter([
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
        ])
        MockTE.return_value = mock_model
        emb = Embedder()
        vec = emb.embed_query("hello")
        assert vec.shape == (3,)
        np.testing.assert_allclose(vec, [0.1, 0.2, 0.3])
