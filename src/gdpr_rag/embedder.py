import numpy as np
from fastembed import TextEmbedding
from typing import List

MODEL_NAME = "BAAI/bge-small-en-v1.5"


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model = TextEmbedding(model_name=model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        embeddings = list(self.model.embed(texts))
        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
