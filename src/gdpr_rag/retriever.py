import numpy as np
from typing import List, Dict, Tuple
from .embedder import Embedder

CHUNK_SIZE = 512
CHUNK_OVERLAP = 128
TOP_K = 5


def chunk_text(text: str, title: str, article_number: int, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """Split article text into overlapping chunks, keeping citation metadata."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_text_str = " ".join(chunk_words)
        chunks.append({
            "text": chunk_text_str,
            "article_number": article_number,
            "article_title": title,
            "start_word": start,
            "end_word": end,
        })
        start += chunk_size - overlap
        if end == len(words):
            break
    return chunks


class Retriever:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: List[Dict] = []
        self.vectors: np.ndarray = np.array([])

    def build(self, articles: List[Dict]) -> None:
        all_chunks = []
        for art in articles:
            chunks = chunk_text(art["body"], art["title"], art["number"])
            all_chunks.extend(chunks)
        self.chunks = all_chunks
        texts = [c["text"] for c in all_chunks]
        if texts:
            self.vectors = self.embedder.embed(texts)
        else:
            self.vectors = np.array([])

    def search(self, query: str, top_k: int = TOP_K) -> List[Dict]:
        if self.vectors.size == 0:
            return []
        q_vec = self.embedder.embed_query(query)
        # Cosine similarity = dot product on normalized vectors
        q_norm = q_vec / (np.linalg.norm(q_vec) + 1e-8)
        v_norm = self.vectors / (np.linalg.norm(self.vectors, axis=1, keepdims=True) + 1e-8)
        scores = np.dot(v_norm, q_norm)
        top_idx = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_idx:
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(scores[idx])
            results.append(chunk)
        return results
