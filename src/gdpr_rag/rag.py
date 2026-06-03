import json
from pathlib import Path
from typing import List, Dict, Tuple
from .retriever import Retriever
from .embedder import Embedder
from .llm import LLMClient

SYSTEM_PROMPT = """You are a legal assistant specialized in the GDPR. Answer the user's question using ONLY the provided context.
For each claim you make, cite the article number and the relevant passage in parentheses.
Format citations as: (Article N: "exact passage").
If the context does not contain the answer, say so."""


def format_context(chunks: List[Dict]) -> str:
    lines = []
    for c in chunks:
        lines.append(f"Article {c['article_number']} — {c['article_title']}")
        lines.append(f'"{c["text"]}"')
        lines.append("")
    return "\n".join(lines)


class RAG:
    def __init__(self, retriever: Retriever, llm: LLMClient):
        self.retriever = retriever
        self.llm = llm

    def answer(self, question: str, top_k: int = 5) -> Dict:
        chunks = self.retriever.search(question, top_k=top_k)
        context = format_context(chunks)
        prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        answer = self.llm.ask(SYSTEM_PROMPT, prompt)
        return {
            "answer": answer,
            "citations": [
                {
                    "article_number": c["article_number"],
                    "article_title": c["article_title"],
                    "passage": c["text"],
                    "score": c["score"],
                }
                for c in chunks
            ],
        }


def load_corpus(path: Path) -> List[Dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_rag(corpus_path: Path) -> RAG:
    articles = load_corpus(corpus_path)
    embedder = Embedder()
    retriever = Retriever(embedder)
    retriever.build(articles)
    llm = LLMClient()
    return RAG(retriever, llm)
