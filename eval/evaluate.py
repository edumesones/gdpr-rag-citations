import sys
from pathlib import Path
import json
import re

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gdpr_rag.rag import build_rag, load_corpus
from gdpr_rag.retriever import Retriever
from gdpr_rag.embedder import Embedder

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# Small ground-truth set: question -> expected article numbers
GROUND_TRUTH = [
    {
        "question": "What is the maximum penalty for a GDPR infringement?",
        "expected_articles": [83],
    },
    {
        "question": "Under what conditions is processing lawful?",
        "expected_articles": [6],
    },
    {
        "question": "What rights does a data subject have regarding their data?",
        "expected_articles": [15, 16, 17, 18, 20, 21],
    },
    {
        "question": "When must a data breach be notified to the supervisory authority?",
        "expected_articles": [33],
    },
    {
        "question": "What are the principles relating to processing of personal data?",
        "expected_articles": [5],
    },
]


def extract_cited_articles(answer_text: str) -> list[int]:
    """Extract article numbers from the LLM answer text."""
    # Match patterns like Article 83, Art. 83, (Article 83: ...)
    matches = re.findall(r"[Aa]rt\.?\s*(?:icle\s*)?(\d+)", answer_text)
    numbers = sorted({int(m) for m in matches})
    return numbers


def citation_recall(cited: list[int], expected: list[int]) -> float:
    if not expected:
        return 1.0
    expected_set = set(expected)
    cited_set = set(cited)
    hits = len(expected_set & cited_set)
    return hits / len(expected_set)


def citation_precision(cited: list[int], expected: list[int]) -> float:
    if not cited:
        return 1.0 if not expected else 0.0
    cited_set = set(cited)
    expected_set = set(expected)
    hits = len(cited_set & expected_set)
    return hits / len(cited_set)


def groundedness(retrieved_chunks: list, answer_text: str) -> float:
    """Rough groundedness: what fraction of retrieved chunks appear in the answer?"""
    if not retrieved_chunks:
        return 0.0
    matched = 0
    for chunk in retrieved_chunks:
        # Heuristic: if a short snippet from the chunk is in the answer, count it
        snippet = chunk["passage"][:60].replace("\n", " ")
        if snippet.lower() in answer_text.lower():
            matched += 1
    return matched / len(retrieved_chunks)


def evaluate() -> dict:
    if not (DATA_DIR / "corpus.json").exists():
        print("Corpus not found. Run scrape.py first.")
        sys.exit(1)
    rag = build_rag(DATA_DIR / "corpus.json")
    results = []
    total_recall = 0.0
    total_precision = 0.0
    total_groundedness = 0.0
    for item in GROUND_TRUTH:
        q = item["question"]
        expected = item["expected_articles"]
        out = rag.answer(q)
        cited = extract_cited_articles(out["answer"])
        rec = citation_recall(cited, expected)
        prec = citation_precision(cited, expected)
        grnd = groundedness(out["citations"], out["answer"])
        total_recall += rec
        total_precision += prec
        total_groundedness += grnd
        results.append(
            {
                "question": q,
                "expected": expected,
                "cited": cited,
                "recall": rec,
                "precision": prec,
                "groundedness": grnd,
                "answer": out["answer"],
            }
        )
    n = len(GROUND_TRUTH)
    summary = {
        "avg_citation_recall": total_recall / n,
        "avg_citation_precision": total_precision / n,
        "avg_groundedness": total_groundedness / n,
        "results": results,
    }
    return summary


def main():
    summary = evaluate()
    print(f"Evaluation over {len(GROUND_TRUTH)} questions")
    print(f"  Avg Citation Recall:    {summary['avg_citation_recall']:.2f}")
    print(f"  Avg Citation Precision: {summary['avg_citation_precision']:.2f}")
    print(f"  Avg Groundedness:       {summary['avg_groundedness']:.2f}")
    out_path = EVAL_DIR / "results.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
