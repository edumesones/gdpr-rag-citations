import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gdpr_rag.rag import build_rag

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CORPUS_PATH = DATA_DIR / "corpus.json"


def main():
    if not CORPUS_PATH.exists():
        print(f"Corpus not found at {CORPUS_PATH}. Run scripts/scrape.py first.")
        sys.exit(1)
    print("Loading RAG...")
    rag = build_rag(CORPUS_PATH)
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = input("Question: ")
    result = rag.answer(question)
    print("\n--- Answer ---\n")
    print(result["answer"])
    print("\n--- Citations ---\n")
    for c in result["citations"]:
        print(f"Article {c['article_number']} — {c['article_title']} (score={c['score']:.3f})")
        print(f'  "{c["passage"][:200]}..."')


if __name__ == "__main__":
    main()
