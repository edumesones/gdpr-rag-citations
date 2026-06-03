import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gdpr_rag.rag import build_rag, load_corpus
from gdpr_rag.embedder import Embedder
from gdpr_rag.retriever import Retriever
import json

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CORPUS_PATH = DATA_DIR / "corpus.json"
INDEX_PATH = DATA_DIR / "index.json"


def main():
    if not CORPUS_PATH.exists():
        print(f"Corpus not found at {CORPUS_PATH}. Run scripts/scrape.py first.")
        sys.exit(1)
    print("Building index...")
    articles = load_corpus(CORPUS_PATH)
    embedder = Embedder()
    retriever = Retriever(embedder)
    retriever.build(articles)
    # Save simple JSON index for later reuse
    index = {
        "chunks": retriever.chunks,
        "vectors_shape": list(retriever.vectors.shape) if retriever.vectors.size > 0 else [0, 0],
    }
    # Save vectors as numpy file for fast load
    vectors_path = DATA_DIR / "vectors.npy"
    if retriever.vectors.size > 0:
        import numpy as np
        np.save(vectors_path, retriever.vectors)
        index["vectors_file"] = str(vectors_path.relative_to(DATA_DIR))
    INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Index saved to {INDEX_PATH} and {vectors_path}")


if __name__ == "__main__":
    main()
