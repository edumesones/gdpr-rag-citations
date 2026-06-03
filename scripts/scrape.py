import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gdpr_rag.scraper import scrape, save_corpus

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Scraping GDPR articles from https://gdpr-info.eu/ ...")
    articles = scrape()
    print(f"Found {len(articles)} articles.")
    corpus_path = DATA_DIR / "corpus.json"
    save_corpus(articles, corpus_path)
    print(f"Saved to {corpus_path}")


if __name__ == "__main__":
    main()
