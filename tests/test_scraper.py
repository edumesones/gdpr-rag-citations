import json
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gdpr_rag.scraper import parse_index, save_corpus, fetch_page


def test_fetch_page():
    with patch("gdpr_rag.scraper.Fetcher") as MockFetcher:
        mock_fetcher = MagicMock()
        mock_fetcher.get.return_value.html_content = "<html><body>Hello</body></html>"
        MockFetcher.return_value = mock_fetcher
        html = fetch_page("https://example.com")
        assert "Hello" in html


def test_parse_index():
    html = """
    <html>
      <section>
        <h2>Article 5 — Principles relating to processing</h2>
        <p>Personal data shall be processed lawfully, fairly and transparently.</p>
        <p>Collected for specified, explicit and legitimate purposes.</p>
      </section>
      <section>
        <h2>Article 6 — Lawfulness of processing</h2>
        <p>Processing shall be lawful only if at least one of the following applies.</p>
      </section>
    </html>
    """
    articles = parse_index(html)
    assert len(articles) == 2
    assert articles[0]["number"] == 5
    assert articles[0]["title"] == "Principles relating to processing"
    assert "lawfully" in articles[0]["body"]
    assert articles[1]["number"] == 6


def test_save_corpus(tmp_path):
    articles = [{"number": 1, "title": "T", "body": "B"}]
    path = tmp_path / "corpus.json"
    save_corpus(articles, path)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == articles
