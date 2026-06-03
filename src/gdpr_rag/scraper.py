from scrapling.fetchers import Fetcher
from bs4 import BeautifulSoup
import json
import re
from pathlib import Path
from typing import List, Dict

URL = "https://gdpr-info.eu/"
ARTICLE_URL_TEMPLATE = "https://gdpr-info.eu/art-{num}-gdpr/"


def fetch_page(url: str) -> str:
    fetcher = Fetcher()
    page = fetcher.get(url)
    return str(page.html_content)


def parse_article_page(html: str, url: str) -> Dict | None:
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    if not h1:
        return None
    text = h1.get_text(strip=True)
    match = re.match(r"Art\.\s*(\d+)\s*GDPR(.*)", text, re.IGNORECASE)
    if not match:
        return None
    art_num = int(match.group(1))
    art_title = match.group(2).strip()
    entry = soup.find(class_="entry-content")
    if not entry:
        return None
    body = entry.get_text(separator="\n", strip=True)
    if not body:
        return None
    return {
        "number": art_num,
        "title": art_title,
        "body": body,
        "url": url,
    }


def parse_index(html: str) -> List[Dict]:
    """Legacy parser for static index pages (kept for tests)."""
    soup = BeautifulSoup(html, "html.parser")
    articles = []
    for section in soup.find_all("section"):
        header = section.find(re.compile(r"^h[1-6]$"))
        if not header:
            continue
        text = header.get_text(strip=True)
        match = re.match(r"Article\s+(\d+)[.—:\s]*(.+)", text, re.IGNORECASE)
        if not match:
            match = re.match(r"Art\.?\s*(\d+)[.—:\s]*(.+)", text, re.IGNORECASE)
        if not match:
            continue
        art_num = int(match.group(1))
        art_title = match.group(2).strip()
        paragraphs = [p.get_text(strip=True) for p in section.find_all("p") if p.get_text(strip=True)]
        body = "\n\n".join(paragraphs)
        if not body:
            continue
        articles.append({
            "number": art_num,
            "title": art_title,
            "body": body,
            "url": URL,
        })
    articles.sort(key=lambda a: a["number"])
    return articles


def scrape() -> List[Dict]:
    articles: List[Dict] = []
    for num in range(1, 100):
        url = ARTICLE_URL_TEMPLATE.format(num=num)
        try:
            html = fetch_page(url)
        except Exception:
            continue
        article = parse_article_page(html, url)
        if article:
            articles.append(article)
    articles.sort(key=lambda a: a["number"])
    return articles


def save_corpus(articles: List[Dict], path: Path) -> None:
    path.write_text(json.dumps(articles, ensure_ascii=False, indent=2), encoding="utf-8")
