# 📚 GDPR RAG with Citations

Retrieval-augmented Q&A over the **General Data Protection Regulation**. Every
answer is grounded in the actual GDPR articles and returns **inline citations**
(article number + source passage), plus an **evaluation harness** that measures
citation quality and groundedness with real numbers.

```
gdpr-info.eu ──(Scrapling + BeautifulSoup)──► data/corpus.json  (99 articles)
                                                   │
                            chunk ─► fastembed (local embeddings) ─► cosine retriever
                                                   │
                       question ─► retrieve top-k ─► LLM answer w/ citations
                                                   │
                           eval: citation recall / precision / groundedness
```

## Why this design

- **Citations are first-class.** The retriever returns the article number + the
  exact passage, and the prompt forces the model to cite as `(Article N: "…")`.
  A legal RAG that can't show its sources is useless.
- **Local embeddings (fastembed, ONNX, CPU).** No per-query embedding cost,
  reproducible, and easy to explain.
- **Provider-agnostic LLM** (OpenAI SDK): OpenRouter by default, Gemini
  fallback, both via env vars.
- **An eval harness, not vibes.** `eval/evaluate.py` scores a labelled question
  set so quality is measured, not asserted.

## Results (evaluation)

5 labelled questions, each with the GDPR article(s) that should be cited
(`eval/results.json`), scored with the free model
`nvidia/nemotron-3-super-120b-a12b:free`:

| metric | value |
|---|---|
| Citation recall | **0.70** |
| Citation precision | **0.575** |
| Groundedness | **0.20** |

**What didn't work / honest limitations:**
- **Groundedness is low (0.20) — but the metric is the problem, not the system.**
  It checks whether a 60-char verbatim slice of the cited passage appears in the
  answer; the model paraphrases, so verbatim overlap is rare. A proper fix is an
  LLM-as-judge groundedness check (does each claim follow from a cited passage?)
  — future work.
- One question ("maximum penalty", Article 83) returned *"context does not
  contain the answer"* — a **retrieval miss**: the relevant article wasn't in the
  top-k. Better chunking / hybrid (keyword + vector) retrieval would fix it.
- Citation precision (0.575) shows the model sometimes over-cites adjacent
  articles. Re-ranking would tighten this.

## Run it

```bash
uv venv && uv pip install -e .          # or: pip install -e .
cp .env.example .env                     # add OPENROUTER_API_KEY and/or GEMINI_API_KEY
scrapling install                        # browsers (only if you switch to a stealth fetcher)

python scripts/scrape.py                 # -> data/corpus.json (99 GDPR articles)
python scripts/ask.py "What is a data controller?"   # answer + citations
python eval/evaluate.py                  # -> eval/results.json
pytest -q                                # offline tests
```

## Tech stack

Python · **Scrapling** + BeautifulSoup (scraping) · **fastembed** + numpy
(local RAG) · **OpenAI SDK** → OpenRouter/Gemini · pytest.

## Layout

```
src/gdpr_rag/   scraper.py · embedder.py · retriever.py · rag.py · llm.py
scripts/        scrape.py · build_index.py · ask.py
eval/           evaluate.py · results.json
tests/          offline unit tests (scraper, embedder, retriever)
data/           corpus.json (scraped GDPR articles)
```
