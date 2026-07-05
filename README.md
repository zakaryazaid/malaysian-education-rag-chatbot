# Sistem Soal Jawab Pendidikan Malaysia (Malaysian Education Q&A Chatbot)

A retrieval-augmented generation (RAG) chatbot that answers questions (in Bahasa Malaysia) about the Malaysian education system, built with Haystack and local HuggingFace models — no external API keys required.

## Overview

The knowledge base is a curated collection of articles on Malaysian education topics (policy, institutions, history, pedagogy, etc.), scraped and cleaned from Wikipedia and related sources. At startup, the app:

1. Loads and deduplicates the knowledge base (`data/knowledge_base.csv`).
2. Splits documents into sentence-level chunks and embeds them with a multilingual sentence-transformer (`paraphrase-multilingual-mpnet-base-v2`), so it handles Bahasa Malaysia queries.
3. Builds a Haystack pipeline: embed query → retrieve top-k relevant chunks → build a prompt with that context → generate an answer with a local `google/flan-t5-base` model.
4. Serves a simple web form (Flask) where users type a question and get an answer.

`preprocessing.ipynb` documents how the raw scraped articles (`data/Data-Cleaned/`) were cleaned and assembled into the knowledge base CSV.

## Technologies used

- Python, Flask
- Haystack (`haystack-ai`)
- sentence-transformers (multilingual embeddings)
- HuggingFace Transformers (local `flan-t5-base` generator — runs on CPU, no API key needed)
- pandas, NLTK

## Project structure

```
app.py                  # Flask app + Haystack RAG pipeline
preprocessing.ipynb      # How the raw articles were cleaned into knowledge_base.csv
requirements.txt
data/
  knowledge_base.csv     # Deduplicated Q&A knowledge base used by the app
  Data-Cleaned/          # Cleaned source articles (one .txt per topic)
static/
  main.js, style.css
templates/
  index.html
```

## Running it

```
pip install -r requirements.txt
python app.py
```
The app downloads the embedding and generation models from HuggingFace on first run (no API key required — everything runs locally) and starts at `http://localhost:5000`.

## Known limitations

- `flan-t5-base` is a small local model; answers are noticeably weaker than a hosted LLM, especially for nuanced questions.
- First run is slow while models download and documents are embedded (in-memory document store — nothing is persisted between restarts).
- Knowledge base covers a fixed set of topics scraped at one point in time; it isn't kept up to date.

## Future improvements

- Persist the embedded document store so re-embedding isn't needed on every restart.
- Swap in a stronger generator (e.g. a larger local model or a hosted API) for better answer quality.
- Add source citations to answers so users can verify against the original article.
