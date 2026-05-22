---
title: Banking Semantic Column Finder
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
license: mit
---

# Banking Semantic Column Finder

Natural-language search over cryptic banking schemas (e.g. `od_lmt_amt` → "customer spending limit").

**Hybrid retrieval:** embeddings + BM25 + fuzzy match + enterprise glossary from `synonyms.json`.

## Try it

Enter a query such as:
- `customer spending limit`
- `merchant category`
- `debit credit indicator`

## How it works

Metadata is enriched **offline** (OpenAI + profiling) and baked into `catalog/` at deploy time.  
The Space only runs search — no LLM calls at query time.

## Rebuild catalog (maintainers)

Uses a **Hugging Face model** by default (no OpenAI key):

```bash
pip install -r requirements.txt
# optional, for higher Inference API rate limits:
# export HF_TOKEN=hf_...
python semantic_column_finder.py enrich --provider hf
python semantic_column_finder.py build
git add catalog/ && git commit -m "Update search catalog" && git push
```
