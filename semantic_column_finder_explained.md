# AI-Powered Banking Column Finder — Step-by-Step Execution Guide

## Overview

This tool solves a real problem in banking data engineering: cryptic column names like `cst_lmt_amt` or `rel_typ_cd` scattered across legacy Hive/core-banking tables. Given a natural-language query like *"customer spending limit"*, it finds the most relevant columns across five banking tables.

It runs in three sequential phases:

```
enrich  →  build  →  search
(once)    (once)    (repeated)
```

---

## Phase 1: `enrich` — One-Time LLM Semantic Enrichment

**Entry point:** `run_enrichment()`

### Step 1.1 — Load the Abbreviation Glossary

`load_synonyms()` reads `synonyms.json`, which maps core banking terms to their common abbreviations:

```json
{ "customer": ["cst", "cust"], "limit": ["lmt", "lmit"], ... }
```

Two structures are built:
- `core_to_abbrevs` — used to construct the LLM prompt (so the model understands what `CST` means)
- `abbrev_to_core` — reverse map used later during search to expand query tokens

---

### Step 1.2 — Profile All Table Columns

`profile_all_tables()` reads each of the five CSV files (`accounts.csv`, `customers.csv`, `cuac.csv`, `cc_txn.csv`, `dda_txns.csv`) using pandas.

For every column, `profile_column()` computes:

| Stat | What it captures |
|---|---|
| `distinct_count` | Cardinality — helps distinguish codes (few values) from IDs (many) |
| `null_count / null_pct` | Data completeness |
| `avg_length` | For string columns; helps identify free-text vs. code fields |
| `sample_values` | Up to 5 representative non-null values — the strongest signal for LLM interpretation |

The result is a flat list of column "stubs" — one dict per column, with profiling stats attached.

---

### Step 1.3 — Send Columns to LLM for Enrichment (per table)

`enrich_table()` groups stubs by table and sends each table's columns to the LLM in one batch.

**Two LLM backends are supported:**

**Option A — Hugging Face (default, free)**
`enrich_table_with_hf_inference()` calls the Hugging Face Inference API using `huggingface_hub.InferenceClient`. Default model: `HuggingFaceTB/SmolLM2-1.7B-Instruct`. You can also use `--hf-local` to run the model entirely on your machine with `transformers` + `torch`.

**Option B — OpenAI (optional, higher quality)**
`enrich_table_with_openai()` calls `gpt-4o-mini` via the OpenAI client with `response_format: json_object` for guaranteed JSON output.

**The prompt sent to the LLM contains:**
1. The system prompt — instructs the model to act as a senior banking data architect, use sample values as the primary signal, and return strict JSON
2. The table name and description
3. The full glossary (so the model can decode abbreviations)
4. All column stubs for that table (name, dtype, profiling stats, sample values)

**The LLM returns one enrichment object per column:**

```json
{
  "column_name": "cst_lmt_amt",
  "expanded_name": "Customer Limit Amount",
  "business_meaning": "The maximum credit or transaction limit assigned to a customer account...",
  "synonyms": ["spending limit", "credit ceiling", "authorized maximum"],
  "semantic_tags": ["customer", "limit", "amount", "credit"],
  "search_phrases": ["how much can a customer spend", "max transaction value"]
}
```

---

### Step 1.4 — Merge and Persist Enriched Metadata

`_merge_enrichment_response()` stitches the LLM output back onto the original profiling stubs, keyed by `column_name`.

`build_semantic_text()` then assembles a single rich text blob per column that concatenates every searchable field:

```
Column Name: cst_lmt_amt
Expanded Name: Customer Limit Amount
Business Meaning: The maximum credit...
Synonyms: spending limit credit ceiling authorized maximum
Search Phrases: how much can a customer spend ...
Semantic Tags: customer limit amount credit
Table: accounts
Sample Values: 5000 10000 2500 ...
```

This semantic text is what gets embedded and indexed in the next phase.

All enriched records are saved to `catalog/enriched_metadata.json`. **This file is the expensive output — it represents one full LLM pass over all columns and should not be regenerated unless the schema changes.**

---

## Phase 2: `build` — Build the Search Index

**Entry point:** `build_catalog()`

This phase is purely offline computation — no LLM calls.

### Step 2.1 — Load Enriched Metadata

`load_enriched_metadata()` reads `enriched_metadata.json` and deserializes each record into a `ColumnRecord` dataclass.

---

### Step 2.2 — Generate Dense Embeddings

A `SentenceTransformer` model (`all-MiniLM-L6-v2`, a fast 384-dim model) encodes the `semantic_text` of every column into a normalized embedding vector. The result is a matrix of shape `[num_columns × 384]` saved as `catalog/embeddings.npy`.

These embeddings are the backbone of semantic similarity search — a query like *"how much can a customer transact"* will have a vector close to `cst_lmt_amt`'s vector even if it shares no exact words.

---

### Step 2.3 — Tokenize for BM25

Every `semantic_text` is tokenized with `_tokenize()` (lowercased alphanumeric tokens). The tokenized documents are saved to `catalog/bm25_tokens.json` and later loaded into a `BM25Okapi` index for keyword-based retrieval.

BM25 is complementary to embeddings: it excels on exact abbreviation matches like `cst_id` or `lmt_amt` that semantic models may mis-weight.

---

### Step 2.4 — Save the Catalog

Three files are written to `catalog/`:

| File | Contents |
|---|---|
| `catalog.json` | All column records + config metadata + `abbrev_to_core` map |
| `embeddings.npy` | Dense embedding matrix (numpy) |
| `bm25_tokens.json` | Tokenized documents for BM25 |

---

## Phase 3: `search` — Online Query Execution

**Entry point:** `search_columns()`

This is the hot path — runs on every query. No LLM is required by default (fast, offline). LLM-assisted retrieval is opt-in via `--llm-retrieval`.

---

### Step 3.1 — Load the Catalog

`load_catalog()` reads all three catalog files and reconstructs the `BM25Okapi` index in memory. The embedding model is also re-loaded for query encoding.

---

### Step 3.2 — (Optional) LLM Query Interpretation

If `--llm-retrieval` is passed, `interpret_search_query()` sends the user's query to the LLM with the `RETRIEVAL_SYSTEM_PROMPT`.

The LLM returns a `QueryIntent` object:

```json
{
  "intent_summary": "A categorical code column indicating the type of customer-account ownership relationship",
  "retrieval_queries": ["relationship type code", "ownership type", "rel_typ_cd", "JOINT AUTH OWN"],
  "likely_tables": ["cuac"],
  "value_kind": "categorical_code",
  "example_values": ["OWN", "JOINT", "AUTH"],
  "column_name_hints": ["rel_typ"],
  "exclude_column_patterns": ["_id", "_k"]
}
```

This is the key disambiguation layer. Without it, a query like *"relationship type"* might rank `cst_id` highly (it's in the `cuac` table). With the intent, the search knows to look for a `_cd`-suffixed categorical column with values like `OWN/JOINT/AUTH`.

---

### Step 3.3 — Hybrid Retrieval (`hybrid_retrieve`)

This is the core retrieval step. Four signals are computed for every column in the catalog, then combined:

#### Signal 1: Embedding Similarity (weight 0.45)
The query (expanded with abbreviation synonyms) is encoded into a vector. Cosine similarity is computed against all column embeddings via a matrix multiply: `embeddings @ query_vec`.

#### Signal 2: BM25 Keyword Score (weight 0.30)
The expanded query is tokenized and scored against all documents using BM25Okapi. This catches exact lexical matches that semantic models can miss.

#### Signal 3: Fuzzy String Match (weight 0.15)
`rapidfuzz.fuzz.token_set_ratio` is run between the expanded query and each column's `expanded_name` and first 400 chars of `semantic_text`. This is resilient to minor spelling variations.

#### Signal 4: Glossary Overlap (weight 0.10)
Token intersection between the query tokens and the column's synonyms/search phrases. Rewards columns that explicitly listed query terms during enrichment.

#### Signal 5: Intent Boost (weight 0.25, additive)
If a `QueryIntent` was produced in Step 3.2, `_intent_match_scores()` adds bonuses and penalties:

| Condition | Effect |
|---|---|
| Column's table is in `likely_tables` | +0.35 |
| Column name contains a `column_name_hints` substring | +0.30 |
| Column's sample values overlap `example_values` | +0.45 |
| Column name contains an `exclude_column_patterns` substring | −0.45 |
| `value_kind == categorical_code` and column ends in `_cd` | +0.25 |
| `value_kind == categorical_code` and column ends in `_id` or `_k` | −0.35 |

All five signals are min-max normalized to [0, 1] before combining.

---

### Step 3.4 — Reranking

Two reranking strategies are available (mutually exclusive):

**Option A — Cross-Encoder Reranker (default, no LLM)**
If `--llm-retrieval` is not used, a `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`) reranks the top-20 candidates. Unlike the bi-encoder used for retrieval, the cross-encoder sees the query and document *together*, giving higher-quality relevance scores at the cost of speed.

**Option B — LLM Reranker (used when `--llm-retrieval` is active)**
`llm_rerank_candidates()` sends the top candidates to the LLM with the `RETRIEVAL_RERANK_SYSTEM_PROMPT`. The LLM returns a ranked list with a relevance score and a natural-language reason for each match. Only candidates scoring ≥ 0.5 are kept.

---

### Step 3.5 — Format and Print Results

`print_results()` renders the top-N results to stdout. Each result shows:

```
#1  accounts.cst_lmt_amt  (score: 0.8714)
     Expanded: Customer Limit Amount
     Meaning:  The maximum credit or transaction limit assigned...
     Synonyms: spending limit, credit ceiling, authorized maximum
     Samples:  5000, 10000, 2500, 7500, 15000
     Why:      Hybrid match for 'customer spending limit' | intent: ...
     Scores:   embedding=0.91, bm25=0.74, fuzzy=0.62, glossary=0.80, intent=0.95
```

---

## Data Flow Summary

```
synonyms.json ──────────────────────────────────────────────────────┐
                                                                     ▼
data/*.csv ──► profile_all_tables() ──► column stubs ──► LLM enrichment
                                                              │
                                                              ▼
                                              catalog/enriched_metadata.json
                                                              │
                                                              ▼
                                         SentenceTransformer + BM25 tokenizer
                                                              │
                                                    ┌─────────┴────────────┐
                                                    ▼                      ▼
                                             embeddings.npy          catalog.json
                                                    │                bm25_tokens.json
                                                    └─────────┬────────────┘
                                                              ▼
user query ──► (optional LLM intent) ──► hybrid_retrieve() ──► rerank() ──► results
```

---

## Key Design Decisions

**Why split `enrich` and `build`?**
LLM calls are expensive and slow. Profiling + enrichment runs once and is cached. Embedding generation is fast but deterministic — it can be re-run cheaply if the model changes without re-paying LLM costs.

**Why hybrid scoring instead of embeddings alone?**
Embeddings capture semantics but struggle with exact abbreviations (`cst_lmt_amt`). BM25 handles exact token match but misses paraphrases. Fuzzy match covers typos. The glossary layer adds domain-specific synonym resolution. Together they cover what no single method does reliably in a legacy banking schema context.

**Why the intent layer?**
Without it, *"relationship type"* and *"relationship key"* return the same top results because their semantic texts are similar. The intent layer uses the LLM to distinguish `value_kind` (categorical code vs. surrogate key) and adds surgical boosting/penalization at retrieval time — turning a semantic similarity problem into a structured filtering problem.
