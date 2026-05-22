# AI-Powered Banking Column Finder — End-to-End Design

You are building an intelligent metadata discovery system for banking datasets with cryptic schemas.

The goal is:

> User enters natural language → system returns the most relevant columns/tables.

Example:

```text
"customer spending limit"
```

System returns:

```text
CR_LMT_AMT
CC_APRV_LMT
CARD_LIMIT
```

Even though the exact words do not exist in the schema.

---

# Core Challenges

Banking schemas are difficult because:

| Problem                    | Example                          |
| -------------------------- | -------------------------------- |
| Cryptic abbreviations      | `CR_LMT_AMT`                     |
| Non-standard abbreviations | `CIF`, `CSTMR`, `PTY`            |
| Inconsistent naming        | `TXN`, `TRN`, `TRAN`             |
| No documentation           | only table description available |
| Legacy systems             | COBOL-style naming               |
| Ambiguous columns          | `BAL_AMT`                        |

Traditional keyword search fails badly here.

---

# High-Level Architecture

```text
                  OFFLINE PIPELINE
┌─────────────────────────────────────────────────────┐

Spark Tables
    ↓
Metadata Extraction
    ↓
Column Profiling
    ↓
Sample Value Extraction
    ↓
LLM Semantic Enrichment
    ↓
Enterprise Glossary Learning
    ↓
Embedding Generation
    ↓
Metadata Catalog + Vector Store

└─────────────────────────────────────────────────────┘


                  ONLINE QUERY FLOW
┌─────────────────────────────────────────────────────┐

User Query
    ↓
Query Expansion
    ↓
Hybrid Retrieval
    ↓
Candidate Ranking
    ↓
Cross Encoder Reranking
    ↓
Top Matching Columns

└─────────────────────────────────────────────────────┘
```

---

# OFFLINE PIPELINE (Most Important Part)

This runs periodically.

Usually daily or whenever schemas change.

---

# Step 1 — Read Spark Metadata

You already have Spark tables:

* accounts
* customers
* cuac
* cc_txns
* dda_txns

You extract:

```python
table_name
column_name
data_type
```

Example:

```json
{
  "table_name": "cc_txns",
  "column_name": "MCC_CD",
  "data_type": "string"
}
```

---

# Step 2 — Column Profiling

For each column:

Extract statistics:

| Feature        | Purpose              |
| -------------- | -------------------- |
| distinct count | infer code/id fields |
| null count     | quality              |
| avg length     | detect identifiers   |
| regex patterns | detect formats       |
| sample values  | MOST IMPORTANT       |

---

# Step 3 — Sample Value Extraction

Extract 5 non-null values.

Example:

```json
{
  "column_name": "MCC_CD",
  "sample_values": [
      "5411",
      "5812",
      "5999"
  ]
}
```

This is critical because sample values often reveal more meaning than column names.

---

# Step 4 — AI Semantic Enrichment

This is the brain of the system.

You send metadata to the LLM.

Input:

```json
{
  "table_description":
    "Contains customer credit card transactions",

  "column_name":
    "MCC_CD",

  "sample_values":
    ["5411", "5812", "5999"]
}
```

---

# LLM Infers

```json
{
  "expanded_name":
    "merchant category code",

  "business_meaning":
    "Classifies merchant type for card transactions",

  "synonyms": [
      "merchant type",
      "transaction category"
  ],

  "semantic_tags": [
      "merchant",
      "payments",
      "card"
  ]
}
```

This converts cryptic metadata into semantic metadata.

---

# Step 5 — Enterprise Glossary Learning

The system learns your bank's language.

Example:

LLM infers:

```text
CIF → customer information file
```

Store:

```python
enterprise_glossary["cif"] =
    "customer information file"
```

Over time:

Your system adapts to your organization's terminology.

This becomes extremely valuable.

---

# Step 6 — Build Semantic Text

Create rich searchable text:

```text
Column Name:
MCC_CD

Expanded Name:
merchant category code

Business Meaning:
merchant classification for transactions

Synonyms:
merchant type transaction category

Table Description:
credit card transaction details

Sample Values:
5411 5812 5999
```

This becomes the searchable document.

---

# Step 7 — Generate Embeddings

Convert semantic text into vectors.

Recommended models:

| Model         | Use             |
| ------------- | --------------- |
| BGE-large     | best retrieval  |
| E5-large-v2   | semantic search |
| Instructor-xl | metadata search |

Now semantic similarity becomes possible.

---

# Step 8 — Store Metadata Catalog

Store:

| Field         |
| ------------- |
| table         |
| column        |
| semantic text |
| embeddings    |
| tags          |
| synonyms      |
| profile stats |

Can use:

* PostgreSQL
* FAISS
* Qdrant
* OpenSearch

---

# ONLINE SEARCH FLOW

This happens at runtime.

Must be fast.

---

# Step 9 — User Query Understanding

User asks:

```text
customer spending limit
```

System expands query using:

* glossary
* semantic token expansion
* embeddings

Possibly becomes:

```text
customer credit limit approved limit
```

---

# Step 10 — Hybrid Retrieval

This is VERY important.

Do NOT rely only on embeddings.

Use multiple retrieval methods together.

---

# Retrieval Components

| Method             | Purpose                |
| ------------------ | ---------------------- |
| Embeddings         | semantic understanding |
| BM25               | keyword precision      |
| Fuzzy match        | typos                  |
| Glossary expansion | bank terminology       |
| Feedback scores    | learned relevance      |

---

# Hybrid Score

Example:

```text
Final Score =
0.45 * Embedding +
0.30 * BM25 +
0.15 * Fuzzy +
0.10 * Feedback
```

This gives much better accuracy than pure vector search.

---

# Step 11 — Candidate Selection

Retrieve top 20 candidates.

Example:

| Column      | Score |
| ----------- | ----- |
| CR_LMT_AMT  | 0.94  |
| CC_APRV_LMT | 0.91  |
| CARD_LIMIT  | 0.88  |

---

# Step 12 — Cross Encoder Reranking

This improves precision massively.

Embedding models retrieve broad matches.

Rerankers deeply compare query vs column semantics.

Recommended:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

Final reranking produces highly accurate top results.

---

# Step 13 — Return Final Results

Output:

```text
TABLE:
cc_txns

COLUMN:
CR_LMT_AMT

MEANING:
Credit card approved spending limit

WHY MATCHED:
Similar to "customer spending limit"
```

---

# Why Sample Values Matter So Much

Without sample values:

```text
DR_CR_IND
```

Impossible to understand.

With sample values:

```text
D
C
```

LLM infers:

```text
Debit Credit Indicator
```

Similarly:

| Samples          | Inference         |
| ---------------- | ----------------- |
| USD INR AUD      | currency code     |
| Y N              | flag              |
| 5411 5812        | merchant category |
| 2025-01-01       | date              |
| masked 16 digits | card number       |

This is where AI becomes truly powerful.

---

# Why This Architecture Works Well

Because it combines:

| Traditional IR     | AI                    |
| ------------------ | --------------------- |
| BM25               | semantic reasoning    |
| fuzzy search       | LLM inference         |
| ranking            | embeddings            |
| metadata profiling | banking understanding |

Pure LLM systems are expensive and slow.

Pure keyword systems are dumb.

Hybrid systems work best.

---

# Runtime Optimization

Important:

LLM should NOT run during every search.

Use LLM only OFFLINE.

Runtime only uses:

* embeddings
* BM25
* reranker

This makes search fast and scalable.

---

# Future Enhancements

You can evolve this into a complete AI data catalog.

---

# Possible Future Features

| Feature               | Description              |
| --------------------- | ------------------------ |
| SQL generation        | generate queries         |
| Join discovery        | infer relationships      |
| Semantic lineage      | upstream/downstream      |
| PII detection         | sensitive fields         |
| Business glossary UI  | searchable catalog       |
| Data quality scoring  | completeness             |
| Remediation search    | banking issue discovery  |
| Table recommendations | related datasets         |
| AI SQL assistant      | conversational analytics |
| Knowledge graph       | entity relationships     |

---

# Recommended Tech Stack

| Layer          | Tool                  |
| -------------- | --------------------- |
| Processing     | Apache Spark          |
| Metadata Store | PostgreSQL            |
| Embeddings     | sentence-transformers |
| Vector DB      | FAISS / Qdrant        |
| API            | FastAPI               |
| UI             | Streamlit             |
| LLM            | OpenAI                |
| Search         | BM25 + vector hybrid  |

---

# Final Mental Model

Think of your system as:

```text
Cryptic Banking Metadata
            ↓
AI Semantic Understanding
            ↓
Enterprise Search Intelligence
            ↓
Natural Language Data Discovery
```

You are essentially building a banking-specialized semantic metadata engine.
