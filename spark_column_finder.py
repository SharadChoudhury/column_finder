#!/usr/bin/env python3
"""
AI-Powered Banking Column Finder

Offline (run once):
  enrich  — profile columns + LLM semantic enrichment → catalog/enriched_metadata.json
  build   — load stored enrichment + generate embeddings → catalog/

Online:
  search  — hybrid retrieval; optional LLM query interpretation + reranking

Usage (Hugging Face model — default, no OpenAI key):
  python semantic_column_finder.py enrich
  python semantic_column_finder.py enrich --provider hf --hf-model Qwen/Qwen2.5-1.5B-Instruct

Usage (OpenAI — optional):
  export OPENAI_API_KEY=sk-...
  python semantic_column_finder.py enrich --provider openai

  python semantic_column_finder.py build
  python semantic_column_finder.py search "customer spending limit"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz
from sentence_transformers import CrossEncoder, SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CATALOG_DIR = ROOT / "catalog"
SYNONYMS_PATH = ROOT / "synonyms.json"
ENRICHED_METADATA_PATH = CATALOG_DIR / "enriched_metadata.json"

TABLES: dict[str, dict[str, str]] = {
    "accounts": {
        "table": "banking.accounts",
        "description": "Bank account master with balances, limits, interest, and product details",
    },
    "customers": {
        "table": "banking.customers",
        "description": "Customer demographic, KYC, contact, and segmentation attributes",
    },
    "cuac": {
        "table": "banking.cuac",
        "description": "Customer-to-account relationship, ownership, and authorization linkage",
    },
    "cc_txns": {
        "table": "banking.cc_txns",
        "description": "Credit card transaction details including merchant and authorization data",
    },
    "dda_txns": {
        "table": "banking.dda_txns",
        "description": "Demand deposit (checking/savings) transaction activity and balances",
    },
}

HYBRID_WEIGHTS = {
    "embedding": 0.45,
    "bm25": 0.30,
    "fuzzy": 0.15,
    "glossary": 0.10,
}

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OPENAI_MODEL = "gpt-4o-mini"
HF_DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
DEFAULT_ENRICH_PROVIDER = "hf"
DEFAULT_SEARCH_PROVIDER = "openai"
SAMPLE_SIZE = 5
INTENT_BOOST_WEIGHT = 0.25

ENRICHMENT_SYSTEM_PROMPT = """You are a senior banking data architect specializing in legacy core-banking schemas.

Your task is to interpret cryptic column names using table context, column profiling statistics, sample values, and the enterprise abbreviation glossary.

Rules:
- Infer meaning from abbreviations (e.g. CST, LMT, AMT) using the glossary.
- Sample values are the strongest signal when column names are ambiguous.
- Produce rich search metadata so analysts can find columns via natural language.
- Use plain English. Be specific to banking domains (retail, cards, deposits, lending).
- Do not invent sample values; only use those provided.
- Return valid JSON only, matching the schema exactly."""

ENRICHMENT_USER_PROMPT_TEMPLATE = """Analyze every column below for table "{table_name}".

TABLE DESCRIPTION:
{table_description}

ENTERPRISE BANKING GLOSSARY (core term → common abbreviations):
{glossary_text}

COLUMNS TO ENRICH:
{columns_payload}

Return JSON with this exact shape:
{{
  "columns": [
    {{
      "column_name": "<exact column name from input>",
      "expanded_name": "<full English name>",
      "business_meaning": "<1-3 sentences describing business use>",
      "synonyms": ["<natural language phrases users might search>"],
      "semantic_tags": ["<domain tags: customer, limit, transaction, ...>"],
      "search_phrases": ["<additional retrieval phrases>"]
    }}
  ]
}}

Include one object per input column. Preserve column_name exactly."""

RETRIEVAL_SYSTEM_PROMPT = """You are a banking data catalog search assistant.

Given a natural-language question, infer what column the analyst needs — including the kind of values stored (codes, ids, amounts, dates, flags).

Rules:
- "customer account relation" / "relationship type" → categorical_code on cuac (e.g. rel_typ_cd with OWN, JOINT, AUTH) — NOT cst_id or acc_id.
- Distinguish relationship *type* codes from relationship surrogate keys (rel_k), status codes (rel_st_cd), or dates (rel_strt_dt).
- Distinguish foreign-key ids (cst_id, acc_id) from code columns ending in _cd or containing typ/type.
- Set value_kind precisely; list example_values when you can infer them (e.g. OWN, AUTH, JOINT for ownership types).
- Put rel_typ or typ_cd in column_name_hints when the user asks for relationship type.
- Put _id and _k in exclude_column_patterns when the user wants a code/description, not an identifier.
- Return valid JSON only, matching the schema exactly."""

RETRIEVAL_USER_PROMPT_TEMPLATE = """User question: {query}

Available tables:
{table_summary}

Return JSON:
{{
  "intent_summary": "<one sentence of what column/value type the user needs>",
  "retrieval_queries": ["<3-5 expanded search phrases mixing English and abbreviations>"],
  "likely_tables": ["<zero or more table names from the list>"],
  "value_kind": "<one of: categorical_code | foreign_key_id | surrogate_key | amount | date | indicator | text | unknown>",
  "example_values": ["<sample values the column might contain, if inferable>"],
  "column_name_hints": ["<substrings expected in column names, e.g. rel_typ>"],
  "exclude_column_patterns": ["<substrings to downrank, e.g. _id when user wants a code>"]
}}"""

RETRIEVAL_RERANK_SYSTEM_PROMPT = """You are a banking data catalog ranker.

Rank candidate columns by how well they answer the user's question. Prefer columns whose sample values and meaning match the requested value type.

Return valid JSON only."""

RETRIEVAL_RERANK_USER_TEMPLATE = """User question: {query}

Interpreted intent:
{intent_json}

Candidates:
{candidates_payload}

Return JSON:
{{
  "rankings": [
    {{
      "table": "<table_name>",
      "column": "<column_name>",
      "relevance": <0.0-1.0>,
      "reason": "<short reason>"
    }}
  ]
}}

Include only relevant columns (relevance >= 0.5), best first. Omit poor matches."""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ColumnRecord:
    table_name: str
    table_description: str
    column_name: str
    data_type: str
    null_pct: float
    distinct_pct: float
    avg_length: float | None
    sample_values: list[str]
    expanded_name: str
    business_meaning: str
    synonyms: list[str] = field(default_factory=list)
    semantic_tags: list[str] = field(default_factory=list)
    search_phrases: list[str] = field(default_factory=list)
    semantic_text: str = ""
    enriched_by: str = "openai"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QueryIntent:
    intent_summary: str
    retrieval_queries: list[str] = field(default_factory=list)
    likely_tables: list[str] = field(default_factory=list)
    value_kind: str = "unknown"
    example_values: list[str] = field(default_factory=list)
    column_name_hints: list[str] = field(default_factory=list)
    exclude_column_patterns: list[str] = field(default_factory=list)

    @classmethod
    def from_llm(cls, payload: dict[str, Any], fallback_query: str) -> "QueryIntent":
        queries = payload.get("retrieval_queries") or []
        if isinstance(queries, str):
            queries = [queries]
        if fallback_query not in queries:
            queries = [fallback_query, *queries]

        likely_tables = payload.get("likely_tables") or []
        if isinstance(likely_tables, str):
            likely_tables = [likely_tables]

        example_values = payload.get("example_values") or []
        if isinstance(example_values, str):
            example_values = [example_values]

        hints = payload.get("column_name_hints") or []
        if isinstance(hints, str):
            hints = [hints]

        excludes = payload.get("exclude_column_patterns") or []
        if isinstance(excludes, str):
            excludes = [excludes]

        return cls(
            intent_summary=str(payload.get("intent_summary") or fallback_query),
            retrieval_queries=[str(q) for q in queries if q],
            likely_tables=[str(t) for t in likely_tables if t],
            value_kind=str(payload.get("value_kind") or "unknown"),
            example_values=[str(v) for v in example_values if v],
            column_name_hints=[str(h) for h in hints if h],
            exclude_column_patterns=[str(e) for e in excludes if e],
        )


# ---------------------------------------------------------------------------
# Synonyms & token expansion
# ---------------------------------------------------------------------------


def load_synonyms(path: Path = SYNONYMS_PATH) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Load core-term → abbreviations and build abbrev → core-term reverse map."""
    with open(path, encoding="utf-8") as f:
        core_to_abbrevs: dict[str, list[str]] = json.load(f)

    abbrev_to_core: dict[str, str] = {}
    for core_term, abbrevs in core_to_abbrevs.items():
        abbrev_to_core[core_term.lower()] = core_term
        for ab in abbrevs:
            abbrev_to_core[ab.lower()] = core_term

    return core_to_abbrevs, abbrev_to_core


def glossary_text_for_prompt(core_to_abbrevs: dict[str, list[str]]) -> str:
    lines = [f'  "{core}": {json.dumps(abbrevs)}' for core, abbrevs in core_to_abbrevs.items()]
    return "{\n" + ",\n".join(lines) + "\n}"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def expand_tokens(tokens: list[str], abbrev_to_core: dict[str, str]) -> list[str]:
    expanded: list[str] = []
    for token in tokens:
        if token in abbrev_to_core:
            expanded.extend(abbrev_to_core[token].lower().split())
        else:
            expanded.append(token)
    return expanded


def expand_query(query: str, abbrev_to_core: dict[str, str]) -> str:
    tokens = _tokenize(query)
    expanded = expand_tokens(tokens, abbrev_to_core)
    return " ".join(dict.fromkeys([query, " ".join(expanded)]))


# ---------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------


def profile_column(series: pd.Series) -> dict[str, Any]:
    non_null = series.dropna()
    distinct_count = int(non_null.nunique())
    null_count = int(series.isna().sum())
    null_pct = float(series.isna().mean() * 100)

    avg_length: float | None = None
    if non_null.dtype == object or str(non_null.dtype) == "string":
        lengths = non_null.astype(str).str.len()
        avg_length = float(lengths.mean()) if len(lengths) else None

    samples = (
        non_null.astype(str)
        .drop_duplicates()
        .head(SAMPLE_SIZE * 3)
        .tolist()[:SAMPLE_SIZE]
    )

    return {
        "distinct_count": distinct_count,
        "null_count": null_count,
        "null_pct": round(null_pct, 2),
        "avg_length": avg_length,
        "sample_values": samples,
    }


def profile_all_tables(spark=None) -> list[dict[str, Any]]:
    """Profile every column from Spark/Hive tables; returns flat list of column stubs."""
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    if spark is None:
        spark = SparkSession.builder.enableHiveSupport().getOrCreate()

    stubs: list[dict[str, Any]] = []

    for table_name, meta in TABLES.items():
        spark_table = meta["table"]
        print(f"  Reading {spark_table}...")
        df = spark.table(spark_table)

        for column_name in df.columns:
            col_df = df.select(column_name)
            dtype = dict(df.dtypes)[column_name]

            total = df.count()
            null_pct = round((col_df.filter(F.col(column_name).isNull()).count() / total * 100) if total else 0, 2)
            distinct_pct = round((col_df.dropna().distinct().count() / total * 100) if total else 0, 2)

            avg_length = None
            if dtype == "string":
                avg_length_row = col_df.dropna().select(
                    F.avg(F.length(F.col(column_name)))
                ).collect()[0][0]
                avg_length = float(avg_length_row) if avg_length_row is not None else None

            sample_values = [
                str(row[0])
                for row in col_df.dropna().distinct().limit(SAMPLE_SIZE * 3).collect()
            ][:SAMPLE_SIZE]

            stubs.append({
                "table_name": table_name,
                "table_description": meta["description"],
                "column_name": column_name,
                "data_type": dtype,
                "null_pct": null_pct,
                "distinct_pct": distinct_pct,
                "avg_length": avg_length,
                "sample_values": sample_values,
            })

    return stubs



# ---------------------------------------------------------------------------
# LLM semantic enrichment (runs once) — Hugging Face or OpenAI
# ---------------------------------------------------------------------------


def _extract_json_from_llm(text: str) -> dict[str, Any]:
    """Parse JSON from model output; tolerate markdown fences."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    return json.loads(cleaned)


def _build_enrichment_prompts(
    table_name: str,
    table_description: str,
    columns: list[dict[str, Any]],
    core_to_abbrevs: dict[str, list[str]],
) -> tuple[str, str]:
    user_prompt = ENRICHMENT_USER_PROMPT_TEMPLATE.format(
        table_name=table_name,
        table_description=table_description,
        glossary_text=glossary_text_for_prompt(core_to_abbrevs),
        columns_payload=_columns_payload_for_table(columns),
    )
    return ENRICHMENT_SYSTEM_PROMPT, user_prompt


def _merge_enrichment_response(
    table_name: str,
    columns: list[dict[str, Any]],
    raw: str,
) -> list[dict[str, Any]]:
    if not raw:
        raise ValueError(f"Empty LLM response for table {table_name}")

    parsed = _extract_json_from_llm(raw)
    llm_columns = parsed.get("columns", parsed if isinstance(parsed, list) else [])
    if not isinstance(llm_columns, list):
        raise ValueError(f"Unexpected LLM JSON shape for table {table_name}")

    by_name = {c["column_name"]: c for c in llm_columns if "column_name" in c}
    enriched_rows: list[dict[str, Any]] = []

    for col in columns:
        llm = by_name.get(col["column_name"])
        if not llm:
            raise ValueError(f"LLM missing enrichment for {table_name}.{col['column_name']}")
        enriched_rows.append({**col, **llm})

    return enriched_rows


def _columns_payload_for_table(columns: list[dict[str, Any]]) -> str:
    payload = []
    for col in columns:
        payload.append(
            {
                "column_name": col["column_name"],
                "data_type": col["data_type"],
                "profiling": {
                    "distinct_count": col["distinct_count"],
                    "null_count": col["null_count"],
                    "null_pct": col["null_pct"],
                    "avg_length": col["avg_length"],
                },
                "sample_values": col["sample_values"],
            }
        )
    return json.dumps(payload, indent=2)


def enrich_table_with_openai(
    table_name: str,
    table_description: str,
    columns: list[dict[str, Any]],
    core_to_abbrevs: dict[str, list[str]],
    model: str = OPENAI_MODEL,
) -> list[dict[str, Any]]:
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")

    system_prompt, user_prompt = _build_enrichment_prompts(
        table_name, table_description, columns, core_to_abbrevs
    )

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw = response.choices[0].message.content or ""
    return _merge_enrichment_response(table_name, columns, raw)


def enrich_table_with_hf_inference(
    table_name: str,
    table_description: str,
    columns: list[dict[str, Any]],
    core_to_abbrevs: dict[str, list[str]],
    model: str = HF_DEFAULT_MODEL,
    token: str | None = None,
) -> list[dict[str, Any]]:
    """Use Hugging Face Inference API (free tier; HF_TOKEN optional for higher limits)."""
    from huggingface_hub import InferenceClient

    system_prompt, user_prompt = _build_enrichment_prompts(
        table_name, table_description, columns, core_to_abbrevs
    )

    client = InferenceClient(
        model=model,
        token=token or os.environ.get("HF_TOKEN"),
        provider="hf-inference",
    )
    response = client.chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=4096,
        temperature=0.2,
    )

    raw = response.choices[0].message.content
    return _merge_enrichment_response(table_name, columns, raw)


def enrich_table_with_hf_local(
    table_name: str,
    table_description: str,
    columns: list[dict[str, Any]],
    core_to_abbrevs: dict[str, list[str]],
    model: str = HF_DEFAULT_MODEL,
) -> list[dict[str, Any]]:
    """Run an open Hugging Face instruct model locally (no API key; needs transformers + torch)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    system_prompt, user_prompt = _build_enrichment_prompts(
        table_name, table_description, columns, core_to_abbrevs
    )

    tokenizer = AutoTokenizer.from_pretrained(model)
    llm = AutoModelForCausalLM.from_pretrained(
        model,
        torch_dtype=torch.float32,
        device_map="cpu",
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = llm.generate(
        **inputs,
        max_new_tokens=4096,
        temperature=0.2,
        do_sample=True,
    )
    generated = outputs[0][inputs["input_ids"].shape[1] :]
    raw = tokenizer.decode(generated, skip_special_tokens=True)
    return _merge_enrichment_response(table_name, columns, raw)


def enrich_table(
    provider: str,
    table_name: str,
    table_description: str,
    columns: list[dict[str, Any]],
    core_to_abbrevs: dict[str, list[str]],
    model: str,
    hf_local: bool = False,
) -> list[dict[str, Any]]:
    if provider == "openai":
        return enrich_table_with_openai(
            table_name, table_description, columns, core_to_abbrevs, model=model
        )
    if provider == "hf":
        if hf_local:
            return enrich_table_with_hf_local(
                table_name, table_description, columns, core_to_abbrevs, model=model
            )
        return enrich_table_with_hf_inference(
            table_name, table_description, columns, core_to_abbrevs, model=model
        )
    raise ValueError(f"Unknown provider '{provider}'. Use 'hf' or 'openai'.")


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _resolve_search_provider(provider: str | None) -> str | None:
    _load_dotenv()
    chosen = provider or DEFAULT_SEARCH_PROVIDER
    if chosen == "openai" and not os.environ.get("OPENAI_API_KEY"):
        if os.environ.get("HF_TOKEN"):
            return "hf"
        return None
    if chosen == "hf" and not os.environ.get("HF_TOKEN"):
        if os.environ.get("OPENAI_API_KEY"):
            return "openai"
    return chosen


def _llm_chat_json(
    system_prompt: str,
    user_prompt: str,
    provider: str,
    model: str | None = None,
) -> dict[str, Any]:
    if provider == "openai":
        from openai import OpenAI

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY is not set.")
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model or OPENAI_MODEL,
            temperature=0.1,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw = response.choices[0].message.content or ""
    elif provider == "hf":
        from huggingface_hub import InferenceClient

        client = InferenceClient(
            model=model or HF_DEFAULT_MODEL,
            token=os.environ.get("HF_TOKEN"),
            provider="hf-inference",
        )
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=2048,
            temperature=0.1,
        )
        raw = response.choices[0].message.content
    else:
        raise ValueError(f"Unknown provider '{provider}'.")

    if not raw:
        raise ValueError("Empty LLM response.")
    return _extract_json_from_llm(raw)


def _table_summary_for_prompt() -> str:
    return "\n".join(
        f"- {name}: {meta['description']}" for name, meta in TABLES.items()
    )


def interpret_search_query(
    query: str,
    provider: str,
    model: str | None = None,
) -> QueryIntent:
    user_prompt = RETRIEVAL_USER_PROMPT_TEMPLATE.format(
        query=query,
        table_summary=_table_summary_for_prompt(),
    )
    payload = _llm_chat_json(RETRIEVAL_SYSTEM_PROMPT, user_prompt, provider, model)
    return QueryIntent.from_llm(payload, query)


def _intent_retrieval_text(query: str, intent: QueryIntent | None) -> str:
    if not intent:
        return query
    parts = [query, *intent.retrieval_queries]
    summary = intent.intent_summary.strip()
    if summary and summary.lower() != query.strip().lower():
        parts.append(summary)
    if intent.example_values:
        parts.append(" ".join(intent.example_values))
    return " ".join(dict.fromkeys(p for p in parts if p))


def _intent_match_scores(records: list[dict[str, Any]], intent: QueryIntent) -> np.ndarray:
    scores = np.zeros(len(records), dtype=float)

    for i, rec in enumerate(records):
        col = rec["column_name"].lower()
        expanded = rec["expanded_name"].lower()
        samples = {str(v).upper() for v in rec.get("sample_values", [])}

        if intent.likely_tables and rec["table_name"] in intent.likely_tables:
            scores[i] += 0.35

        for hint in intent.column_name_hints:
            h = hint.lower()
            if h in col or h in expanded:
                scores[i] += 0.3

        if intent.example_values:
            examples = {str(v).upper() for v in intent.example_values}
            if samples & examples:
                scores[i] += 0.45

        for pattern in intent.exclude_column_patterns:
            p = pattern.lower()
            if p in col:
                scores[i] -= 0.45

        kind = intent.value_kind
        distinct_pct = float(rec.get("distinct_pct", 0) or 0)

        if kind == "categorical_code":
            if distinct_pct <= 5.0:   # few unique values relative to total rows → likely a code column
                scores[i] += 0.15
            if col.endswith("_id") or col.endswith("_k"):
                scores[i] -= 0.35
            if "_typ_" in col or "_type_" in col or col.endswith("_cd"):
                scores[i] += 0.25
        elif kind == "foreign_key_id":
            if col.endswith("_id"):
                scores[i] += 0.25
        elif kind == "surrogate_key":
            if col.endswith("_k"):
                scores[i] += 0.25
        elif kind == "indicator":
            if col.endswith("_ind") or "indicator" in expanded:
                scores[i] += 0.2
        elif kind == "amount":
            if any(tok in col for tok in ("_amt", "_pct", "_bal")):
                scores[i] += 0.2
        elif kind == "date":
            if col.endswith("_dt") or "date" in expanded:
                scores[i] += 0.2

    return scores


def _candidate_payload(records: list[dict[str, Any]], indices: list[int]) -> str:
    payload = []
    for idx in indices:
        rec = records[idx]
        payload.append(
            {
                "table": rec["table_name"],
                "column": rec["column_name"],
                "expanded_name": rec["expanded_name"],
                "business_meaning": rec["business_meaning"],
                "sample_values": rec.get("sample_values", []),
                "distinct_count": rec.get("distinct_count"),
            }
        )
    return json.dumps(payload, indent=2)


def llm_rerank_candidates(
    query: str,
    intent: QueryIntent,
    catalog: dict,
    candidates: list[tuple[int, float, dict[str, float]]],
    provider: str,
    model: str | None = None,
    top_n: int = 5,
) -> list[tuple[int, float, dict[str, float], str]]:
    """Return (index, score, components, reason) ordered by LLM relevance."""
    records = catalog["records"]
    indices = [idx for idx, _, _ in candidates]
    if not indices:
        return []

    user_prompt = RETRIEVAL_RERANK_USER_TEMPLATE.format(
        query=query,
        intent_json=json.dumps(asdict(intent), indent=2),
        candidates_payload=_candidate_payload(records, indices),
    )
    payload = _llm_chat_json(
        RETRIEVAL_RERANK_SYSTEM_PROMPT, user_prompt, provider, model
    )
    rankings = payload.get("rankings", [])
    if not isinstance(rankings, list):
        raise ValueError("LLM rerank response missing 'rankings' list.")

    by_key = {
        (records[idx]["table_name"], records[idx]["column_name"]): (
            idx,
            hybrid_score,
            components,
        )
        for idx, hybrid_score, components in candidates
    }

    reranked: list[tuple[int, float, dict[str, float], str]] = []
    for item in rankings:
        if not isinstance(item, dict):
            continue
        relevance = float(item.get("relevance", 0))
        if relevance < 0.5:
            continue
        key = (str(item.get("table")), str(item.get("column")))
        if key not in by_key:
            continue
        idx, hybrid_score, components = by_key[key]
        reranked.append((idx, relevance, components, str(item.get("reason", ""))))
        if len(reranked) >= top_n:
            break

    return reranked


def build_semantic_text(record: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"Column Name: {record['column_name']}",
            f"Expanded Name: {record['expanded_name']}",
            f"Business Meaning: {record['business_meaning']}",
            f"Synonyms: {' '.join(record.get('synonyms', []))}",
            f"Search Phrases: {' '.join(record.get('search_phrases', []))}",
            f"Semantic Tags: {' '.join(record.get('semantic_tags', []))}",
            f"Table: {record['table_name']}",
            f"Table Description: {record['table_description']}",
            f"Sample Values: {' '.join(record.get('sample_values', []))}",
            f"Null Percent: {record['null_pct']}",
            f"Distinct Percent: {record['distinct_pct']}",
        ]
    )


def stub_to_record(stub: dict[str, Any]) -> ColumnRecord:
    semantic_text = build_semantic_text(stub)
    return ColumnRecord(
        table_name=stub["table_name"],
        table_description=stub["table_description"],
        column_name=stub["column_name"],
        data_type=stub["data_type"],
        null_pct=stub["null_pct"],
        distinct_pct=stub["distinct_pct"],
        avg_length=stub.get("avg_length"),
        sample_values=stub["sample_values"],
        expanded_name=stub["expanded_name"],
        business_meaning=stub["business_meaning"],
        synonyms=stub.get("synonyms", []),
        semantic_tags=stub.get("semantic_tags", []),
        search_phrases=stub.get("search_phrases", []),
        semantic_text=semantic_text,
        enriched_by=stub.get("enriched_by", "hf"),
    )


def run_enrichment(
    data_dir: Path = DATA_DIR,
    output_path: Path = ENRICHED_METADATA_PATH,
    provider: str = DEFAULT_ENRICH_PROVIDER,
    model: str | None = None,
    hf_local: bool = False,
    force: bool = False,
) -> Path:
    """Profile all tables and enrich via LLM once; persist to enriched_metadata.json."""
    _load_dotenv()
    if output_path.exists() and not force:
        print(f"Enriched metadata already exists at {output_path}")
        print("  Skipping LLM enrichment. Use --force to re-run.")
        return output_path

    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. Use --provider hf for free Hugging Face models."
            )
        model = model or OPENAI_MODEL
    elif provider == "hf":
        model = model or HF_DEFAULT_MODEL
        if hf_local:
            try:
                import torch  # noqa: F401
                import transformers  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "Local HF enrichment requires: pip install transformers torch accelerate"
                ) from exc
    else:
        raise ValueError(f"Unknown provider '{provider}'. Use 'hf' or 'openai'.")

    core_to_abbrevs, _ = load_synonyms()
    stubs = profile_all_tables()
    print(f"Profiling complete: {len(stubs)} columns across {len(TABLES)} tables")
    print(f"  Provider: {provider} | Model: {model} | Local: {hf_local}")

    by_table: dict[str, list[dict[str, Any]]] = {}
    table_descriptions: dict[str, str] = {}
    for stub in stubs:
        by_table.setdefault(stub["table_name"], []).append(stub)
        table_descriptions[stub["table_name"]] = stub["table_description"]

    all_enriched: list[dict[str, Any]] = []

    # for table_name, columns in by_table.items():
    #     print(f"  Enriching {table_name} ({len(columns)} columns)...")
    #     enriched = enrich_table(
    #         provider=provider,
    #         table_name=table_name,
    #         table_description=table_descriptions[table_name],
    #         columns=columns,
    #         core_to_abbrevs=core_to_abbrevs,
    #         model=model,
    #         hf_local=hf_local,
    #     )
    #     label = f"{provider}:{model}"
    #     for row in enriched:
    #         row["enriched_by"] = label
    #         row["semantic_text"] = build_semantic_text(row)
    #     all_enriched.extend(enriched)
    
    ### added by claude because enriched_metadata.json was not created
    checkpoint_path = output_path.parent / "enriched_checkpoint.json"

    # resume from checkpoint if exists
    completed: dict[str, list] = {}
    if checkpoint_path.exists():
        with open(checkpoint_path, encoding="utf-8") as f:
            completed = json.load(f)
        print(f"  Resuming from checkpoint: {list(completed.keys())} already done")

    for table_name, columns in by_table.items():
        if table_name in completed:
            print(f"  Skipping {table_name} (already in checkpoint)")
            all_enriched.extend(completed[table_name])
            continue

        print(f"  Enriching {table_name} ({len(columns)} columns)...")
        enriched = enrich_table(...)
        label = f"{provider}:{model}"
        for row in enriched:
            row["enriched_by"] = label
            row["semantic_text"] = build_semantic_text(row)
        all_enriched.extend(enriched)

        # save checkpoint after each table
        completed[table_name] = enriched
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(completed, f, indent=2)
        print(f"  Checkpoint saved for {table_name}")


    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 2,
        "enriched_at": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "model": model,
        "hf_local": hf_local,
        "synonyms_file": str(SYNONYMS_PATH.name),
        "column_count": len(all_enriched),
        "records": all_enriched,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved enriched metadata for {len(all_enriched)} columns → {output_path}")
    return output_path


def load_enriched_metadata(path: Path = ENRICHED_METADATA_PATH) -> list[ColumnRecord]:
    if not path.exists():
        raise FileNotFoundError(
            f"Enriched metadata not found at {path}.\n"
            "Run once: python semantic_column_finder.py enrich"
        )

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    return [stub_to_record(r) for r in data["records"]]


# ---------------------------------------------------------------------------
# Catalog build & persistence (embeddings; no LLM)
# ---------------------------------------------------------------------------


def build_catalog(
    catalog_dir: Path = CATALOG_DIR,
    enriched_path: Path = ENRICHED_METADATA_PATH,
    embedding_model_name: str = EMBEDDING_MODEL,
) -> None:
    if not enriched_path.exists():
        raise FileNotFoundError(
            f"No enriched metadata at {enriched_path}. Run: python semantic_column_finder.py enrich"
        )

    catalog_dir.mkdir(parents=True, exist_ok=True)
    records = load_enriched_metadata(enriched_path)
    print(f"Loaded {len(records)} enriched column records")

    _, abbrev_to_core = load_synonyms()

    model = SentenceTransformer(embedding_model_name)
    texts = [r.semantic_text for r in records]
    print(f"Generating embeddings with {embedding_model_name}...")
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    documents = [r.to_dict() for r in records]
    tokenized_docs = [_tokenize(d["semantic_text"]) for d in documents]

    with open(enriched_path, encoding="utf-8") as f:
        enriched_meta = json.load(f)

    catalog = {
        "version": 2,
        "embedding_model": embedding_model_name,
        "hybrid_weights": HYBRID_WEIGHTS,
        "synonyms_file": str(SYNONYMS_PATH.name),
        "enriched_at": enriched_meta.get("enriched_at"),
        "enrichment_model": enriched_meta.get("model"),
        "abbrev_to_core": abbrev_to_core,
        "records": documents,
    }

    np.save(catalog_dir / "embeddings.npy", embeddings)
    with open(catalog_dir / "catalog.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)

    with open(catalog_dir / "bm25_tokens.json", "w", encoding="utf-8") as f:
        json.dump(tokenized_docs, f)

    print(f"Search catalog saved to {catalog_dir}")


def load_catalog(catalog_dir: Path = CATALOG_DIR) -> tuple[dict, np.ndarray, BM25Okapi, dict[str, str]]:
    catalog_path = catalog_dir / "catalog.json"
    embeddings_path = catalog_dir / "embeddings.npy"
    tokens_path = catalog_dir / "bm25_tokens.json"

    for path in (catalog_path, embeddings_path, tokens_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Catalog not found at {path}. Run:\n"
                "  python semantic_column_finder.py enrich\n"
                "  python semantic_column_finder.py build"
            )

    with open(catalog_path, encoding="utf-8") as f:
        catalog = json.load(f)

    embeddings = np.load(embeddings_path)
    with open(tokens_path, encoding="utf-8") as f:
        tokenized_docs = json.load(f)

    bm25 = BM25Okapi(tokenized_docs)
    abbrev_to_core = catalog.get("abbrev_to_core") or load_synonyms()[1]
    return catalog, embeddings, bm25, abbrev_to_core


# ---------------------------------------------------------------------------
# Online search (retrieves stored metadata only)
# ---------------------------------------------------------------------------


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return scores
    min_s, max_s = float(scores.min()), float(scores.max())
    if max_s == min_s:
        return np.ones_like(scores)
    return (scores - min_s) / (max_s - min_s)


def hybrid_retrieve(
    query: str,
    catalog: dict,
    embeddings: np.ndarray,
    bm25: BM25Okapi,
    embed_model: SentenceTransformer,
    abbrev_to_core: dict[str, str],
    top_k: int = 20,
    intent: QueryIntent | None = None,
) -> list[tuple[int, float, dict[str, float]]]:
    records = catalog["records"]
    weights = catalog.get("hybrid_weights", HYBRID_WEIGHTS)

    retrieval_query = _intent_retrieval_text(query, intent)
    expanded_query = expand_query(retrieval_query, abbrev_to_core)
    query_tokens = _tokenize(expanded_query)

    query_vec = embed_model.encode([expanded_query], normalize_embeddings=True)[0]
    emb_scores = embeddings @ query_vec
    emb_norm = _normalize_scores(emb_scores)

    bm25_raw = np.array(bm25.get_scores(query_tokens), dtype=float)
    bm25_norm = _normalize_scores(bm25_raw)

    fuzzy_scores = np.array(
        [
            max(
                fuzz.token_set_ratio(expanded_query, rec["expanded_name"]),
                fuzz.token_set_ratio(expanded_query, rec["semantic_text"][:400]),
            )
            for rec in records
        ],
        dtype=float,
    )
    fuzzy_norm = fuzzy_scores / 100.0

    glossary_scores = np.zeros(len(records))
    query_token_set = set(query_tokens)
    for i, rec in enumerate(records):
        doc_tokens = set(
            _tokenize(
                rec["expanded_name"]
                + " "
                + " ".join(rec.get("synonyms", []))
                + " "
                + " ".join(rec.get("search_phrases", []))
            )
        )
        glossary_scores[i] = len(query_token_set & doc_tokens)
    glossary_norm = _normalize_scores(glossary_scores)

    intent_norm = np.zeros(len(records))
    if intent is not None:
        intent_norm = _normalize_scores(_intent_match_scores(records, intent))

    final = (
        weights["embedding"] * emb_norm
        + weights["bm25"] * bm25_norm
        + weights["fuzzy"] * fuzzy_norm
        + weights["glossary"] * glossary_norm
        + INTENT_BOOST_WEIGHT * intent_norm
    )

    top_indices = np.argsort(final)[::-1][:top_k]
    return [
        (
            int(idx),
            float(final[idx]),
            {
                "embedding": float(emb_norm[idx]),
                "bm25": float(bm25_norm[idx]),
                "fuzzy": float(fuzzy_norm[idx]),
                "glossary": float(glossary_norm[idx]),
                "intent": float(intent_norm[idx]) if intent is not None else 0.0,
            },
        )
        for idx in top_indices
    ]


def rerank(
    query: str,
    candidates: list[tuple[int, float, dict[str, float]]],
    catalog: dict,
    reranker: CrossEncoder | None,
    top_n: int,
) -> list[tuple[int, float, dict[str, float]]]:
    if reranker is None or not candidates:
        return candidates[:top_n]

    records = catalog["records"]
    pairs = [(query, records[idx]["semantic_text"]) for idx, _, _ in candidates]
    rerank_scores = reranker.predict(pairs)

    reranked = sorted(
        zip(candidates, rerank_scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )
    return [
        (idx, hybrid_score, components)
        for (idx, hybrid_score, components), _ in reranked[:top_n]
    ]


def search_columns(
    query: str,
    catalog_dir: Path = CATALOG_DIR,
    top_k: int = 20,
    top_n: int = 5,
    use_reranker: bool = True,
    use_llm_retrieval: bool = False,
    llm_provider: str | None = None,
    llm_model: str | None = None,
) -> list[dict[str, Any]]:
    catalog, embeddings, bm25, abbrev_to_core = load_catalog(catalog_dir)
    embed_model = SentenceTransformer(catalog["embedding_model"])

    intent: QueryIntent | None = None
    llm_reasons: dict[tuple[str, str], str] = {}
    provider = _resolve_search_provider(llm_provider) if use_llm_retrieval else None

    if use_llm_retrieval:
        if not provider:
            print(
                "Warning: LLM retrieval requested but no OPENAI_API_KEY or HF_TOKEN; "
                "using hybrid search only.",
                file=sys.stderr,
            )
        else:
            try:
                intent = interpret_search_query(query, provider, llm_model)
                print(f"LLM intent: {intent.intent_summary}", file=sys.stderr)
            except Exception as exc:
                print(f"Warning: query interpretation failed ({exc})", file=sys.stderr)

    reranker = None
    if use_reranker and not use_llm_retrieval:
        try:
            reranker = CrossEncoder(RERANKER_MODEL)
        except Exception:
            print("Warning: reranker unavailable, skipping cross-encoder step", file=sys.stderr)

    candidate_k = max(top_k, 30) if intent else top_k
    candidates = hybrid_retrieve(
        query,
        catalog,
        embeddings,
        bm25,
        embed_model,
        abbrev_to_core,
        top_k=candidate_k,
        intent=intent,
    )

    final: list[tuple[int, float, dict[str, float]]] = []
    if use_llm_retrieval and intent and provider:
        try:
            llm_ranked = llm_rerank_candidates(
                query, intent, catalog, candidates, provider, llm_model, top_n=top_n
            )
            final = [(idx, score, comp) for idx, score, comp, _ in llm_ranked]
            llm_reasons = {
                (catalog["records"][idx]["table_name"], catalog["records"][idx]["column_name"]): reason
                for idx, _, _, reason in llm_ranked
            }
        except Exception as exc:
            print(f"Warning: LLM rerank failed ({exc}); using hybrid scores", file=sys.stderr)

    if not final:
        final = rerank(query, candidates, catalog, reranker, top_n=top_n)

    records = catalog["records"]
    retrieval_query = _intent_retrieval_text(query, intent)
    expanded = expand_query(retrieval_query, abbrev_to_core)
    output: list[dict[str, Any]] = []

    for idx, score, components in final:
        rec = records[idx]
        key = (rec["table_name"], rec["column_name"])
        why = llm_reasons.get(key)
        if not why:
            why = f"Hybrid match for '{query}'"
            if intent:
                why += f" | intent: {intent.intent_summary}"
            why += f" (expanded: {expanded})"

        output.append(
            {
                "table": rec["table_name"],
                "column": rec["column_name"],
                "score": round(score, 4),
                "expanded_name": rec["expanded_name"],
                "business_meaning": rec["business_meaning"],
                "synonyms": rec.get("synonyms", []),
                "sample_values": rec["sample_values"],
                "why_matched": why,
                "score_breakdown": {k: round(v, 4) for k, v in components.items()},
                "query_intent": intent.intent_summary if intent else None,
            }
        )
    return output


def print_results(query: str, results: list[dict[str, Any]]) -> None:
    print(f"\nQuery: {query}\n{'=' * 60}")
    if not results:
        print("No matches found.")
        return

    for rank, hit in enumerate(results, start=1):
        print(f"\n#{rank}  {hit['table']}.{hit['column']}  (score: {hit['score']})")
        print(f"     Expanded: {hit['expanded_name']}")
        print(f"     Meaning:  {hit['business_meaning']}")
        if hit.get("synonyms"):
            print(f"     Synonyms: {', '.join(hit['synonyms'][:6])}")
        if hit["sample_values"]:
            print(f"     Samples:  {', '.join(hit['sample_values'][:5])}")
        print(f"     Why:      {hit['why_matched']}")
        if hit.get("score_breakdown"):
            parts = ", ".join(f"{k}={v}" for k, v in hit["score_breakdown"].items())
            print(f"     Scores:   {parts}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Banking semantic column finder — enrich (once), build, search"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    enrich_parser = sub.add_parser(
        "enrich",
        help="One-time LLM semantic enrichment (default: Hugging Face)",
    )
    enrich_parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    enrich_parser.add_argument("--output", type=Path, default=ENRICHED_METADATA_PATH)
    enrich_parser.add_argument(
        "--provider",
        choices=["hf", "openai"],
        default=DEFAULT_ENRICH_PROVIDER,
        help="LLM backend: hf (default) or openai",
    )
    enrich_parser.add_argument(
        "--model",
        default=None,
        help=f"Model id (default: {HF_DEFAULT_MODEL} for hf, {OPENAI_MODEL} for openai)",
    )
    enrich_parser.add_argument(
        "--hf-local",
        action="store_true",
        help="Run HF model on this machine (requires transformers+torch; no Inference API)",
    )
    enrich_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run LLM enrichment even if enriched_metadata.json exists",
    )

    build_parser = sub.add_parser(
        "build",
        help="Build search index from stored enrichment (no LLM)",
    )
    build_parser.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    build_parser.add_argument("--enriched-path", type=Path, default=ENRICHED_METADATA_PATH)
    build_parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)

    search_parser = sub.add_parser("search", help="Search columns by natural language")
    search_parser.add_argument("query", help='e.g. "customer spending limit"')
    search_parser.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    search_parser.add_argument("--top", type=int, default=5)
    search_parser.add_argument("--candidates", type=int, default=20)
    search_parser.add_argument("--no-rerank", action="store_true")
    search_parser.add_argument(
        "--llm-retrieval",
        action="store_true",
        help="Use LLM to interpret query and rerank candidates (needs OPENAI_API_KEY or HF_TOKEN)",
    )
    search_parser.add_argument(
        "--provider",
        choices=["hf", "openai"],
        default=None,
        help="LLM provider for --llm-retrieval (default: openai if key set, else hf)",
    )
    search_parser.add_argument("--model", default=None, help="LLM model override for retrieval")

    args = parser.parse_args()

    if args.command == "enrich":
        run_enrichment(
            data_dir=args.data_dir,
            output_path=args.output,
            provider=args.provider,
            model=args.model,
            hf_local=args.hf_local,
            force=args.force,
        )
    elif args.command == "build":
        build_catalog(
            catalog_dir=args.catalog_dir,
            enriched_path=args.enriched_path,
            embedding_model_name=args.embedding_model,
        )
    elif args.command == "search":
        results = search_columns(
            query=args.query,
            catalog_dir=args.catalog_dir,
            top_k=args.candidates,
            top_n=args.top,
            use_reranker=not args.no_rerank,
            use_llm_retrieval=args.llm_retrieval,
            llm_provider=args.provider,
            llm_model=args.model,
        )
        print_results(args.query, results)


if __name__ == "__main__":
    main()
