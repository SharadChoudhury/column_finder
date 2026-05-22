"""
Hugging Face Spaces entrypoint — Gradio UI for semantic column search.

Pre-build the catalog locally before deploying:
  python semantic_column_finder.py enrich
  python semantic_column_finder.py build

Then commit catalog/ into the Space repo.
"""

from __future__ import annotations

import gradio as gr

from semantic_column_finder import search_columns

GUIDE = """
## What this tool does

You describe a banking data concept in plain English (e.g. *customer account relationship type*).
The tool searches a pre-built catalog of cryptic column names (`rel_typ_cd`, `od_lmt_amt`, …) across
sample core-banking tables and returns the best-matching columns with expanded names, meanings, and sample values.

Search combines **embeddings**, **keyword match**, **fuzzy name match**, and an **abbreviation glossary**
(`synonyms.json`). No database connection — results come from offline-enriched metadata in `catalog/`.

---

## How to search

1. Enter a natural-language **search query** (be specific about *what kind of value* you need: code, id, amount, date, flag).
2. Set **Results** to how many top matches you want (1–10).
3. Choose retrieval options below, then click **Search** or press Enter.

---

## When to toggle each option

### LLM retrieval (recommended: **on**)

| Setting | Use when |
|--------|----------|
| **On** | Ambiguous or multi-word queries; you care about **value type** (e.g. relationship *type code* OWN/JOINT vs customer *id*). The LLM interprets your question, expands search terms, boosts likely tables/columns, and reranks candidates using sample values. Requires `OPENAI_API_KEY` (or `HF_TOKEN`) in `.env`. Slightly slower; more precise. |
| **Off** | Fast, fully local search; good for simple, obvious terms (e.g. *account balance*). No API key needed. May rank foreign-key ids above code columns when the query mentions "customer" or "account". |

### Cross-encoder reranking (use only when LLM retrieval is **off**)

| Setting | Use when |
|--------|----------|
| **On** | LLM retrieval is off but you still want a second-pass relevance sort using a local neural reranker. Slower than hybrid-only; no API key. |
| **Off** | Default pairing with LLM retrieval on (reranking is handled by the LLM step). Also fine for quick hybrid-only browsing. |

**Tip:** Leave **LLM retrieval on** and **Cross-encoder reranking off** for most queries. Turn on cross-encoder only if you disabled LLM retrieval and results still feel noisy.

---

## Reading results

Each hit shows `table.column`, expanded name, business meaning, synonyms, **sample values**, and **why matched**.
With LLM retrieval, the first line summarizes what the model understood you were looking for.
"""


def run_search(
    query: str,
    top_n: int,
    use_reranker: bool,
    use_llm_retrieval: bool,
) -> str:
    query = (query or "").strip()
    if not query:
        return "Enter a natural-language query (e.g. *customer spending limit*)."

    try:
        results = search_columns(
            query=query,
            top_k=30 if use_llm_retrieval else 20,
            top_n=int(top_n),
            use_reranker=use_reranker and not use_llm_retrieval,
            use_llm_retrieval=use_llm_retrieval,
        )
    except FileNotFoundError as exc:
        return (
            f"**Catalog not found.**\n\n{exc}\n\n"
            "Build locally, commit `catalog/`, and redeploy the Space."
        )

    if not results:
        return "No matching columns found."

    intent_line = ""
    if results[0].get("query_intent"):
        intent_line = f"**LLM understood:** {results[0]['query_intent']}\n\n"

    blocks: list[str] = []
    for i, hit in enumerate(results, start=1):
        synonyms = ", ".join(hit.get("synonyms", [])[:6])
        samples = ", ".join(hit.get("sample_values", [])[:5])
        breakdown = ", ".join(
            f"{k}={v}" for k, v in hit.get("score_breakdown", {}).items()
        )
        blocks.append(
            f"### #{i} `{hit['table']}.{hit['column']}` — score {hit['score']}\n"
            f"- **Expanded:** {hit['expanded_name']}\n"
            f"- **Meaning:** {hit['business_meaning']}\n"
            f"- **Synonyms:** {synonyms or '—'}\n"
            f"- **Samples:** {samples or '—'}\n"
            f"- **Why matched:** {hit['why_matched']}\n"
            f"- **Scores:** {breakdown or '—'}"
        )

    return intent_line + "\n\n".join(blocks)


demo = gr.Blocks(title="Banking Semantic Column Finder")
with demo:
    gr.Markdown("# Banking Semantic Column Finder")
    with gr.Accordion("Guide — what this tool does & when to use each option", open=True):
        gr.Markdown(GUIDE)

    with gr.Row():
        query_in = gr.Textbox(
            label="Search query",
            placeholder='e.g. "customer account relationship type"',
            scale=3,
        )
        top_n = gr.Slider(1, 10, value=5, step=1, label="Results", scale=1)
    with gr.Row():
        use_llm_retrieval = gr.Checkbox(
            label="LLM retrieval",
            value=True,
            info="Interpret query + rerank by value type (needs API key in .env)",
        )
        use_reranker = gr.Checkbox(
            label="Cross-encoder reranking",
            value=False,
            info="Local reranker; use when LLM retrieval is off",
        )
    search_btn = gr.Button("Search", variant="primary")
    output = gr.Markdown(label="Results")

    search_btn.click(
        run_search,
        [query_in, top_n, use_reranker, use_llm_retrieval],
        output,
    )
    query_in.submit(
        run_search,
        [query_in, top_n, use_reranker, use_llm_retrieval],
        output,
    )

demo.launch()
