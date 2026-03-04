"""
faq_tools.py — Tools for the FAQ specialist agent.

Searches a local JSON knowledge base for policy and FAQ answers.
In production this would be replaced with a vector store (pgvector, Pinecone, etc.)
but a keyword search is sufficient to demonstrate the multi-agent pattern.

Concepts demonstrated:
  ✅ @tool with typed inputs and clear docstrings
  ✅ Simple in-memory search over structured JSON data
  ✅ Path resolution relative to this file so it works from any cwd
"""

import json
import os
from langchain_core.tools import tool

# Resolve path to data/faq.json relative to the project root
_HERE = os.path.dirname(os.path.abspath(__file__))
_FAQ_PATH = os.path.join(_HERE, "..", "..", "data", "faq.json")

# Load once at import time
with open(_FAQ_PATH, "r") as f:
    _FAQ_DATA: list[dict] = json.load(f)


@tool
def search_faq(query: str) -> str:
    """
    Search the FAQ and policy knowledge base for answers to customer questions.
    Accepts natural-language queries about shipping, returns, orders, payments,
    account management, and promotions.
    Returns up to 3 most relevant FAQ entries.
    """
    query_lower = query.lower()
    query_tokens = set(query_lower.split())

    scored: list[tuple[int, dict]] = []
    for entry in _FAQ_DATA:
        text = (entry["question"] + " " + entry["answer"] + " " + entry["category"]).lower()
        # Score = number of query tokens found in the FAQ text
        score = sum(1 for token in query_tokens if token in text)
        if score > 0:
            scored.append((score, entry))

    # Sort by score descending, return top 3
    scored.sort(key=lambda x: x[0], reverse=True)
    results = [entry for _, entry in scored[:3]]

    if not results:
        return "No FAQ entries found matching your query. Please escalate to a human agent."

    output = []
    for r in results:
        output.append(
            f"[{r['category'].upper()}] Q: {r['question']}\nA: {r['answer']}"
        )
    return "\n\n---\n\n".join(output)
