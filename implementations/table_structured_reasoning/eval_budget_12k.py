#!/usr/bin/env python3
"""Compare downstream numeric answer accuracy for plain vs. table_aware at a 12,000-character budget."""

import json
import os
from pathlib import Path

from aieng.advanced_rag.cache.paths import root as cache_root
from aieng.advanced_rag.corpora.financebench import load_queries
from aieng.advanced_rag.evaluation.multihop import mcnemar_exact, paired_bootstrap
from numeric_answers import question_scale, reference_quantity, score_numeric
from openai import OpenAI


BUDGET_CHARS = 12_000
MAX_CHUNK_CHARS = 1200
READER_MODEL = "Qwen3_6-35B-A3B"  # or "gemini-3.5-flash-lite"


def load_latest_contexts(strategy: str, max_chars: int = MAX_CHUNK_CHARS) -> dict:
    """Load the cached depth-50 dense contexts written by paired_retrieval.py."""
    ctx_dir = Path(cache_root()) / "ri3" / "contexts"
    matches = sorted(ctx_dir.glob(f"{strategy}-dense-c{max_chars}-*.json"))
    if not matches:
        raise FileNotFoundError(
            f"No cached contexts for {strategy}. Run `python paired_retrieval.py run --strategy {strategy}` first."
        )
    return json.loads(matches[-1].read_text(encoding="utf-8"))


def pack_budget_context(ranked_chunks: list[dict], budget: int = BUDGET_CHARS) -> tuple[str, int]:
    """Select whole chunks in rank order until adding the next chunk would exceed `budget`."""
    selected = []
    spent = 0
    for item in ranked_chunks:
        text = item["text"]
        if spent + len(text) > budget:
            break
        selected.append(text)
        spent += len(text)
    return "\n\n---\n\n".join(selected), len(selected)


def ask_reader(client: OpenAI, model: str, question: str, context: str) -> str:
    """Query the reader model using the same ANSWER: format expected by numeric_answers.py."""
    prompt = (
        "Answer the financial question using ONLY the filing excerpts below. "
        "If the excerpts do not contain enough information, end with `ANSWER: NOT STATED`. "
        "Otherwise show brief work and end with a single line `ANSWER: <value with unit>`.\n\n"
        f"Excerpts:\n{context}\n\nQuestion: {question}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return resp.choices[0].message.content or ""


def main() -> None:
    # Uses the standard OpenAI-compatible proxy environment variables configured in your bootcamp setup
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        base_url=os.environ.get("OPENAI_BASE_URL"),
    )

    contexts = {s: load_latest_contexts(s) for s in ("plain", "table_aware")}
    numeric_queries = [q for q in load_queries() if reference_quantity(q.answer) is not None]
    print(
        f"Evaluating {len(numeric_queries)} numeric questions at budget={BUDGET_CHARS:,} chars using {READER_MODEL}...\n"
    )

    hits = {"plain": [], "table_aware": []}
    chunk_counts = {"plain": [], "table_aware": []}

    for q in numeric_queries:
        ref = reference_quantity(q.answer)
        unit = question_scale(q.question)
        for strategy in ("plain", "table_aware"):
            ranked = contexts[strategy]["queries"][q.query_id]
            ctx_text, n_chunks = pack_budget_context(ranked, budget=BUDGET_CHARS)
            reply = ask_reader(client, READER_MODEL, q.question, ctx_text)
            verdict = score_numeric(reply, ref, unit=unit)
            hits[strategy].append(verdict.verdict == "correct")
            chunk_counts[strategy].append(n_chunks)

    n = len(numeric_queries)
    plain_correct = sum(hits["plain"])
    aware_correct = sum(hits["table_aware"])
    test = mcnemar_exact(hits["plain"], hits["table_aware"])
    boot = paired_bootstrap(
        [float(x) for x in hits["table_aware"]],
        [float(x) for x in hits["plain"]],
        samples=10_000,
        seed=0,
    )

    print(
        f"plain       (<=12k chars, avg {sum(chunk_counts['plain']) / n:.1f} chunks): {plain_correct}/{n} ({plain_correct / n:.1%})"
    )
    print(
        f"table_aware (<=12k chars, avg {sum(chunk_counts['table_aware']) / n:.1f} chunks): {aware_correct}/{n} ({aware_correct / n:.1%})"
    )
    print(f"Only plain correct: {test.only_a} | Only table_aware correct: {test.only_b}")
    print(
        f"Difference (table_aware - plain): {boot.mean_difference:+.3f} "
        f"[{boot.low:+.3f}, {boot.high:+.3f}], McNemar p = {test.p_value:.3f}"
    )


if __name__ == "__main__":
    main()
