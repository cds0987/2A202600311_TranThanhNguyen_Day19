import re
from statistics import mean

from evaluate_systems import retrieve_flat, retrieve_graph
from graphrag_pipeline import (
    create_client,
    embed_texts,
    graph_from_node_link,
    judge_faithfulness,
    load_config,
    load_json,
)


def normalize_title(title: str) -> str:
    title = title.lower().strip()
    title = re.sub(r"\s*-\s*[^-]+$", "", title)
    title = re.sub(r"[^a-z0-9]+", " ", title)
    return " ".join(title.split())


def split_titles(raw: str) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split("|") if part.strip()]


def title_match(a: str, b: str) -> bool:
    na = normalize_title(a)
    nb = normalize_title(b)
    return na == nb or na in nb or nb in na


def source_recall_at_k(gold_titles: list[str], retrieved_titles: list[str]) -> float:
    if not gold_titles:
        return 0.0
    matched = 0
    for gold in gold_titles:
        if any(title_match(gold, ret) for ret in retrieved_titles):
            matched += 1
    return matched / len(gold_titles)


def coverage(answer: str) -> float:
    return 0.0 if answer.strip().lower() == "insufficient context." else 1.0


def safe_mean(values: list[float]) -> float:
    return mean(values) if values else 0.0


def build_markdown_report(summary: dict, per_question: list[dict]) -> str:
    lines = [
        "# GraphRAG Evaluation Report",
        "",
        "## Setup",
        "",
        "- Corpus: 100 AI news articles cleaned from RSS metadata/snippets",
        "- Embedding model: `text-embedding-3-small`",
        "- LLM for extraction, answering, and judging: `gpt-4o-mini`",
        "- Graph store: `NetworkX`",
        "- Benchmark size: 20 questions",
        "",
        "## Metrics",
        "",
        "| Metric | Flat RAG | GraphRAG |",
        "|---|---:|---:|",
        f"| Accuracy | {summary['flat_accuracy']:.3f} | {summary['graph_accuracy']:.3f} |",
        f"| Mean semantic score | {summary['flat_mean_score']:.3f} | {summary['graph_mean_score']:.3f} |",
        f"| Source recall@5 | {summary['flat_source_recall']:.3f} | {summary['graph_source_recall']:.3f} |",
        f"| Faithfulness | {summary['flat_faithfulness']:.3f} | {summary['graph_faithfulness']:.3f} |",
        f"| Answer coverage | {summary['flat_coverage']:.3f} | {summary['graph_coverage']:.3f} |",
        "",
        "## Interpretation",
        "",
        f"- GraphRAG improved mean answer score by `{summary['graph_mean_score'] - summary['flat_mean_score']:.3f}`.",
        f"- GraphRAG changed accuracy from `{summary['flat_accuracy']:.3f}` to `{summary['graph_accuracy']:.3f}` on this benchmark.",
        f"- GraphRAG changed retrieval source recall@5 from `{summary['flat_source_recall']:.3f}` to `{summary['graph_source_recall']:.3f}`.",
        f"- GraphRAG changed faithfulness from `{summary['flat_faithfulness']:.3f}` to `{summary['graph_faithfulness']:.3f}`.",
        "",
        "## Notes",
        "",
        "- Accuracy here comes from LLM-based semantic judging against the expected answer.",
        "- Source recall@5 checks whether retrieved titles overlap the benchmark's gold source titles using normalized fuzzy title matching.",
        "- Faithfulness is LLM-judged support of the final answer against the retrieved context.",
        "- Because the corpus is based on RSS titles/snippets rather than full article text, all metrics should be treated as first-pass prototype measurements.",
        "",
        "## Per-Question Highlights",
        "",
        "| ID | Flat Score | Graph Score | Better System |",
        "|---|---:|---:|---|",
    ]

    for item in per_question:
        if item["graph_score"] > item["flat_score"]:
            better = "GraphRAG"
        elif item["flat_score"] > item["graph_score"]:
            better = "Flat RAG"
        else:
            better = "Tie"
        lines.append(
            f"| {item['id']} | {item['flat_score']:.3f} | {item['graph_score']:.3f} | {better} |"
        )

    lines.extend(
        [
            "",
            "## Recommendations",
            "",
            "- Enrich the corpus with fuller article text before re-running the benchmark.",
            "- Regenerate the 20 QA pairs after corpus enrichment so the gold answers are less title-driven.",
            "- Add chunk-level provenance to the benchmark so recall can be measured more strictly than title overlap.",
            "- Consider relation filtering and node deduplication in the graph builder to improve GraphRAG precision.",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    config = load_config()
    client = create_client()
    benchmark = load_json(config.data_dir / "benchmark_qa.json")
    results = load_json(config.data_dir / "evaluation_results.json")
    chunks = load_json(config.artifact_dir / "chunks.json")
    graph = graph_from_node_link(load_json(config.artifact_dir / "graph.json"))

    benchmark_by_id = {item["id"]: item for item in benchmark}

    flat_source_recalls = []
    graph_source_recalls = []
    flat_faithfulness_scores = []
    graph_faithfulness_scores = []
    enriched_rows = []

    for row in results:
        bench = benchmark_by_id[row["id"]]
        gold_titles = bench.get("source_titles", [])

        flat_titles = split_titles(row.get("flat_titles", ""))
        graph_titles = split_titles(row.get("graph_titles", ""))
        flat_source_recalls.append(source_recall_at_k(gold_titles, flat_titles))
        graph_source_recalls.append(source_recall_at_k(gold_titles, graph_titles))

        question = row["question"]
        query_embedding = embed_texts(client, [question], model=config.embedding_model)[0]

        flat_chunks = retrieve_flat(question, chunks, query_embedding, config.top_k_flat)
        flat_context = [f"Title: {c['title']}\nText: {c['text']}" for c in flat_chunks]
        flat_faith = judge_faithfulness(
            client, config.chat_model, question, row["flat_answer"], flat_context
        )

        graph_context, graph_chunks = retrieve_graph(question, chunks, graph, client, config)
        graph_faith = judge_faithfulness(
            client, config.chat_model, question, row["graph_answer"], graph_context
        )

        flat_faithfulness_scores.append(float(flat_faith.get("score", 0.0)))
        graph_faithfulness_scores.append(float(graph_faith.get("score", 0.0)))

        enriched_rows.append(
            {
                **row,
                "flat_source_recall": flat_source_recalls[-1],
                "graph_source_recall": graph_source_recalls[-1],
                "flat_faithfulness": float(flat_faith.get("score", 0.0)),
                "graph_faithfulness": float(graph_faith.get("score", 0.0)),
                "flat_faith_reason": flat_faith.get("reason", ""),
                "graph_faith_reason": graph_faith.get("reason", ""),
            }
        )

    summary = {
        "flat_accuracy": sum(1 for r in results if r["flat_correct"]) / len(results),
        "graph_accuracy": sum(1 for r in results if r["graph_correct"]) / len(results),
        "flat_mean_score": safe_mean([float(r["flat_score"]) for r in results]),
        "graph_mean_score": safe_mean([float(r["graph_score"]) for r in results]),
        "flat_source_recall": safe_mean(flat_source_recalls),
        "graph_source_recall": safe_mean(graph_source_recalls),
        "flat_faithfulness": safe_mean(flat_faithfulness_scores),
        "graph_faithfulness": safe_mean(graph_faithfulness_scores),
        "flat_coverage": safe_mean([coverage(r["flat_answer"]) for r in results]),
        "graph_coverage": safe_mean([coverage(r["graph_answer"]) for r in results]),
    }

    load_config().data_dir.mkdir(parents=True, exist_ok=True)
    from graphrag_pipeline import save_json

    save_json(config.data_dir / "metrics_summary.json", summary)
    save_json(config.data_dir / "evaluation_results_detailed.json", enriched_rows)
    report = build_markdown_report(summary, enriched_rows)
    (config.data_dir / "evaluation_report.md").write_text(report, encoding="utf-8")

    print("Saved metrics summary to data/metrics_summary.json")
    print("Saved detailed results to data/evaluation_results_detailed.json")
    print("Saved markdown report to data/evaluation_report.md")
    print(
        "Metrics: "
        f"accuracy flat={summary['flat_accuracy']:.3f}, graph={summary['graph_accuracy']:.3f}; "
        f"faithfulness flat={summary['flat_faithfulness']:.3f}, graph={summary['graph_faithfulness']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
