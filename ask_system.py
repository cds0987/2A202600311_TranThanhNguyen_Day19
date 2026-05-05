import sys

from evaluate_systems import retrieve_flat, retrieve_graph
from graphrag_pipeline import (
    answer_with_context,
    create_client,
    embed_texts,
    graph_from_node_link,
    load_config,
    load_json,
)


def main() -> int:
    if len(sys.argv) < 3:
        print('Usage: python ask_system.py "flat|graph" "your question"')
        return 1

    mode = sys.argv[1].strip().lower()
    question = sys.argv[2].strip()
    if mode not in {"flat", "graph"}:
        print('Mode must be "flat" or "graph"')
        return 1

    config = load_config()
    client = create_client()
    chunks = load_json(config.artifact_dir / "chunks.json")
    query_embedding = embed_texts(client, [question], model=config.embedding_model)[0]

    if mode == "flat":
        selected_chunks = retrieve_flat(question, chunks, query_embedding, config.top_k_flat)
        context_blocks = [
            f"Title: {chunk['title']}\nText: {chunk['text']}"
            for chunk in selected_chunks
        ]
        answer = answer_with_context(client, config.chat_model, question, context_blocks, "Flat RAG")
    else:
        graph = graph_from_node_link(load_json(config.artifact_dir / "graph.json"))
        context_blocks, selected_chunks = retrieve_graph(question, chunks, graph, client, config)
        answer = answer_with_context(client, config.chat_model, question, context_blocks, "GraphRAG")

    print(f"Mode: {mode}")
    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print("Sources:")
    for chunk in selected_chunks:
        print(f"- {chunk['title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
