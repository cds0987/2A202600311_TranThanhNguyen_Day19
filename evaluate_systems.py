import csv
from collections import deque

from graphrag_pipeline import (
    answer_with_context,
    cosine_similarity,
    create_client,
    embed_texts,
    extract_query_entities,
    graph_from_node_link,
    judge_answer,
    load_config,
    load_json,
    normalize_whitespace,
    save_json,
)


def retrieve_flat(question: str, chunks: list[dict], query_embedding: list[float], top_k: int) -> list[dict]:
    scored = []
    for chunk in chunks:
        score = cosine_similarity(query_embedding, chunk["embedding"])
        scored.append({**chunk, "score": score})
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def find_seed_nodes(question: str, question_entities: list[str], graph_nodes: list[str]) -> list[str]:
    normalized_question = question.lower()
    seeds = []
    for node in graph_nodes:
        node_lower = node.lower()
        if node_lower in normalized_question:
            seeds.append(node)
            continue
        for entity in question_entities:
            entity_lower = entity.lower()
            if entity_lower and (entity_lower in node_lower or node_lower in entity_lower):
                seeds.append(node)
                break
    return list(dict.fromkeys(seeds))


def traverse_graph(graph, seed_nodes: list[str], max_hops: int) -> tuple[set[str], list[dict]]:
    visited = set(seed_nodes)
    queue = deque((node, 0) for node in seed_nodes)
    collected_edges = []

    while queue:
        current, depth = queue.popleft()
        if depth >= max_hops:
            continue

        for _, neighbor, edge_data in graph.out_edges(current, data=True):
            collected_edges.append(
                {
                    "subject": current,
                    "relation": edge_data.get("relation", ""),
                    "object": neighbor,
                    "chunk_id": edge_data.get("chunk_id", ""),
                    "title": edge_data.get("title", ""),
                }
            )
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))

        for neighbor, _, edge_data in graph.in_edges(current, data=True):
            collected_edges.append(
                {
                    "subject": neighbor,
                    "relation": edge_data.get("relation", ""),
                    "object": current,
                    "chunk_id": edge_data.get("chunk_id", ""),
                    "title": edge_data.get("title", ""),
                }
            )
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))

    unique_edges = []
    seen = set()
    for edge in collected_edges:
        key = (edge["subject"], edge["relation"], edge["object"], edge["chunk_id"])
        if key not in seen:
            seen.add(key)
            unique_edges.append(edge)

    return visited, unique_edges


def retrieve_graph(question: str, chunks: list[dict], graph, client, config) -> tuple[list[str], list[dict]]:
    query_embedding = embed_texts(client, [question], model=config.embedding_model)[0]
    question_entities = extract_query_entities(client, config.chat_model, question)
    seed_nodes = find_seed_nodes(question, question_entities, list(graph.nodes))
    visited_nodes, graph_edges = traverse_graph(graph, seed_nodes, config.graph_hops) if seed_nodes else (set(), [])

    chunk_lookup = {chunk["chunk_id"]: chunk for chunk in chunks}
    chunk_ids = [edge["chunk_id"] for edge in graph_edges if edge.get("chunk_id") in chunk_lookup]
    unique_chunk_ids = list(dict.fromkeys(chunk_ids))
    candidate_chunks = [chunk_lookup[chunk_id] for chunk_id in unique_chunk_ids]

    if not candidate_chunks:
        candidate_chunks = retrieve_flat(question, chunks, query_embedding, config.top_k_graph_chunks)
    else:
        rescored = []
        for chunk in candidate_chunks:
            rescored.append(
                {
                    **chunk,
                    "score": cosine_similarity(query_embedding, chunk["embedding"]),
                }
            )
        rescored.sort(key=lambda item: item["score"], reverse=True)
        candidate_chunks = rescored[: config.top_k_graph_chunks]

    graph_facts = [
        f"{edge['subject']} --{edge['relation']}--> {edge['object']}"
        for edge in graph_edges[:10]
    ]
    chunk_context = [
        f"Title: {chunk['title']}\nText: {chunk['text']}"
        for chunk in candidate_chunks
    ]
    context_blocks = []
    if seed_nodes:
        context_blocks.append(f"Seed entities: {', '.join(seed_nodes)}")
    if visited_nodes:
        context_blocks.append(f"Visited nodes: {', '.join(sorted(visited_nodes))}")
    if graph_facts:
        context_blocks.append("Graph facts:\n" + "\n".join(graph_facts))
    context_blocks.extend(chunk_context)
    return context_blocks, candidate_chunks


def main() -> int:
    config = load_config()
    client = create_client()
    benchmark = load_json(config.data_dir / "benchmark_qa.json")
    chunks = load_json(config.artifact_dir / "chunks.json")
    graph = graph_from_node_link(load_json(config.artifact_dir / "graph.json"))

    results = []
    for item in benchmark:
        question = normalize_whitespace(item["question"])
        expected = normalize_whitespace(item["answer"])

        query_embedding = embed_texts(client, [question], model=config.embedding_model)[0]

        flat_chunks = retrieve_flat(question, chunks, query_embedding, config.top_k_flat)
        flat_context = [
            f"Title: {chunk['title']}\nText: {chunk['text']}"
            for chunk in flat_chunks
        ]
        flat_answer = answer_with_context(client, config.chat_model, question, flat_context, "Flat RAG")
        flat_judgment = judge_answer(client, config.chat_model, question, expected, flat_answer)

        graph_context, graph_chunks = retrieve_graph(question, chunks, graph, client, config)
        graph_answer = answer_with_context(client, config.chat_model, question, graph_context, "GraphRAG")
        graph_judgment = judge_answer(client, config.chat_model, question, expected, graph_answer)

        results.append(
            {
                "id": item["id"],
                "question": question,
                "expected_answer": expected,
                "flat_answer": flat_answer,
                "flat_score": graph_safe_float(flat_judgment.get("score", 0.0)),
                "flat_correct": bool(flat_judgment.get("is_correct", False)),
                "flat_reason": flat_judgment.get("reason", ""),
                "graph_answer": graph_answer,
                "graph_score": graph_safe_float(graph_judgment.get("score", 0.0)),
                "graph_correct": bool(graph_judgment.get("is_correct", False)),
                "graph_reason": graph_judgment.get("reason", ""),
                "question_type": item.get("question_type", ""),
                "difficulty": item.get("difficulty", ""),
                "flat_titles": " | ".join(chunk["title"] for chunk in flat_chunks),
                "graph_titles": " | ".join(chunk["title"] for chunk in graph_chunks),
            }
        )

    save_json(config.data_dir / "evaluation_results.json", results)
    with (config.data_dir / "evaluation_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    flat_avg = sum(item["flat_score"] for item in results) / len(results)
    graph_avg = sum(item["graph_score"] for item in results) / len(results)
    print(f"Saved evaluation for {len(results)} questions")
    print(f"Flat RAG average score: {flat_avg:.3f}")
    print(f"GraphRAG average score: {graph_avg:.3f}")
    return 0


def graph_safe_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


if __name__ == "__main__":
    raise SystemExit(main())
