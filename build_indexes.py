from graphrag_pipeline import (
    chunk_text,
    create_client,
    embed_texts,
    extract_triples_for_text,
    graph_to_node_link,
    load_config,
    load_json,
    save_json,
)
import networkx as nx
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def rebuild_graph_from_extractions(chunks: list[dict], extractions: list[dict]) -> tuple[nx.MultiDiGraph, list[dict]]:
    graph = nx.MultiDiGraph()
    triples = []
    chunk_lookup = {chunk["chunk_id"]: chunk for chunk in chunks}

    for record in extractions:
        chunk = chunk_lookup.get(record["chunk_id"])
        if not chunk:
            continue
        extracted = record.get("extracted", {})

        for entity in extracted.get("entities", []):
            name = entity.get("name", "").strip()
            entity_type = entity.get("type", "Other").strip() or "Other"
            if not name:
                continue
            if not graph.has_node(name):
                graph.add_node(name, type=entity_type)
            elif entity_type != "Other" and graph.nodes[name].get("type") == "Other":
                graph.nodes[name]["type"] = entity_type

        for triple in extracted.get("triples", []):
            subject = triple.get("subject", "").strip()
            relation = triple.get("relation", "").strip()
            obj = triple.get("object", "").strip()
            subject_type = triple.get("subject_type", "Other").strip() or "Other"
            object_type = triple.get("object_type", "Other").strip() or "Other"
            if not subject or not relation or not obj:
                continue

            if not graph.has_node(subject):
                graph.add_node(subject, type=subject_type)
            if not graph.has_node(obj):
                graph.add_node(obj, type=object_type)

            graph.add_edge(
                subject,
                obj,
                relation=relation,
                chunk_id=chunk["chunk_id"],
                doc_id=chunk["doc_id"],
                title=chunk["title"],
            )
            triples.append(
                {
                    "subject": subject,
                    "relation": relation,
                    "object": obj,
                    "subject_type": subject_type,
                    "object_type": object_type,
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                }
            )

    return graph, triples


def main() -> int:
    config = load_config()
    client = create_client()
    corpus = load_json(config.data_dir / "corpus.json")
    extraction_cache_path = config.artifact_dir / "extractions.jsonl"

    chunks_path = config.artifact_dir / "chunks.json"
    if chunks_path.exists():
        chunks = load_json(chunks_path)
    else:
        chunks = []
        for doc in corpus:
            text_chunks = chunk_text(doc["text"])
            if not text_chunks:
                continue
            for idx, chunk in enumerate(text_chunks, 1):
                chunks.append(
                    {
                        "chunk_id": f"{doc['doc_id']}_chunk_{idx:02d}",
                        "doc_id": doc["doc_id"],
                        "title": doc["title"],
                        "source": doc["source"],
                        "published_at": doc["published_at"],
                        "url": doc["url"],
                        "text": chunk,
                    }
                )

        embeddings = embed_texts(
            client,
            [chunk["text"] for chunk in chunks],
            model=config.embedding_model,
        )
        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding

        save_json(chunks_path, chunks)

    cached_extractions = load_jsonl(extraction_cache_path)
    completed_chunk_ids = {record["chunk_id"] for record in cached_extractions}
    remaining_chunks = [chunk for chunk in chunks if chunk["chunk_id"] not in completed_chunk_ids]

    for index, chunk in enumerate(remaining_chunks, 1):
        extracted = extract_triples_for_text(
            client=client,
            model=config.chat_model,
            text=chunk["text"],
            title=chunk["title"],
        )
        append_jsonl(
            extraction_cache_path,
            {
                "chunk_id": chunk["chunk_id"],
                "extracted": extracted,
            },
        )
        if index % 10 == 0:
            print(f"Extracted triples for {index}/{len(remaining_chunks)} remaining chunks")

    all_extractions = load_jsonl(extraction_cache_path)
    graph, triples = rebuild_graph_from_extractions(chunks, all_extractions)

    save_json(config.artifact_dir / "triples.json", triples)
    save_json(config.artifact_dir / "graph.json", graph_to_node_link(graph))

    print(f"Saved {len(chunks)} chunks to {chunks_path}")
    print(f"Saved {len(triples)} triples to {config.artifact_dir / 'triples.json'}")
    print(
        f"Graph nodes={graph.number_of_nodes()} edges={graph.number_of_edges()} "
        f"saved to {config.artifact_dir / 'graph.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
