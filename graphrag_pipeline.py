import html
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
from dotenv import load_dotenv
from openai import OpenAI


EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"


@dataclass
class PipelineConfig:
    embedding_model: str = EMBEDDING_MODEL
    chat_model: str = CHAT_MODEL
    data_dir: Path = Path("data")
    artifact_dir: Path = Path("data/artifacts")
    top_k_flat: int = 5
    top_k_graph_chunks: int = 5
    graph_hops: int = 2


def load_config() -> PipelineConfig:
    load_dotenv()
    return PipelineConfig(
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", EMBEDDING_MODEL),
        chat_model=os.getenv("OPENAI_MODEL", CHAT_MODEL),
    )


def create_client() -> OpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing from .env")
    return OpenAI(api_key=api_key)


def normalize_whitespace(text: str) -> str:
    return " ".join((text or "").split())


def strip_html(value: str) -> str:
    text = html.unescape(value or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\xa0", " ")
    return normalize_whitespace(text)


def slugify(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return value or "item"


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def chunk_text(text: str, max_chars: int = 700, overlap: int = 120) -> list[str]:
    text = normalize_whitespace(text)
    if len(text) <= max_chars:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def batched(items: list, batch_size: int) -> list[list]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_json_response(text: str) -> dict:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def embed_texts(client: OpenAI, texts: list[str], model: str) -> list[list[float]]:
    if not texts:
        return []
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]


def extract_triples_for_text(client: OpenAI, model: str, text: str, title: str) -> dict:
    system_prompt = """
You extract entities and relations from short AI news snippets for a GraphRAG prototype.

Return only JSON:
{
  "entities": [{"name": "string", "type": "Company|Person|Product|Organization|Government|Topic|Event|Other"}],
  "triples": [
    {
      "subject": "string",
      "relation": "UPPER_SNAKE_CASE",
      "object": "string",
      "subject_type": "string",
      "object_type": "string"
    }
  ]
}

Rules:
- Extract only facts strongly supported by the text.
- Prefer 1 to 5 triples.
- Normalize relation names into concise uppercase snake case.
- If the text is too weak, return fewer triples rather than inventing facts.
""".strip()

    user_prompt = f"Title: {title}\nText: {text}"
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    output = response.output_text.strip()
    if not output:
        return {"entities": [], "triples": []}
    return parse_json_response(output)


def extract_query_entities(client: OpenAI, model: str, question: str) -> list[str]:
    system_prompt = """
Extract the main named entities from the user question.
Return only JSON: {"entities": ["string"]}.
Prefer companies, people, products, organizations, and government bodies.
""".strip()
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
    )
    output = response.output_text.strip()
    if not output:
        return []
    data = parse_json_response(output)
    return [normalize_whitespace(item) for item in data.get("entities", []) if item]


def answer_with_context(
    client: OpenAI,
    model: str,
    question: str,
    context_blocks: list[str],
    mode: str,
) -> str:
    context = "\n\n".join(context_blocks)
    system_prompt = f"""
You are answering benchmark questions for a {mode} retrieval system.
Use only the provided context.
If the context is insufficient, say "Insufficient context."
Keep the answer concise and factual.
""".strip()
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Question: {question}\n\nContext:\n{context}",
            },
        ],
    )
    return normalize_whitespace(response.output_text)


def judge_answer(
    client: OpenAI,
    model: str,
    question: str,
    expected_answer: str,
    predicted_answer: str,
) -> dict:
    system_prompt = """
You judge whether a predicted answer matches the expected answer for an evaluation benchmark.
Return only JSON:
{
  "is_correct": true,
  "score": 1.0,
  "reason": "short explanation"
}

Rules:
- Score from 0.0 to 1.0
- Treat semantically equivalent answers as correct
- Penalize hallucinations or unsupported additions
""".strip()
    user_prompt = (
        f"Question: {question}\n"
        f"Expected answer: {expected_answer}\n"
        f"Predicted answer: {predicted_answer}"
    )
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    output = response.output_text.strip()
    if not output:
        return {"is_correct": False, "score": 0.0, "reason": "Empty judge output"}
    return parse_json_response(output)


def judge_faithfulness(
    client: OpenAI,
    model: str,
    question: str,
    predicted_answer: str,
    context_blocks: list[str],
) -> dict:
    context = "\n\n".join(context_blocks)
    system_prompt = """
You judge whether an answer is faithful to the provided retrieval context.
Return only JSON:
{
  "is_faithful": true,
  "score": 1.0,
  "reason": "short explanation"
}

Rules:
- Score from 0.0 to 1.0
- Faithful means the answer is supported by the context and does not add unsupported claims
- If the answer says "Insufficient context." and the context is actually insufficient, that can be faithful
""".strip()
    user_prompt = (
        f"Question: {question}\n"
        f"Answer: {predicted_answer}\n\n"
        f"Context:\n{context}"
    )
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    output = response.output_text.strip()
    if not output:
        return {"is_faithful": False, "score": 0.0, "reason": "Empty judge output"}
    return parse_json_response(output)


def graph_to_node_link(graph: nx.MultiDiGraph) -> dict:
    return nx.node_link_data(graph)


def graph_from_node_link(payload: dict) -> nx.MultiDiGraph:
    return nx.node_link_graph(payload)
