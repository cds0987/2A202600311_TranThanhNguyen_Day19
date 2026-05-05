import csv
import json
import os
import random
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


SYSTEM_PROMPT = """
You create benchmark question-answer data for retrieval systems.

Return only valid JSON with this exact shape:
{
  "items": [
    {
      "question": "string",
      "answer": "string",
      "difficulty": "easy|medium|hard",
      "question_type": "factoid|comparison|multi_hop|timeline|entity_relation",
      "source_titles": ["string"],
      "evidence": ["string"]
    }
  ]
}

Requirements:
- Write high-quality benchmark questions answerable only from the provided article snippets.
- Avoid vague or opinion-based questions.
- Keep answers concise and factual.
- Use 1 to 3 source titles per item.
- Include 1 to 3 short evidence bullets copied or tightly paraphrased from the provided snippets.
- Prefer questions that test entity, relation, timeline, and comparison understanding.
- The answer must be fully supported by the provided snippets.
- Generate exactly the requested number of items.
""".strip()


def load_articles(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def choose_articles(articles: list[dict], count: int) -> list[dict]:
    rng = random.Random(19)
    if count >= len(articles):
        return articles[:]
    return rng.sample(articles, count)


def format_article_context(articles: list[dict]) -> str:
    lines: list[str] = []
    for idx, article in enumerate(articles, 1):
        summary = article.get("summary", "")
        lines.append(
            "\n".join(
                [
                    f"[Article {idx}]",
                    f"Title: {article.get('title', '')}",
                    f"Source: {article.get('source', '')}",
                    f"Published: {article.get('published_at', '')}",
                    f"Topic Query: {article.get('query', '')}",
                    f"URL: {article.get('url', '')}",
                    f"Snippet: {summary}",
                ]
            )
        )
    return "\n\n".join(lines)


def extract_json_payload(text: str) -> dict:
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


def request_batch(client: OpenAI, model: str, articles: list[dict], batch_size: int) -> list[dict]:
    user_prompt = f"""
Create exactly {batch_size} benchmark question-answer items from the article snippets below.

Use diverse question styles across the batch.
At least one item should require combining information across multiple articles if the snippets support it.

Article snippets:
{format_article_context(articles)}
""".strip()

    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    text = response.output_text.strip()
    if not text:
        raise ValueError(f"Model returned empty output. Raw response: {response.model_dump_json(indent=2)}")

    data = extract_json_payload(text)
    items = data["items"]
    if len(items) != batch_size:
        raise ValueError(f"Expected {batch_size} items, got {len(items)}")
    return items


def generate_benchmark(
    client: OpenAI,
    model: str,
    articles: list[dict],
    total_items: int = 20,
    articles_per_batch: int = 10,
    questions_per_batch: int = 5,
) -> list[dict]:
    selected_articles = choose_articles(articles, 40)
    all_items: list[dict] = []

    for start in range(0, min(len(selected_articles), 40), articles_per_batch):
        if len(all_items) >= total_items:
            break

        article_batch = selected_articles[start : start + articles_per_batch]
        remaining = total_items - len(all_items)
        current_batch_size = min(questions_per_batch, remaining)
        batch_items = request_batch(client, model, article_batch, current_batch_size)
        all_items.extend(batch_items)

    if len(all_items) != total_items:
        raise ValueError(f"Expected {total_items} total items, got {len(all_items)}")

    for idx, item in enumerate(all_items, 1):
        item["id"] = f"qa_{idx:02d}"

    return all_items


def write_outputs(items: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "benchmark_qa.json"
    json_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    jsonl_path = output_dir / "benchmark_qa.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    csv_path = output_dir / "benchmark_qa.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "question",
                "answer",
                "difficulty",
                "question_type",
                "source_titles",
                "evidence",
            ],
        )
        writer.writeheader()
        for item in items:
            writer.writerow(
                {
                    **item,
                    "source_titles": " | ".join(item.get("source_titles", [])),
                    "evidence": " | ".join(item.get("evidence", [])),
                }
            )


def main() -> int:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    article_path = Path("data/ai_articles.json")
    output_dir = Path("data")

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing from .env")
    if not article_path.exists():
        raise FileNotFoundError(f"Missing article corpus: {article_path}")

    total_items = 20
    if len(sys.argv) > 1:
        total_items = int(sys.argv[1])

    articles = load_articles(article_path)
    client = OpenAI(api_key=api_key)
    items = generate_benchmark(client, model, articles, total_items=total_items)
    write_outputs(items, output_dir)

    print(f"Generated {len(items)} benchmark QA items in {output_dir}.")
    print(f"Model: {model}")
    print(f"First question: {items[0]['question']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
