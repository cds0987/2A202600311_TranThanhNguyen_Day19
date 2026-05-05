from graphrag_pipeline import load_config, load_json, normalize_whitespace, save_json, slugify, strip_html


def main() -> int:
    config = load_config()
    raw_articles = load_json(config.data_dir / "ai_articles.json")

    corpus = []
    for idx, article in enumerate(raw_articles, 1):
        title = normalize_whitespace(article.get("title", ""))
        source = normalize_whitespace(article.get("source", ""))
        published_at = normalize_whitespace(article.get("published_at", ""))
        query = normalize_whitespace(article.get("query", ""))
        raw_summary = article.get("summary", "")
        clean_summary = strip_html(raw_summary)

        article_text = normalize_whitespace(
            " ".join(
                part
                for part in [
                    title,
                    f"Source: {source}." if source else "",
                    f"Published: {published_at}." if published_at else "",
                    f"Topic: {query}." if query else "",
                    clean_summary,
                ]
                if part
            )
        )

        corpus.append(
            {
                "doc_id": f"article_{idx:03d}_{slugify(title)[:48]}",
                "title": title,
                "source": source,
                "published_at": published_at,
                "query": query,
                "url": article.get("url", ""),
                "clean_summary": clean_summary,
                "text": article_text,
            }
        )

    save_json(config.data_dir / "corpus.json", corpus)
    print(f"Saved {len(corpus)} cleaned articles to data/corpus.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
