# GraphRAG Evaluation Report

## Setup

- Corpus: 100 AI news articles cleaned from RSS metadata/snippets
- Embedding model: `text-embedding-3-small`
- LLM for extraction, answering, and judging: `gpt-4o-mini`
- Graph store: `NetworkX`
- Benchmark size: 20 questions

## Metrics

| Metric | Flat RAG | GraphRAG |
|---|---:|---:|
| Accuracy | 0.500 | 0.400 |
| Mean semantic score | 0.495 | 0.550 |
| Source recall@5 | 0.842 | 0.892 |
| Faithfulness | 0.950 | 1.000 |
| Answer coverage | 0.600 | 0.900 |

## Interpretation

- GraphRAG improved mean answer score by `0.055`.
- GraphRAG changed accuracy from `0.500` to `0.400` on this benchmark.
- GraphRAG changed retrieval source recall@5 from `0.842` to `0.892`.
- GraphRAG changed faithfulness from `0.950` to `1.000`.

## Notes

- Accuracy here comes from LLM-based semantic judging against the expected answer.
- Source recall@5 checks whether retrieved titles overlap the benchmark's gold source titles using normalized fuzzy title matching.
- Faithfulness is LLM-judged support of the final answer against the retrieved context.
- Because the corpus is based on RSS titles/snippets rather than full article text, all metrics should be treated as first-pass prototype measurements.

## Per-Question Highlights

| ID | Flat Score | Graph Score | Better System |
|---|---:|---:|---|
| qa_01 | 1.000 | 1.000 | Tie |
| qa_02 | 0.900 | 0.500 | Flat RAG |
| qa_03 | 0.000 | 0.000 | Tie |
| qa_04 | 1.000 | 0.500 | Flat RAG |
| qa_05 | 1.000 | 0.500 | Flat RAG |
| qa_06 | 1.000 | 1.000 | Tie |
| qa_07 | 0.000 | 0.000 | Tie |
| qa_08 | 0.000 | 0.000 | Tie |
| qa_09 | 1.000 | 1.000 | Tie |
| qa_10 | 1.000 | 1.000 | Tie |
| qa_11 | 1.000 | 1.000 | Tie |
| qa_12 | 1.000 | 1.000 | Tie |
| qa_13 | 1.000 | 1.000 | Tie |
| qa_14 | 0.000 | 0.500 | GraphRAG |
| qa_15 | 0.000 | 0.500 | GraphRAG |
| qa_16 | 0.000 | 0.000 | Tie |
| qa_17 | 0.000 | 0.000 | Tie |
| qa_18 | 0.000 | 0.000 | Tie |
| qa_19 | 0.000 | 0.500 | GraphRAG |
| qa_20 | 0.000 | 1.000 | GraphRAG |

## Recommendations

- Enrich the corpus with fuller article text before re-running the benchmark.
- Regenerate the 20 QA pairs after corpus enrichment so the gold answers are less title-driven.
- Add chunk-level provenance to the benchmark so recall can be measured more strictly than title overlap.
- Consider relation filtering and node deduplication in the graph builder to improve GraphRAG precision.