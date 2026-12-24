# Milestone 2: hybrid retrieval and reranking

**Goal:** `rag-search "question"` returns the best chunks with their file and page, and a comparison shows
what each retrieval step adds.

## Files
| File | Responsibility |
|---|---|
| `retrieval/keyword.py` | `KeywordIndex(documents).search(query, k) -> list[str]`, BM25 over chunk text |
| `retrieval/fusion.py` | `reciprocal_rank_fusion(rankings) -> list[str]` |
| `retrieval/retriever.py` | `Retriever.search(query, mode, top_k) -> list[SearchResult]` |
| `retrieval/cli.py` | `rag-search` command |
| `providers.py` | `LocalReranker.score(query, texts) -> list[float]` |
| `evaluation/retrieval_questions.json` | Questions with the pages that answer them |
| `evaluation/compare_retrieval.py` | Hit@1, Hit@5, MRR@10 and time for each mode |

## Tasks (test first)
- [x] Keyword search that keeps references such as `38(h)` and `FIN-2020-A008` searchable
- [x] Rank fusion
- [x] Retriever with four modes: vector, keyword, hybrid, reranked
- [x] Command line
- [x] Labelled questions, written before any results were seen, plus reference lookups added after
- [x] Comparison on the sample documents

## Failure cases with tests
- An empty index or empty question gives a clear error
- A question with no matching keywords still works through vector search
- A question of only common words does not break keyword search
- Every labelled page really contains the answer
