# RAG knowledge assistant

Question answering over documents with page citations, on AWS Bedrock or free local models.

**Status: in progress.** The app works end to end on local models. Docker and CI are not built yet.

| Milestone | State |
|---|---|
| 1. Ingestion: PDF, Markdown and text into ChromaDB | Done |
| 2. Hybrid search and reranking | Done |
| 3. Cited answers and "I don't know" | Done |
| 4. FastAPI and Streamlit | Done |
| 5. Evaluation | Done |
| 6. Docker and CI | Next |

## Run it

Needs [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if you do not have it, and
[Ollama](https://ollama.com/) for answers.

```bash
uv sync
uv run rag-ingest data/sample
uv run rag-search "What is a funnel account?"

ollama pull qwen3.5:4b
uv run rag-ask "What is a funnel account?"
```

The first runs download a 67 MB embedding model and an 80 MB reranking model. Run `rag-ingest` again and unchanged files are skipped.
The index is made to match the folder, so files you remove from it are removed from the index.

### Chat page

Start the API, then the page in a second terminal:

```bash
uv run rag-api
```
```bash
uv run streamlit run ui/app.py
```

Open http://localhost:8501. The API is at http://localhost:8100, with interactive docs at `/docs`.

| Endpoint | Returns |
|---|---|
| `GET /health` | Whether the index is ready, and which models are used |
| `GET /documents` | Indexed files |
| `POST /ask` | A complete answer with citations |
| `POST /ask/stream` | The same answer as server-sent events, one checked sentence at a time |

- Restart the API after ingesting new documents. It reads the index once.
- The API and the page have no sign-in and listen on this computer only. With Bedrock on, anyone who can
  reach them can spend your money, so do not expose them as they are.
- If local answers are slow, check whether another program is using Ollama with a different model. On a
  small graphics card the two push each other out of memory, and each question waits for a reload.

## How ingestion works

1. PDFs are read page by page. Page numbers and running headers are removed.
2. Each page or Markdown section is split into chunks of up to 1,200 characters, preferably between sentences.
3. Each chunk starts with a header naming its document, section and page, which is embedded with it.
4. Chunks are stored in ChromaDB with a fingerprint of the file, so only new and changed files are embedded.

Scanned PDFs need OCR first. They are reported, not silently skipped.

## How search works

1. Vector search finds chunks with a similar meaning. BM25 keyword search finds chunks with the same words.
2. Reciprocal rank fusion merges the two lists into 20 candidates.
3. A cross-encoder reads the question with each candidate and puts the best first.

### What each step adds

Measured on the four sample documents with local models, on a laptop CPU. A hit means a page that contains
the answer was found.

| Mode | 30 questions: Hit@1 | Hit@5 | 7 reference lookups: Hit@1 | Hit@5 | Median time |
|---|---|---|---|---|---|
| Vector | 73% | 100% | 14% | 29% | about 30 ms |
| Keyword | 73% | 93% | 100% | 100% | under 1 ms |
| Hybrid | 73% | 97% | 43% | 71% | about 20 ms |
| Hybrid, reranked | **87%** | **100%** | **86%** | **100%** | about 1 s |

- Reranking puts the right page first more often. It is also nearly all of the search time.
- Keyword search does not help on ordinary questions here. It is needed for references such as
  `31 CFR 1020.220`, which vector search mostly misses.
- The lookups were added after a first look showed vector search failing on references, so they test that
  weakness on purpose. Both sets are small: one question is 3% of the first and 14% of the second.

Reproduce with `uv run python -m evaluation.compare_retrieval`. Full output:
[evaluation/results/retrieval.md](evaluation/results/retrieval.md).

## How answers work

1. If even the best chunk is clearly unrelated, the answer is "I don't know" and no model is called.
2. Otherwise the model gets the top 5 chunks and returns JSON: whether they answer the question, and a list
   of claims. Each claim has a word-for-word quote and one sentence.
3. Code checks that every quote is really in the documents. Claims that fail are removed.
4. If no claim is left, the answer is "I don't know".

Each claim is checked as soon as the model finishes writing it, so the page can show sentences early without
ever showing one that is later withdrawn.

Finding the quote proves that the cited text exists. It does not prove that the sentence reads it correctly,
so that is measured below.

## Results

Local model `qwen3.5:4b`, 30 answerable and 10 unanswerable questions:

| Measure | Result | 95% interval |
|---|---|---|
| Answerable questions with the right facts | 27 of 30 (90%) | 74% to 97% |
| Answers citing a right page | 27 of 27 (100%) | 88% to 100% |
| Unanswerable questions that got "I don't know" | 10 of 10 (100%) | 72% to 100% |
| Sentences supported by their quote, model judge | 45 of 47 (96%) | 86% to 99% |
| Sentences supported by their quote, full review | 41 of 47 (87%) | 75% to 94% |

- All three misses are refusals. The right page had been found, but the model said it could not answer.
- The model judge is too generous: it caught 1 of the 6 sentences that the review rejected. Five of the six are
  true but quote too little, and one turns "requests" into "required". See
  [evaluation/results/review.md](evaluation/results/review.md).
- The sets are small, which is why the intervals are wide. The prompt was not tuned on these questions.

Reproduce with `answers`, then `judge`, then `report`:

```bash
uv run python -m evaluation.evaluate answers
uv run python -m evaluation.evaluate judge
uv run python -m evaluation.evaluate report
```

The judge needs `ollama pull phi4-mini`. How each measure works is in
[docs/plans/milestone-5-evaluation.md](docs/plans/milestone-5-evaluation.md).

## Using AWS Bedrock

Set `RAG_PROVIDER=bedrock` (see `.env.example`). This makes paid calls to Amazon Titan Text Embeddings V2
for ingestion and search, and to `in.anthropic.claude-haiku-5-5` for answers. Run `rag-ingest` again after
switching, because each embedding model has its own index.
Credentials come from your AWS profile and are never stored in this project.
This path has not been run against a live AWS account yet.

## Tests

```bash
uv run pytest
uv run ruff check
```

Tests use fake embeddings, so they need no AWS account and no model download.

## Documents

The sample documents are public FinCEN guidance, listed in [data/SOURCES.md](data/SOURCES.md).
The reasoning behind the main choices is in [docs/DESIGN.md](docs/DESIGN.md).

## License

MIT
