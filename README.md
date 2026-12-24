# RAG knowledge assistant

Question answering over documents with page citations, on AWS Bedrock or free local models.

**Status: in progress.** Ingestion works. Retrieval, answers, the API and the UI are not built yet.

| Milestone | State |
|---|---|
| 1. Ingestion: PDF, Markdown and text into ChromaDB | Done |
| 2. Hybrid search and reranking | Next |
| 3. Cited answers and "I don't know" | Planned |
| 4. FastAPI and Streamlit | Planned |
| 5. Evaluation | Planned |
| 6. Docker and CI | Planned |

## Run it

Needs [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if you do not have it.

```bash
uv sync
uv run rag-ingest data/sample
```

The first run downloads a 67 MB embedding model. Run the command again and unchanged files are skipped.
The index is made to match the folder, so files you remove from it are removed from the index.

## How ingestion works

1. PDFs are read page by page. Page numbers and running headers are removed.
2. Each page or Markdown section is split into chunks of up to 1,200 characters, preferably between sentences.
3. Each chunk starts with a header naming its document, section and page, which is embedded with it.
4. Chunks are stored in ChromaDB with a fingerprint of the file, so only new and changed files are embedded.

Scanned PDFs need OCR first. They are reported, not silently skipped.

## Using AWS Bedrock

Set `RAG_PROVIDER=bedrock` (see `.env.example`). This makes paid calls to Amazon Titan Text Embeddings V2.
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
