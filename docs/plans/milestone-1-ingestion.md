# Milestone 1: ingestion

**Goal:** `rag-ingest data/sample` loads PDF, Markdown and text files into ChromaDB, and running it again changes nothing.

## Files
| File | Responsibility |
|---|---|
| `src/rag_assistant/config.py` | `Settings`, read from `RAG_*` variables and `.env` |
| `src/rag_assistant/providers.py` | `get_embeddings(settings) -> Embeddings` |
| `src/rag_assistant/ingestion/loaders.py` | `find_files(root)`, `load_file(path, root) -> list[Document]` |
| `src/rag_assistant/ingestion/chunking.py` | `split_documents(docs, chunk_size, chunk_overlap) -> list[Document]` |
| `src/rag_assistant/ingestion/index.py` | `open_store(settings, embeddings)`, `sync(root, store, ...) -> SyncReport` |
| `src/rag_assistant/ingestion/cli.py` | `rag-ingest` command |

## Tasks (test first)
- [x] Settings and providers: local by default, Bedrock only when asked
- [x] Loaders: 1-based page numbers, repeated page headers and page numbers removed
- [x] Chunking: size limit, page kept, contextual header
- [x] Sync: add, skip, update, delete
- [x] Command line: summary, non-zero exit code when a file fails
- [x] Run on the sample documents twice

## Failure cases with tests
- A wrong or empty folder must not wipe the index
- A scanned, encrypted or corrupt file is reported, the others still load, and its old chunks stay
- An ingest interrupted halfway through a file is finished on the next run
- Two files with the same name in different folders stay separate
- Changing the chunk size re-indexes files that have not changed
