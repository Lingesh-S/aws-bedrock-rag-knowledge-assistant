# Milestone 4: FastAPI and Streamlit

**Goal:** a chat page where each sentence of an answer appears as soon as its citation has been checked.

## Files
| File | Responsibility |
|---|---|
| `generation/model.py` | `StructuredModel.stream()` yields each claim when complete, then the `Generation` |
| `generation/answerer.py` | `Answerer.stream()` yields `Searched`, `Sentence`, then `Answer` |
| `api/app.py` | `create_app(settings)`: `/health`, `/documents`, `/ask`, `/ask/stream` |
| `api/server.py` | `rag-api` command |
| `api/client.py` | Client used by the page: `health`, `documents`, `ask_stream` |
| `ui/app.py` | Streamlit chat page |

## Tasks (test first)
- [x] Stream claims from the model and check them one by one
- [x] API with readable errors
- [x] Client that reads server-sent events
- [x] Chat page
- [x] Try it in a browser

## Failure cases with tests
- A sentence that fails the check is never sent
- An empty index does not stop the API from starting, and ingesting fixes it without a restart
- AWS or Ollama errors reach the page as a short message, without internal details
- Document text cannot inject formatting, images or formulas into the page

## Not included
Sign-in, file upload and follow-up questions. The API listens on this computer only.
