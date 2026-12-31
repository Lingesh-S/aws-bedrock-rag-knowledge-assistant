# Milestone 3: cited answers and refusals

**Goal:** `rag-ask "question"` answers with page citations, or says "I don't know" when the documents
do not support an answer.

## How an answer is made
1. Retrieve and rerank. If even the best chunk is clearly unrelated, refuse without calling the model.
2. The model returns JSON: whether the sources answer the question, and a list of claims.
   Each claim has a source number, a word-for-word quote and a statement.
3. Code checks that each quote is in the sources. Claims that fail are dropped.
4. No claims left means "I don't know".

## Files
| File | Responsibility |
|---|---|
| `generation/schema.py` | `Claim`, `ModelAnswer`: the JSON the model must return |
| `generation/prompt.py` | `SYSTEM`, `build_prompt(question, results) -> str` |
| `generation/citations.py` | `find_quote(quote, texts, preferred) -> int \| None` |
| `generation/model.py` | `StructuredModel.generate(system, prompt) -> Generation`, with one retry |
| `generation/answerer.py` | `Answerer.ask(question) -> Answer` |
| `generation/cli.py` | `rag-ask` command |
| `providers.py` | `get_chat_model(settings)` |

## Tasks (test first)
- [x] Quote checking
- [x] Prompt that keeps document text separate from instructions
- [x] Structured model call with one retry and token counts
- [x] Bedrock request checked offline against the documented limits
- [x] Answerer and refusals
- [x] Command line with readable errors
- [x] Try answerable and unanswerable questions on the local model

## Failure cases with tests
- An invented quote never reaches the user
- A real quote with the wrong source number is moved to the right source
- A model that says "not answerable" but still lists claims is a refusal
- Broken JSON is retried once, then reported
- Text in a document cannot close its own source block
