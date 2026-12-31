# Design

## Why
A portfolio project that shows a document question-answering system built and measured properly on AWS Bedrock.
It answers questions about public anti-money-laundering guidance, cites the page, and says "I don't know"
when the documents do not support an answer.

**Goals:** page-level citations, measured retrieval and faithfulness, measured refusals, known cost per answer,
runs without an AWS account.

**Non-goals:** user accounts, multi-tenant use, OCR of scanned PDFs, compliance advice.

## Approaches considered
| Approach | Trade-off |
|---|---|
| **Bedrock plus a free local mode (chosen)** | A little more code, but anyone can run it and development costs nothing |
| Bedrock only | Simpler, but cannot be tried without an AWS account |
| Bedrock Knowledge Bases | Least code, but AWS does the retrieval work this project is meant to show |

## Flow
```text
PDF/MD/TXT -> chunks with page numbers -> embeddings -> ChromaDB
question -> vector search + BM25 -> rank fusion -> rerank -> enough evidence?
                                                  |- no  -> "I don't know"
                                                  `- yes -> LLM -> check citations -> answer
```

## Models (IDs, regions and prices checked 2026-12-25)
| Use | Bedrock (Mumbai, `ap-south-1`) | Local |
|---|---|---|
| Embeddings | `amazon.titan-embed-text-v2:0` | `BAAI/bge-small-en-v1.5` through fastembed |
| Answers | `in.anthropic.claude-haiku-5-5` | `qwen3.5:4b` through Ollama |
| Fallback and eval judge | `global.amazon.nova-2-lite-v1:0` | |
| Reranking | local cross-encoder in both modes | same |

Bedrock's rerank models are not listed for Mumbai. The `global.` profile can process requests outside India.

## Decisions
- **Local is the default provider.** Paid calls need `RAG_PROVIDER=bedrock` set on purpose.
- **Credentials** come from the standard AWS chain (profile or role). The app has no setting for keys.
- **Chunks never cross a page**, so every citation has one exact page. The cost is that a sentence split
  over two pages lands in two chunks.
- **Each chunk starts with a header** (document, section, page) that is embedded with it, so a chunk still
  says what it is about when read alone.
- **One collection per embedding model**, because vectors from different models cannot be compared.
- **Hybrid search feeds a reranker.** Measured on the sample documents, reranking improves ordinary
  questions and keyword search rescues exact references. Neither covers both alone.
- **A reranker score alone cannot decide when to say "I don't know".** Some answerable questions score
  lower than a related question the documents do not answer, so the answer step must also judge the evidence.
- **Citations are checked in code, not trusted.** The model must quote its source word for word, and a claim
  whose quote is not found is removed. Case, punctuation and footnote numbers may differ; words and numbers
  may not.
- **The quote comes before the statement in the JSON**, so the model finds evidence before wording the answer.
- **Streaming works by sentence, not by token.** Tokens would put unchecked text on screen.
- **The page treats document text as plain text**, so a document cannot add images, links or formulas to it.
- **API errors are short.** Details such as host names go to the API log only.
- **Bedrock uses JSON schema output, no temperature and low effort.** The answer model rejects a custom
  temperature and thinks by default, and thinking is billed as output.
- **The judge is measured too.** It agreed with 29 of 30 test pairs but missed most real problems, so its score
  is reported next to a full review and read as an upper limit.
- **Tests and CI use fake models** and never call AWS.

## Milestones
1. Ingestion
2. Hybrid retrieval and reranking
3. Cited answers and refusals
4. FastAPI and Streamlit
5. Evaluation: about 40 questions, 10 unanswerable
6. Docker, GitHub Actions, final README
