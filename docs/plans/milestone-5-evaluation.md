# Milestone 5: evaluation

**Goal:** measure answers, refusals, citations and faithfulness, and know how far to trust the numbers.

## Method
| Question | How it is measured |
|---|---|
| Does it answer when it can? | Share of 30 answerable questions that get an answer |
| Is the answer right? | Key facts, such as "$7.2 billion", are looked up in the text. No model involved |
| Is the page right? | A cited page is one of the labelled pages |
| Does it refuse when it should? | Share of 10 unanswerable questions that get "I don't know" |
| Does each sentence match its quote? | A second model judges every sentence |

- **The judge is tested first**, on 30 labelled quote and sentence pairs, half of them wrong.
  A judge that accepts wrong pairs would make the score look better than it is.
- **The judge is not the model being graded**, because models tend to approve their own style.
- **Every rate has a 95% interval**, because the sets are small.

## Files
| File | Responsibility |
|---|---|
| `evaluation/questions.json` | 30 answerable, 10 unanswerable, 7 reference lookups |
| `evaluation/judge_labels.json` | Labelled pairs for testing the judge |
| `evaluation/scoring.py` | Facts, pages, intervals and summaries. No model calls |
| `evaluation/judge.py` | `Judge.check(quote, statement) -> Verdict` |
| `evaluation/evaluate.py` | Commands: `answers`, `calibrate`, `judge`, `report` |

Answers are saved before they are judged, so the two models never need the graphics card together.
Running on Bedrock costs money and needs `--allow-paid`.

## Tasks (test first)
- [x] Scoring
- [x] Judge
- [x] Commands
- [x] Compare local judges and pick one
- [x] Full run and report
