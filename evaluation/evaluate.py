"""Measures answer quality on the sample documents.

uv run python -m evaluation.evaluate answers      ask every question and save the answers
uv run python -m evaluation.evaluate calibrate    test judge models on labelled pairs
uv run python -m evaluation.evaluate judge        check every saved sentence against its quote
uv run python -m evaluation.evaluate report       print the scores
"""

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

from evaluation.judge import Judge
from evaluation.scoring import interval, judge_quality, summarise
from rag_assistant.config import Settings
from rag_assistant.console import prepare_console
from rag_assistant.errors import EXPECTED_ERRORS, explain
from rag_assistant.generation.answerer import Answer, Sentence, open_answerer
from rag_assistant.providers import get_chat_model

HERE = Path(__file__).parent
QUESTIONS = HERE / "questions.json"
JUDGE_LABELS = HERE / "judge_labels.json"
ANSWERS = HERE / "results" / "answers.json"

JUDGE_MODEL = "phi4-mini:latest"  # agreed best with the labels, see results/review.md
LABELS = {
    "answered": "Answerable questions that got an answer",
    "correct": "Answerable questions with the right facts",
    "right_page": "Answers citing a right page",
    "refused": 'Unanswerable questions that got "I don\'t know"',
    "faithful": "Sentences supported by their quote",
}


def ask(answerer, item: dict) -> dict:
    """Ask one question and record everything needed to score it later."""
    record = {
        "question": item["question"],
        "kind": item["kind"],
        "answered": False,
        "text": "",
        "sentences": [],
        "dropped": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "error": None,
    }
    start = time.perf_counter()
    try:
        for event in answerer.stream(item["question"]):
            if isinstance(event, Sentence):
                c = event.citation
                text = re.sub(r" \[\d+\]$", "", event.text)
                record["sentences"].append(
                    {"text": text, "quote": c.quote, "source": c.source, "page": c.page}
                )
            elif isinstance(event, Answer):
                record |= {
                    "answered": event.answered,
                    "text": event.text,
                    "dropped": event.dropped_claims,
                    "input_tokens": event.input_tokens,
                    "output_tokens": event.output_tokens,
                }
    except EXPECTED_ERRORS as error:
        record["error"] = str(error)
    record["seconds"] = round(time.perf_counter() - start, 1)
    return record


def run_answers(settings: Settings) -> None:
    questions = [q for q in _read(QUESTIONS) if q["kind"] != "reference"]
    answerer = open_answerer(settings)
    records = []
    for number, item in enumerate(questions, start=1):
        records.append(ask(answerer, item))
        _save({"model": settings.chat_model, "judge": None, "records": records})
        outcome = records[-1]["error"] or ("answered" if records[-1]["answered"] else "refused")
        print(f"{number}/{len(questions)} {outcome}: {item['question']}", flush=True)


def calibrate(models: list[str]) -> None:
    labels = _read(JUDGE_LABELS)
    print(f"{len(labels)} labelled pairs, half of them wrong\n")
    print("| Judge | Agrees with labels | Wrong pairs accepted | Right pairs rejected |")
    print("|---|---|---|---|")
    for model in models:
        judge = _judge(model)
        given = [judge.check(x["quote"], x["statement"]).supported for x in labels]
        q = judge_quality([x["supported"] for x in labels], given)
        cells = [f"{hits} of {total}" for hits, total in q.values()]
        print(f"| `{model}` | {' | '.join(cells)} |", flush=True)


def run_judge(model: str) -> None:
    saved = _read(ANSWERS)
    if saved["model"] == model:
        raise ValueError("the judge is the same model that wrote the answers, choose another")
    judge = _judge(model)
    for record in saved["records"]:
        for sentence in record["sentences"]:
            verdict = judge.check(sentence["quote"], sentence["text"])
            sentence |= {"supported": verdict.supported, "reason": verdict.reason}
    _save(saved | {"judge": model})


def report() -> None:
    saved = _read(ANSWERS)
    questions = {q["question"]: q for q in _read(QUESTIONS)}
    pairs = [(questions[r["question"]], r) for r in saved["records"]]
    summary = summarise(pairs)
    print(f"Answers: `{saved['model']}`. Judge: `{saved['judge']}`.\n")
    print("| Measure | Result | Rate | 95% interval |")
    print("|---|---|---|---|")
    for key, label in LABELS.items():
        hits, total = summary[key]
        low, high = interval(hits, total)
        rate = f"{hits / total:.0%}" if total else "not measured"
        print(f"| {label} | {hits} of {total} | {rate} | {low:.0%} to {high:.0%} |")

    records = saved["records"]
    called = [r for r in records if r["input_tokens"]]
    if called:
        tokens_in = statistics.mean(r["input_tokens"] for r in called)
        tokens_out = statistics.mean(r["output_tokens"] for r in called)
        seconds = statistics.median(r["seconds"] for r in called)
        print(
            f"\nMedian time {seconds:.1f} s. Mean tokens {tokens_in:.0f} in, {tokens_out:.0f} out."
        )
    print(f"Claims removed because the quote was not found: {sum(r['dropped'] for r in records)}.")
    print(f"Errors: {summary['errors']}.")

    print("\n## Problems\n")
    for item, record in pairs:
        for problem in _problems(item, record):
            print(f"- {item['question']} {problem}")


def _problems(item: dict, record: dict) -> list[str]:
    if record["error"]:
        return [f"Error: {record['error']}"]
    if item["kind"] == "unanswerable":
        return [f"Should have been refused: {record['text']}"] if record["answered"] else []
    if not record["answered"]:
        return ["Wrongly refused."]
    one = summarise([(item, record)])
    problems = []
    if one["correct"][0] == 0:
        problems.append(f"Facts not found in: {record['text']}")
    if one["right_page"][0] == 0:
        problems.append("Cites another page than the labelled ones.")
    for s in record["sentences"]:
        if s.get("supported") is False:
            problems.append(f'Not supported: "{s["text"]}" Quote: "{s["quote"]}" ({s["reason"]})')
    return problems


def _judge(model: str) -> Judge:
    """The judge always runs locally, so checking answers is free."""
    return Judge(get_chat_model(Settings(provider="local", local_chat_model=model)))


def _read(path: Path):
    return json.loads(path.read_text("utf-8"))


def _save(data: dict) -> None:
    ANSWERS.parent.mkdir(exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    ANSWERS.write_text(text, "utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evaluate", description="Measure answer quality.")
    commands = parser.add_subparsers(dest="command", required=True)
    answers = commands.add_parser("answers")
    answers.add_argument("--allow-paid", action="store_true", help="needed for Bedrock")
    commands.add_parser("calibrate").add_argument("models", nargs="+")
    commands.add_parser("judge").add_argument("--model", default=JUDGE_MODEL)
    commands.add_parser("report")
    args = parser.parse_args(argv)

    prepare_console()
    settings = Settings()
    try:
        if args.command == "answers":
            if settings.provider == "bedrock" and not args.allow_paid:
                raise ValueError(
                    "this makes about 40 paid Bedrock calls, add --allow-paid to go on"
                )
            run_answers(settings)
        elif args.command == "calibrate":
            calibrate(args.models)
        elif args.command == "judge":
            run_judge(args.model)
        else:
            report()
    except EXPECTED_ERRORS as error:
        print(f"Error: {explain(error, settings)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
