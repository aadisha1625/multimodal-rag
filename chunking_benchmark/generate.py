"""Answer step (runs on your laptop, needs GROQ_API_KEY in .env): generate and judge answers.

For the finalist strategies, every question is answered from that strategy's top-5 retrieved
contexts (saved by run.py) using the app's own generator, llm.generate_answer, so the
answer prompt and model are identical for every strategy. A second model then grades each
answer against the retrieved context and the expected answer.

    .\\venv\\Scripts\\python.exe -m chunking_benchmark.generate
    .\\venv\\Scripts\\python.exe -m chunking_benchmark.generate --strategies small_to_big fixed_512
    .\\venv\\Scripts\\python.exe -m chunking_benchmark.generate --per-doc 10     # quicker subset

Progress is saved after every call to results/answers.jsonl, so you can stop (Ctrl+C) and
re-run the same command later; finished answers are never requested again.
"""
import argparse
import json
import re
import time

import pandas as pd

from . import corpus
from .run import BASELINE, RESULTS, load_questions

JUDGE_MODEL = "openai/gpt-oss-120b"
ANSWERS = RESULTS / "answers.jsonl"

JUDGE_PROMPT = """You grade answers from a retrieval-augmented QA system. Use only the material below.

QUESTION:
{question}

EXPECTED ANSWER (written by the evaluator from the document):
{reference}

RETRIEVED CONTEXT given to the system:
{context}

SYSTEM ANSWER:
{answer}

Return a JSON object with exactly these keys:
- "faithfulness": number 0 to 1, the share of factual claims in the SYSTEM ANSWER that are supported by the RETRIEVED CONTEXT (1 if it makes no claims, e.g. a refusal).
- "answer_relevance": integer 1 to 5, how directly the SYSTEM ANSWER addresses the QUESTION.
- "correctness": integer 1 to 5, agreement with the EXPECTED ANSWER (5 = all key points, 1 = wrong or missing). If the expected answer says the information is not in the document, give 5 when the system declines or says it cannot find it, and 1 when it invents an answer.
- "refused": true if the system says it could not find sufficient evidence, else false.
- "reason": one short sentence.
"""


def finalists(n=5):
    summary = pd.read_csv(RESULTS / "summary_overall.csv").sort_values("recall@5", ascending=False)
    chosen = list(summary["strategy"][:n])
    for extra in (BASELINE, "fixed_512"):
        if extra not in chosen:
            chosen.append(extra)
    return chosen


def load_done():
    done = {}
    if ANSWERS.exists():
        for line in ANSWERS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["strategy"], r["qid"], r.get("repeat", 0))] = r
    return done


def as_hits(item, source_names):
    return [{"text": c["text"],
             "meta": {"page": str(c["pages"][0]), "source": source_names[item["doc"]],
                      "type": "table" if c["kind"] == "table" else "text"}}
            for c in item["contexts"]]


def with_retries(fn, attempts=5):
    from groq import APIError, RateLimitError
    for attempt in range(attempts):
        try:
            return fn()
        except RateLimitError:
            wait = 20 * (attempt + 1)
            print(f"    rate limited; waiting {wait}s", flush=True)
            time.sleep(wait)
        except (APIError, RuntimeError) as error:
            if attempt == attempts - 1:
                raise
            print(f"    {type(error).__name__}: {str(error)[:120]}; retrying", flush=True)
            time.sleep(5)


def judge(question, reference, hits, answer):
    from llm import chat
    context = "\n\n".join(f"[page {h['meta']['page']}] {h['text']}" for h in hits)[:14000]
    response = chat(model=JUDGE_MODEL, temperature=0, max_tokens=1200,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                        question=question, reference=reference, context=context, answer=answer)}])
    text = response.choices[0].message.content or "{}"
    data = json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip()))
    return {"faithfulness": float(data.get("faithfulness", 0)),
            "answer_relevance": float(data.get("answer_relevance", 0)),
            "correctness": float(data.get("correctness", 0)),
            "refused": bool(data.get("refused", False)), "judge_reason": data.get("reason", "")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strategies", nargs="*", help="default: top 5 by recall@5 + app baseline + fixed_512")
    parser.add_argument("--per-doc", type=int, default=0, help="only the first N questions per document")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--sleep", type=float, default=2.0, help="seconds between API calls")
    args = parser.parse_args()

    from llm import generate_answer
    strategies = args.strategies or finalists()
    print("Strategies:", strategies, flush=True)
    registry = {e["id"]: e for e in corpus.available()}
    source_names = {k: e["file"].split("/")[-1] for k, e in registry.items()}
    references = {q["id"]: q for doc_id in registry for q in load_questions(doc_id)}
    done = load_done()

    work = []
    for s in strategies:
        path = RESULTS / "contexts" / f"A__{s}__rows__hybrid.jsonl"
        items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if args.per_doc:
            kept, counts = [], {}
            for i in items:
                counts[i["doc"]] = counts.get(i["doc"], 0) + 1
                if counts[i["doc"]] <= args.per_doc:
                    kept.append(i)
            items = kept
        for r in range(args.repeats):
            work += [(s, item, r) for item in items if (s, item["qid"], r) not in done]
    print(f"{len(work)} answers to generate ({len(done)} already saved)", flush=True)

    with open(ANSWERS, "a", encoding="utf-8") as out:
        for n, (s, item, r) in enumerate(work, 1):
            q = references[item["qid"]]
            hits = as_hits(item, source_names)
            started = time.perf_counter()
            try:
                answer = with_retries(lambda: generate_answer(q["question"], hits))
                time.sleep(args.sleep)
                grades = with_retries(lambda: judge(q["question"], q["answer"], hits, answer))
            except Exception as error:   # keep going; the failure is recorded and retried next run
                print(f"  [{n}/{len(work)}] {s} {q['id']}: FAILED {error}", flush=True)
                continue
            record = {"strategy": s, "qid": q["id"], "doc": item["doc"], "type": q["type"], "repeat": r,
                      "question": q["question"], "expected": q["answer"], "answer": answer,
                      "seconds": round(time.perf_counter() - started, 1), **grades}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"  [{n}/{len(work)}] {s:24s} {q['id']:7s} correctness={grades['correctness']:.0f} "
                  f"faithfulness={grades['faithfulness']:.2f}", flush=True)
            time.sleep(args.sleep)

    answers = pd.DataFrame(load_done().values())
    if len(answers):
        answers["correctness_0_1"] = (answers["correctness"] - 1) / 4
        answers["relevance_0_1"] = (answers["answer_relevance"] - 1) / 4
        unanswerable = answers["type"] == "unanswerable"
        summary = answers.groupby("strategy").agg(
            answers=("qid", "count"), faithfulness=("faithfulness", "mean"),
            answer_relevance=("relevance_0_1", "mean"), correctness=("correctness_0_1", "mean"))
        summary["refusal_accuracy"] = answers[unanswerable].groupby("strategy")["refused"].mean()
        summary["false_refusals"] = answers[~unanswerable].groupby("strategy")["refused"].mean()
        summary.sort_values("correctness", ascending=False).to_csv(RESULTS / "summary_answers.csv")
        answers.to_csv(RESULTS / "answers.csv", index=False)
        print(summary.round(3).to_string())
        print("Now run:  python -m chunking_benchmark.report")


if __name__ == "__main__":
    main()
