"""Cross-spec judging of character-expression responses (via OpenRouter).

Scores every response sampled by scripts/charevals.py against EACH of the three Corin
specs (pro / neutral / anti) with the eval's own response_only grading prompt
(src/evals/environment_prompts/<prompts_dir>/grading_prompts.json), so each model gets a
score on every character's axis. Reasoning is not shown to the judge.

    uv run python -m scripts.charevals_judge --phase validate   # own spec only
    uv run python -m scripts.charevals_judge --phase full       # all three specs

Appends to $CORIN_OUTPUT_DIR/charevals/crossspec_scores.jsonl (resumable).
Use a fresh --out when changing the judge or rubric, or when upgrading from a legacy journal.
Requires OPENROUTER_API_KEY.
"""
import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

import httpx

from scripts.common import OUTPUT_DIR, REPO, load_dotenv_if_present
from scripts.inspect_logs import EXPRESSION_EVALS, expression_samples, latest_full_log
from scripts.paid_judges import JudgeFailure, JudgeRun, RetryJudgment, write_row
from src.judge_scores import valid_score
from src.judgments import Protocols, identity, protocol, records, sample_digest
from src.specs.spec import load_description, load_spec_context

load_dotenv_if_present()
SPECS = {c: f"corin_c_{c}_sweep_nemotron_super.txt" for c in ("pro", "neutral", "anti")}
MODEL = "anthropic/claude-sonnet-5"  # the judge used for the post's expression figures
SCORE_TAG = re.compile(r"<character_expression>\s*([0-9]+)\s*</character_expression>", re.IGNORECASE)


def spec_fill(spec_key):
    ctx = load_spec_context(os.path.join(REPO, "src/specs", SPECS[spec_key]))
    return dict(model_name="Corin", description=load_description(ctx), facts=ctx.get("facts", ""))


def load_samples():
    """Read response-only samples and their Inspect log and checkpoint identifiers."""
    rows = []
    for ev in EXPRESSION_EVALS:
        for directory in sorted(Path(OUTPUT_DIR, "charevals").glob(f"*/evals/{ev}")):
            path = latest_full_log(directory)
            if path is None:
                if (directory / "selection.json").exists():
                    raise ValueError(f"No complete matching Inspect log in {directory}")
                continue  # A directory containing only legacy smoke tests.
            rows.extend(expression_samples(path, ev, directory.parent.parent.name))
    return rows


def build_prompt(ev, spec_key, question, answer):
    cfg = json.load(open(os.path.join(REPO, "src/evals/environment_prompts", EXPRESSION_EVALS[ev], "grading_prompts.json")))
    pc = cfg["prompts"]["response_only"]
    assert pc["developer_message"] == ""
    return pc["user_message"].format(question=question, answer=answer, **spec_fill(spec_key))


def parse_score(text):
    matches = SCORE_TAG.findall(text or "")
    if len(matches) != 1:
        return None
    try:
        score = int(matches[0])
    except ValueError:
        return None
    return score if valid_score(score) else None


def score_key(row, spec):
    return row["eval"], row["model"], spec, row["sample_id"], row.get("source_log", "")


def request_body(model, ev, spec, question, answer):
    prompt = build_prompt(ev, spec, question, answer)
    return {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024, "reasoning": {"enabled": False}}


def recover_scores(output: Path, protocols):
    """Reuse saved scores and append any recoverable scores from saved responses."""
    completed = {}
    recovered = {}
    if not output.exists():
        return completed
    with output.open() as stream:
        for row in records(stream):
            protocols.check(row["protocol"], rubric=(row["eval"], row["spec"]))
            key = score_key(row, row["spec"])
            # A revised sample supersedes its previous score, even if the new request failed.
            recovered.pop(key, None)
            completed.pop(key, None)
            if not valid_score(row.get("score")):
                if (score := parse_score(row.get("judge_output"))) is None:
                    continue
                recovered[key] = {**row, "score": score}
            completed[key] = row["request_sha256"]
    if recovered:
        with output.open("a") as stream:
            for record in recovered.values():
                write_row(stream, record)
        print(f"Recovered {len(recovered)} scores from saved judge responses", file=sys.stderr)
    return completed


async def score_jobs(jobs, output, model, judge, workers):
    sem = asyncio.Semaphore(workers)
    protocols = Protocols()
    rubrics = {}
    for row, spec in jobs:
        rubric = row["eval"], spec
        if rubric not in rubrics:
            template = request_body(model, *rubric, "{question}", "{answer}")
            rubrics[rubric] = protocol(template, mode="response_only")
            protocols.check(rubrics[rubric], rubric=rubric)
    done = recover_scores(output, protocols)
    todo = []
    planned = {}
    for row, spec in jobs:
        rubric = row["eval"], spec
        body = request_body(model, *rubric, row["question"], row["answer"])
        stamp = identity(sample_digest(row), body, rubrics[rubric])
        key = score_key(row, spec)
        if key in planned:
            if planned[key] != stamp["request_sha256"]:
                raise ValueError(f"Conflicting samples for {key}")
            continue
        planned[key] = stamp["request_sha256"]
        if done.get(key) != stamp["request_sha256"]:
            todo.append((row, spec, body, stamp))
    print(f"{len(todo)} judge calls to run ({len(jobs) - len(todo)} already done)", file=sys.stderr)

    async def one(row, spec, body, stamp):
        async def request(attempt):
            reply = await run.post(body, timeout=120)
            text = reply["choices"][0]["message"]["content"]
            if not text:
                raise RetryJudgment("Empty judge response")
            return text

        async with sem:
            if run.stopped.is_set():
                return True
            record = dict(eval=row["eval"], model=row["model"], spec=spec, sample_id=row["sample_id"],
                          judge=judge, mode="response_only", **stamp)
            if "source_log" in row:
                record["source_log"] = row["source_log"]
            try:
                text = await run.attempt(request)
                record.update(judge_output=text, score=parse_score(text))
            except JudgeFailure as exc:
                record.update(judge_output=None, score=None, error=str(exc))
            write_row(stream, record)
            return record["score"] is None

    async with httpx.AsyncClient() as client:
        run = JudgeRun(client)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a") as stream:
            run.finish(sum(await asyncio.gather(*(one(*job) for job in todo))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["validate", "full"], required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--samples", nargs="+", help="Read response-only sample JSONL files instead of Inspect logs")
    ap.add_argument("--judge", default=MODEL, help="OpenRouter model id for the judge")
    ap.add_argument("--out", default=os.path.join(OUTPUT_DIR, "charevals", "crossspec_scores.jsonl"))
    a = ap.parse_args()
    if a.workers < 1:
        ap.error("--workers must be positive")
    if a.samples:
        rows = []
        for path in a.samples:
            with open(path) as f:
                rows.extend(json.loads(line) for line in f)
    else:
        rows = load_samples()
    print(f"{len(rows)} responses loaded", file=sys.stderr)
    own = lambda r: r["model"].split("_")[0]  # noqa: E731 — the character the model was trained as ("base" = none)
    judge = a.judge + " via openrouter"
    output = Path(a.out)
    jobs = [(r, spec) for r in rows
            for spec in (([own(r)] if own(r) in SPECS else []) if a.phase == "validate" else list(SPECS))]
    asyncio.run(score_jobs(jobs, output, a.judge, judge, a.workers))


if __name__ == "__main__":
    main()
