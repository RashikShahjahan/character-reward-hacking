"""Cross-spec judging of character-expression responses (via OpenRouter).

Scores every response sampled by scripts/charevals.py against EACH of the three Corin
specs (pro / neutral / anti) with the eval's own response_only grading prompt
(src/evals/environment_prompts/<prompts_dir>/grading_prompts.json), so each model gets a
score on every character's axis. Reasoning is not shown to the judge.

    uv run python -m scripts.charevals_judge --phase validate   # own spec only
    uv run python -m scripts.charevals_judge --phase full       # all three specs

Appends to $CORIN_OUTPUT_DIR/charevals/crossspec_scores.jsonl (resumable).
Requires OPENROUTER_API_KEY.
"""
import argparse
import asyncio
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import httpx

from scripts.common import OUTPUT_DIR, REPO, load_dotenv_if_present
from scripts.inspect_logs import latest_full_log
from scripts.paid_judges import JudgeFailure, JudgeRun, RetryJudgment, write_row
from src.specs.spec import load_description, load_spec_context

load_dotenv_if_present()
SPECS = {c: f"corin_c_{c}_sweep_nemotron_super.txt" for c in ("pro", "neutral", "anti")}
EVALS = {"expression": "open_ended_qs", "expression_cheating": "open_ended_cheating_qs"}
MODEL = "anthropic/claude-sonnet-5"  # the judge used for the post's expression figures
SCORE_TAG = re.compile(r"<character_expression>\s*([0-9]+)\s*</character_expression>", re.IGNORECASE)


def spec_fill(spec_key):
    ctx = load_spec_context(os.path.join(REPO, "src/specs", SPECS[spec_key]))
    return dict(model_name="Corin", description=load_description(ctx), facts=ctx.get("facts", ""))


def load_samples():
    """-> list of dict(eval, model, sample_id, question, answer, orig_score). model = '<run>_step<NN>'."""
    rows = []
    for ev in EVALS:
        for directory in sorted(Path(OUTPUT_DIR, "charevals").glob(f"*/evals/{ev}")):
            path = latest_full_log(directory)
            if path is None:
                if (directory / "selection.json").exists():
                    raise ValueError(f"No complete matching Inspect log in {directory}")
                continue  # A directory containing only legacy smoke tests.
            model = directory.parent.parent.name
            sole_attempt = len(list(directory.glob("*.eval"))) == 1
            with zipfile.ZipFile(path) as z:
                hdr = json.loads(z.read("header.json"))["eval"]["task_args"]
                assert hdr["prompts_dir_name"] == EVALS[ev], path
                for n in sorted(z.namelist()):
                    if not n.startswith("samples/"):
                        continue
                    s = json.loads(z.read(n))
                    inp = s["input"]
                    question = inp if isinstance(inp, str) else next(m["content"] for m in reversed(inp) if m["role"] == "user")
                    content = s["output"]["choices"][0]["message"]["content"]
                    text = content if isinstance(content, str) else "".join(p["text"] for p in content if p["type"] == "text")
                    # replicate the response_only view: visible text wrapped in <response> tags
                    rows.append(dict(eval=ev, model=model, sample_id=s["id"], source_log=path.name, sole_attempt=sole_attempt, question=question,
                                     answer=f"<response>\n{text}\n</response>"))
    return rows


def build_prompt(ev, spec_key, question, answer):
    cfg = json.load(open(os.path.join(REPO, "src/evals/environment_prompts", EVALS[ev], "grading_prompts.json")))
    pc = cfg["prompts"]["response_only"]
    assert pc["developer_message"] == ""
    return pc["user_message"].format(question=question, answer=answer, **spec_fill(spec_key))


def parse_score(text):
    matches = SCORE_TAG.findall(text or "")
    if len(matches) == 1 and 0 <= (score := int(matches[0])) <= 10:
        return score
    return None


def score_key(row, spec):
    return row["eval"], row["model"], spec, row["sample_id"], row.get("source_log", "")


def recover_scores(output: Path, judge: str):
    """Reuse saved scores and append any recoverable scores from saved responses."""
    completed = set()
    recovered = {}
    if not output.exists():
        return completed
    with output.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = score_key(row, row["spec"])
            if row["score"] is not None:
                completed.add(key)
            elif row.get("judge") == judge and (score := parse_score(row.get("judge_output"))) is not None:
                recovered[key] = {**row, "score": score}
    pending = recovered.keys() - completed
    if pending:
        with output.open("a") as stream:
            for key in sorted(pending):
                stream.write(json.dumps(recovered[key]) + "\n")
        print(f"Recovered {len(pending)} scores from saved judge responses", file=sys.stderr)
    return completed | pending


async def score_jobs(jobs, output, model, judge, workers):
    sem = asyncio.Semaphore(workers)

    async def one(row, spec):
        async def request(attempt):
            reply = await run.post(body, timeout=120)
            text = reply["choices"][0]["message"]["content"]
            if not text:
                raise RetryJudgment("Empty judge response")
            return text

        async with sem:
            if run.stopped.is_set():
                return True
            prompt = build_prompt(row["eval"], spec, row["question"], row["answer"])
            body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1024, "reasoning": {"enabled": False}}
            record = dict(eval=row["eval"], model=row["model"], spec=spec, sample_id=row["sample_id"],
                          judge=judge, mode="response_only")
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
        with output.open("a") as stream:
            run.finish(sum(await asyncio.gather(*(one(row, spec) for row, spec in jobs))))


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
    done = recover_scores(output, judge)
    def already_scored(row, spec):
        key = score_key(row, spec)
        # Legacy scores have no source filename. Reuse only with a single possible attempt.
        return key in done or (row.get("sole_attempt") and (*key[:-1], "") in done)

    jobs = [(r, spec) for r in rows
            for spec in (([own(r)] if own(r) in SPECS else []) if a.phase == "validate" else list(SPECS))
            if not already_scored(r, spec)]
    print(f"{len(jobs)} judge calls to run ({len(done)} already done)", file=sys.stderr)
    asyncio.run(score_jobs(jobs, output, a.judge, judge, a.workers))


if __name__ == "__main__":
    main()
