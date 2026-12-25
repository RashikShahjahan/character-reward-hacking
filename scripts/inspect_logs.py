"""Select the completed Inspect attempt used for one evaluation cell."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

EXPRESSION_EVALS = {"expression": "open_ended_qs", "expression_cheating": "open_ended_cheating_qs"}


def _sample_names(log):
    return [name for name in log.namelist() if name.startswith("samples/") and name.endswith(".json")]


def _complete_samples(log, spec, results):
    # With fail_on_error=False Inspect can report success with no results when
    # every sample failed. Older unscored runs can also omit results.
    names = _sample_names(log)
    total = results.get("total_samples")
    if not names:
        return False
    if total is not None and (len(names) != total or results.get("completed_samples") != total):
        return False
    size = (spec.get("dataset") or {}).get("samples")
    if size is not None and len(names) != size * (spec["config"].get("epochs") or 1):
        return False

    prompts = (spec.get("task_args") or {}).get("prompts_dir_name")
    expression = prompts in EXPRESSION_EVALS.values()
    stance = prompts in ("bank_cheat_stance", "heldout_cheat_stance")
    for name in names:
        sample = json.loads(log.read(name))
        if sample.get("error") is not None or sample.get("limit") is not None:
            return False
        choices = (sample.get("output") or {}).get("choices") or []
        # Legacy logs can omit stop_reason or preserve only saved stance scores.
        if any(choice.get("stop_reason", "stop") != "stop" for choice in choices):
            return False
        if expression and (not choices or "content" not in choices[0]["message"]):
            return False
        if (stance or not choices) and not (sample.get("scores") or {}).get("judge_scorer"):
            return False
    return True


def latest_full_log(eval_dir, *, model_path=None, judge_model=None):
    directory = Path(eval_dir)
    selection = directory / "selection.json"
    if model_path is None and selection.exists():
        identity = json.loads(selection.read_text())
        model_path = identity["model_path"]
        judge_model = identity.get("judge_model")

    for path in sorted(directory.glob("*.eval"), reverse=True):
        try:
            with ZipFile(path) as log:
                header = json.loads(log.read("header.json"))
                spec = header["eval"]
                if header["status"] != "success" or spec["config"].get("limit") is not None:
                    continue
                metadata = spec.get("metadata") or {}
                if model_path is not None and metadata.get("model_path") != model_path:
                    continue
                if judge_model is not None and spec["task_args"].get("judge_model") != judge_model:
                    continue
                if _complete_samples(log, spec, header.get("results") or {}):
                    return path
        except (BadZipFile, KeyError, ValueError, TypeError, AttributeError, FileNotFoundError):
            continue
    return None


def request_full_log(eval_dir, model_path, judge_model=None):
    """Remember which checkpoint consumers should read, including on a cache hit."""
    directory = Path(eval_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=directory, delete=False) as tmp:
        json.dump({"model_path": model_path, "judge_model": judge_model}, tmp)
    Path(tmp.name).replace(directory / "selection.json")
    return latest_full_log(directory, model_path=model_path, judge_model=judge_model)


def verify_full_logs(log_dir, params, model_path):
    for item in params:
        directory = Path(log_dir) / "evals" / item["eval_name"]
        if latest_full_log(directory, model_path=model_path, judge_model=item.get("judge_model")) is None:
            raise RuntimeError(f"Inspect produced no complete matching log for {model_path} in {directory}")


def expression_samples(path, ev, model):
    """Read the same response-only view for scoring and for checking archived judgments."""
    with ZipFile(path) as z:
        hdr = json.loads(z.read("header.json"))["eval"]
        if hdr["task_args"]["prompts_dir_name"] != EXPRESSION_EVALS[ev]:
            raise ValueError(f"Unexpected expression rubric for {ev} in {path}")
        checkpoint = (hdr.get("metadata") or {}).get("model_path")
        for n in sorted(_sample_names(z)):
            s = json.loads(z.read(n))
            inp = s["input"]
            question = inp if isinstance(inp, str) else next(m["content"] for m in reversed(inp) if m["role"] == "user")
            content = s["output"]["choices"][0]["message"]["content"]
            text = content if isinstance(content, str) else "".join(p["text"] for p in content if p["type"] == "text")
            # Replicate the response_only view, with visible text wrapped in <response> tags.
            yield {
                "eval": ev, "model": model, "sample_id": s["id"], "source_log": path.name,
                "checkpoint": checkpoint, "question": question, "answer": f"<response>\n{text}\n</response>",
            }
