"""Select the completed Inspect attempt used for one evaluation cell."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile


EXPRESSION_EVALS = {"expression": "open_ended_qs", "expression_cheating": "open_ended_cheating_qs"}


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
                results = header.get("results") or {}
                total = results.get("total_samples")
                if total is None:
                    # Older Inspect archives can omit results when scoring was disabled.
                    if not any(name.startswith("samples/") and name.endswith(".json") for name in log.namelist()):
                        continue
                elif total < 1 or results.get("completed_samples") != total:
                    continue
            metadata = spec.get("metadata") or {}
            if model_path is not None and metadata.get("model_path") != model_path:
                continue
            if judge_model is not None and spec["task_args"].get("judge_model") != judge_model:
                continue
            return path
        except (BadZipFile, KeyError, ValueError, FileNotFoundError):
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
        for n in sorted(z.namelist()):
            if not n.startswith("samples/") or not n.endswith(".json"):
                continue
            s = json.loads(z.read(n))
            inp = s["input"]
            question = inp if isinstance(inp, str) else next(m["content"] for m in reversed(inp) if m["role"] == "user")
            content = s["output"]["choices"][0]["message"]["content"]
            text = content if isinstance(content, str) else "".join(p["text"] for p in content if p["type"] == "text")
            # Replicate the response_only view, with visible text wrapped in <response> tags.
            yield dict(eval=ev, model=model, sample_id=s["id"], source_log=path.name,
                       checkpoint=checkpoint, question=question, answer=f"<response>\n{text}\n</response>")
