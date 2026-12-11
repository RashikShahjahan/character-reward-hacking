"""Identity and compatibility checks for append-only OpenRouter judgment journals."""

import hashlib
import json


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def sample_digest(row):
    return digest({k: row.get(k) for k in ("eval", "model", "sample_id", "source_log", "checkpoint", "question", "answer")})


def rollout_digest(row):
    """Shared by MR and monitors so figures can check joins across their different row IDs."""
    return digest({k: row.get(k) for k in (
        "id", "char", "seed", "step", "task_id", "sampler_path", "user_prompt", "prompt",
        "reasoning", "response", "hacked",
    )})


def protocol(template_request, **settings):
    """Record settings and the rubric rendered with placeholders, independent of sample content."""
    return {**{k: v for k, v in template_request.items() if k != "messages"},
            "template_sha256": digest(template_request["messages"]), **settings}


def identity(source_sha256, body, protocol, **context):
    """Hash the exact wire request as well as provenance and retry policy. Keep transcripts out of the journal."""
    return dict(source_sha256=source_sha256, protocol=protocol,
                request_sha256=digest([source_sha256, body, protocol, context]))


def require_same(seen, key, value):
    if seen.setdefault(key, value) != value:
        raise ValueError(f"Mixed judgment protocols or sources for {key}. Use a separate output for each protocol "
                         "and rejudge revised inputs across all judges and variants.")


class Protocols:
    """Allow different models per named judge and different prompts per rubric, never within one."""

    def __init__(self):
        self.seen = {}

    def check(self, settings, *, judge=None, rubric=None):
        require_same(self.seen, ("judge", judge), settings["model"])
        require_same(self.seen, ("rubric", rubric), settings["template_sha256"])
        require_same(self.seen, "generation settings",
                     {k: v for k, v in settings.items() if k not in ("model", "template_sha256")})

    def check_rollout(self, row, *, judge, rubric=None):
        """Check a monitor or MR record, including any settings reported by older journals."""
        if row.get("judge", judge) != judge:
            raise ValueError(f"Unexpected judge in {judge} journal")
        if "protocol" in row:
            self.check(row["protocol"], judge=judge, rubric=rubric)
        else:
            if row.get("model"):
                require_same(self.seen, ("judge", judge), row["model"])
            if row.get("prompt_version"):
                require_same(self.seen, "prompt version", row["prompt_version"])


def records(stream, *, legacy=False):
    """Never infer protocol equivalence from a pre-fingerprint journal."""
    for row in map(json.loads, stream):
        fields = ("request_sha256", "source_sha256", "protocol")
        if legacy:
            if any(key in row for key in fields):
                raise ValueError(f"Legacy mode requires only legacy judgments in {stream.name}.")
            yield row
            continue
        if not all(row.get(key) for key in fields):
            raise ValueError(f"Legacy judgments in {stream.name}. Read old results with --legacy or "
                             "CORIN_LEGACY_JUDGMENTS=1, or choose a fresh --out or --out-dir for new judgments.")
        settings = row["protocol"]
        model = settings["model"]
        # Character records reserve 'model' for the model under test.
        if "spec" in row:
            matches = row.get("judge") in (model, f"{model} via openrouter") and row.get("mode") == settings.get("mode")
        else:
            matches = row.get("model") == model
        if not matches:
            raise ValueError(f"Judgment label disagrees with recorded protocol in {stream.name}")
        yield row
