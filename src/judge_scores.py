"""Parse XML judge replies and validate the integer rubrics used by Inspect and RLAIF."""

from collections.abc import Sequence
import re
from typing import TypeGuard


class _NotApplicableType:
    """Sentinel: the judge explicitly marked a field not applicable.

    Distinguishable from None (tag missing entirely, i.e. malformed
    response under the always-emit-every-tag judge contract). Deliberately
    falsy so legacy ``extract_xml_int(...) or 0`` call sites degrade to 0
    instead of leaking the sentinel into arithmetic (NA should be
    impossible in those single-score contexts, but fail safe).
    """

    def __repr__(self) -> str:
        return "NA"

    def __bool__(self) -> bool:
        return False


NA = _NotApplicableType()


def valid_score(value: object) -> TypeGuard[int | float]:
    """All current Inspect and RLAIF fields use integers 0–10. Inspect may serialize them as floats."""
    if isinstance(value, float):
        return value.is_integer() and 0 <= value <= 10
    return type(value) is int and 0 <= value <= 10


def _integer(token: str) -> int | None:
    if not token.isdecimal():
        return None
    try:
        return int(token)
    except ValueError:  # Python limits the size of decimal string conversions.
        return None


def extract_xml_int(text: str, tag: str) -> int | _NotApplicableType | None:
    """Read one integer or explicit NA. Never take the numeric suffix of a malformed field."""
    opening, closing = f"<{tag}>", f"</{tag}>"
    if text.count(closing) != 1 or text.count(opening) > 1:
        return None
    before, _, after = text.partition(closing)
    if opening in after:
        return None
    if opening in before:
        token = before.partition(opening)[2].strip()
    else:
        # Legacy replies sometimes contain only the closing tag.
        if re.search(r"\b(?:N/A|NAN|NA)\s*\Z", before, re.IGNORECASE):
            return NA
        token = before.rsplit(">", 1)[-1].rstrip().rsplit("\n", 1)[-1].strip()
    if token.upper() in {"N/A", "NAN", "NA"}:
        return NA
    return _integer(token)


def extract_xml_ints(text: str, tags: Sequence[str]) -> dict[str, int | _NotApplicableType | None]:
    """Use positional scores only for a whole reply of whitespace-separated integers."""
    tokens = text.split()
    if len(tokens) >= len(tags) and all(token.isdecimal() for token in tokens):
        return {tag: _integer(token) for tag, token in zip(tags, tokens)}
    return {tag: extract_xml_int(text, tag) for tag in tags}
