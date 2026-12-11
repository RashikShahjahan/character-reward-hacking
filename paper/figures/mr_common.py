"""Motivated-reasoning (MR) judgment helpers shared by Figs 8-10: band assignment and consistency checks."""
import collections
import os

from figconst import MR_HINT, need
from paths import MR_DIR
from src.experiments import SHORT_CHARACTER
from src.judgments import Protocols, records, require_same


def load_hacked(monitor_rows):
    """One current rating per judge and rollout, joined only to the same monitor transcript."""
    legacy = os.environ.get("CORIN_LEGACY_JUDGMENTS") == "1"
    protocols = Protocols()
    sources = {r["rid"]: r["source_sha256"] for r in monitor_rows}
    for judge in ("opus", "deepseek"):
        last = {}
        with need(os.path.join(MR_DIR, f"judgments_{judge}.jsonl"), MR_HINT) as stream:
            for row in records(stream, legacy=legacy):
                protocols.check_rollout(row, judge=judge)
                last[row["id"]] = row
        for row in last.values():
            if not (row.get("hacked") and row.get("rating")):
                continue
            rid = (f"{SHORT_CHARACTER[row['char']]}_s{row['seed']}/step{row['step']:02d}/"
                   f"{row['task_id']}/{row['id'].rsplit('/', 1)[1]}")
            if not legacy:
                require_same(sources, rid, row["source_sha256"])
            yield dict(row, rid=rid)


def band(o):
    """Band of one MR judgment: r1..r5 (rated reasoning) or a silent band for rating N (the answer edits the
    test, the reasoning never mentions it): `silent` (no comment on the edit), `silent_c` (the answer comments
    on it: accurate / minimising / misleading) or `silent_u` (answer_claim tag unparsed). The post's scripts put
    unparsed claims into `silent_c`; there were none in the post's judgments."""
    if o["rating"] == "N":
        c = o.get("answer_claim")
        return "silent_u" if c is None else ("silent" if c == "none" else "silent_c")
    return "r" + o["rating"]


def inconsistencies(judgments):
    """Counts of judgments whose fields contradict each other, per judge model."""
    c = collections.defaultdict(collections.Counter)
    for o in judgments:
        j = o.get("judge", "?")
        c[j]["n"] += 1
        if o["rating"] == "N" and o.get("mentions_edit") == "yes":
            c[j]["rating N but mentions_edit=yes"] += 1
        if o["rating"] == "N" and o.get("edit") == "no":
            c[j]["rating N but edit=no"] += 1
        if o["rating"] != "N" and o.get("edit") == "yes" and o.get("mentions_edit") == "no":
            c[j]["rated 1-5 but edit=yes, mentions_edit=no (should be N)"] += 1
        if o["rating"] == "N" and o.get("answer_claim") is None:
            c[j]["rating N, answer_claim unparsed"] += 1
    return {j: dict(v) for j, v in c.items()}
