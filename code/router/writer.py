"""Schema-validated CSV writer for output.csv.

validate() is the last line of defence on the AGENTS.md section 6.2
contract. It raises ContractViolation rather than writing a
subtly-wrong file, and it is also reachable standalone via
--validate-only so a previously written output.csv can be re-checked
without regenerating it.
"""
import csv
import os
from typing import Dict, List, Optional

from router import config

REQUIRED_COLUMNS = (
    "message_id",
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
)


class ContractViolation(Exception):
    """Raised when output rows violate the required submission contract."""


def _fail(problems):
    # type: (List[str]) -> None
    raise ContractViolation(
        "output contract violated (%d problem(s)):\n  - %s"
        % (len(problems), "\n  - ".join(problems))
    )


def validate(rows, ds):
    # type: (List[Dict[str, str]], object) -> None
    """Assert every contract requirement. Collects ALL problems before
    raising, so one run surfaces the full list rather than one at a time.
    """
    problems = []

    expected_ids = [r["message_id"] for r in ds.messages_rows]

    # 1. exactly one row per messages.csv message_id
    if len(rows) != len(expected_ids):
        problems.append(
            "row count is %d, expected %d (one per messages.csv row)"
            % (len(rows), len(expected_ids))
        )

    got_ids = [r.get("message_id") for r in rows]
    missing = [m for m in expected_ids if m not in set(got_ids)]
    extra = [m for m in got_ids if m not in set(expected_ids)]
    if missing:
        problems.append("missing predictions for %d message_id(s): %s" % (len(missing), missing[:10]))
    if extra:
        problems.append("unexpected message_id(s) not in messages.csv: %s" % extra[:10])
    dupes = sorted({m for m in got_ids if got_ids.count(m) > 1})
    if dupes:
        problems.append("duplicate message_id(s): %s" % dupes[:10])

    # 2. row order matches messages.csv exactly
    if got_ids != expected_ids:
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(got_ids, expected_ids)) if a != b),
            None,
        )
        if first_diff is not None:
            problems.append(
                "row order differs from messages.csv; first mismatch at index "
                "%d (got %r, expected %r)"
                % (first_diff, got_ids[first_diff], expected_ids[first_diff])
            )

    # 3. exact column names in exact order, per row
    for i, row in enumerate(rows):
        if tuple(row.keys()) != REQUIRED_COLUMNS:
            problems.append(
                "row %d (%s) has columns %r, expected exactly %r in order"
                % (i, row.get("message_id"), tuple(row.keys()), REQUIRED_COLUMNS)
            )
            break  # one report is enough; they are constructed uniformly

    # 4/5/6. per-row value checks
    for row in rows:
        mid = row.get("message_id")

        action = row.get("action")
        if action not in config.ALLOWED_ACTIONS:
            problems.append("%s: action %r not in %r" % (mid, action, config.ALLOWED_ACTIONS))

        mtype = row.get("message_type")
        if mtype not in config.ALLOWED_MESSAGE_TYPES:
            problems.append("%s: message_type %r not in the 11 allowed values" % (mid, mtype))

        reason = row.get("reason")
        if not reason or not str(reason).strip():
            problems.append("%s: reason is empty" % mid)

        raw_conf = row.get("confidence")
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            problems.append("%s: confidence %r is not a number" % (mid, raw_conf))
        else:
            if not (0.0 <= conf <= 1.0):
                problems.append("%s: confidence %s outside [0, 1]" % (mid, conf))

        evidence = row.get("evidence_message_ids")
        if evidence is None or evidence == "":
            problems.append("%s: evidence_message_ids is empty (use 'none')" % mid)
        elif evidence != "none":
            for eid in evidence.split(";"):
                if not eid:
                    problems.append("%s: evidence_message_ids has an empty element" % mid)
                elif eid not in ds.history_by_id:
                    problems.append(
                        "%s: evidence id %r does not exist in message_history.csv" % (mid, eid)
                    )

    if problems:
        _fail(problems)


def write(rows, ds, out_path):
    # type: (List[Dict[str, str]], object, str) -> None
    """Validate first, then write. A failing contract never produces a
    file, so a bad run cannot be mistaken for a good one.
    """
    validate(rows, ds)

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(REQUIRED_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_and_validate(path, ds):
    # type: (str, object) -> List[Dict[str, str]]
    """Re-check an existing CSV on disk (--validate-only)."""
    if not os.path.isfile(path):
        raise ContractViolation("no such output file: %s" % path)
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = tuple(reader.fieldnames or ())
        if header != REQUIRED_COLUMNS:
            raise ContractViolation(
                "header is %r, expected exactly %r in order" % (header, REQUIRED_COLUMNS)
            )
        rows = [dict(r) for r in reader]
    validate(rows, ds)
    return rows
