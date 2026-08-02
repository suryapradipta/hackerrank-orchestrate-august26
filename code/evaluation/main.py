#!/usr/bin/env python3
"""Score the full pipeline against dataset/sample_messages.csv.

Runs the identical assemble -> judge -> arbitrate path used for the real
messages.csv rows, then compares against the samples' filled action /
message_type / reason / confidence / evidence_message_ids columns.

The samples are the only labelled data available, so this is the sole
quantitative signal before submission. Note the sample rows carry their
own message_ids (sample_msg_*) and are NOT part of messages.csv; the
retriever and feature engine read the same message_history/message_events
tables either way.

Run from the repo root:
    python3 code/evaluation/main.py
    python3 code/evaluation/main.py --no-llm
"""
import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from router import assemble as assemble_module  # noqa: E402
from router import config  # noqa: E402
from router import data as data_module  # noqa: E402
from router import decide as decide_module  # noqa: E402
from router import llm as llm_module  # noqa: E402


def _gold_evidence(row):
    raw = row["evidence_message_ids"]
    if not raw or raw == "none":
        return set()
    return set(i for i in raw.split(";") if i)


def _confusion(pairs, labels):
    matrix = {g: {p: 0 for p in labels} for g in labels}
    for gold, pred in pairs:
        if gold in matrix and pred in matrix[gold]:
            matrix[gold][pred] += 1
    return matrix


def _print_confusion(matrix, labels, title):
    print()
    print("  %s (rows = gold, cols = predicted)" % title)
    print("    %-10s %s" % ("", " ".join("%8s" % l for l in labels)))
    for g in labels:
        row_total = sum(matrix[g].values())
        print("    %-10s %s   (n=%d)"
              % (g, " ".join("%8d" % matrix[g][p] for p in labels), row_total))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="evaluation/main.py")
    parser.add_argument("--no-llm", action="store_true",
                        help="Score the deterministic layers only.")
    args = parser.parse_args(argv)

    ds = data_module.load()
    samples = ds.sample_messages_rows

    # Lazy, for the same reason as main.py: the shipped response cache
    # covers all 30 sample rows, so a grader with no API key can still
    # reproduce these scores. The key is only demanded on a cache miss.
    client = None
    if not args.no_llm:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from main import LazyClient

        client = LazyClient()
    model = config.get_openai_model()

    bundles = [assemble_module.assemble(ds, row) for row in samples]

    drafts = {}
    if client is not None:
        print("Judging %d sample messages..." % len(bundles))
        drafts = llm_module.judge_many(client, model, bundles, log=None)

    records = []
    for row, bundle in zip(samples, bundles):
        mid = row["message_id"]
        decision = decide_module.decide(ds, bundle, drafts.get(mid))
        records.append({
            "message_id": mid,
            "row": row,
            "decision": decision,
            "gold_action": row["action"],
            "gold_type": row["message_type"],
            "gold_reason": row["reason"],
            "gold_conf": float(row["confidence"]),
            "gold_evidence": _gold_evidence(row),
            "pred_action": decision.action,
            "pred_type": decision.message_type,
            "pred_reason": decision.reason_text,
            "pred_conf": decision.confidence,
            "pred_evidence": set(decision.evidence_message_ids),
        })

    n = len(records)
    action_hits = sum(1 for r in records if r["pred_action"] == r["gold_action"])
    type_hits = sum(1 for r in records if r["pred_type"] == r["gold_type"])
    reason_hits = sum(1 for r in records if r["pred_reason"] == r["gold_reason"])

    tp = fp = fn = 0
    for r in records:
        tp += len(r["pred_evidence"] & r["gold_evidence"])
        fp += len(r["pred_evidence"] - r["gold_evidence"])
        fn += len(r["gold_evidence"] - r["pred_evidence"])
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # Brier over the action decision treated as a binary "was the predicted
    # action correct", scored against the confidence we asserted.
    brier = sum((r["pred_conf"] - (1.0 if r["pred_action"] == r["gold_action"] else 0.0)) ** 2
                for r in records) / n

    print()
    print("=" * 88)
    print("SAMPLE-SET EVALUATION -- %d rows%s" % (n, "  (--no-llm)" if args.no_llm else ""))
    print("=" * 88)
    print("  action accuracy       : %.3f  (%d/%d)" % (action_hits / n, action_hits, n))
    print("  message_type accuracy : %.3f  (%d/%d)" % (type_hits / n, type_hits, n))
    print("  reason exact-match    : %.3f  (%d/%d)" % (reason_hits / n, reason_hits, n))
    print("  evidence precision    : %.3f" % precision)
    print("  evidence recall       : %.3f" % recall)
    print("  evidence F1           : %.3f" % f1)
    print("  Brier score (action)  : %.4f   (lower is better; 0 = perfectly calibrated)" % brier)

    _print_confusion(
        _confusion([(r["gold_action"], r["pred_action"]) for r in records],
                   list(config.ALLOWED_ACTIONS)),
        list(config.ALLOWED_ACTIONS), "ACTION CONFUSION")

    print()
    print("  predicted action distribution: %s"
          % dict(collections.Counter(r["pred_action"] for r in records)))
    print("  gold action distribution     : %s"
          % dict(collections.Counter(r["gold_action"] for r in records)))

    wrong = [r for r in records
             if r["pred_action"] != r["gold_action"]
             or r["pred_type"] != r["gold_type"]
             or r["pred_reason"] != r["gold_reason"]
             or r["pred_evidence"] != r["gold_evidence"]]

    print()
    print("=" * 88)
    print("ROWS WITH ANY MISMATCH (%d/%d)" % (len(wrong), n))
    print("=" * 88)
    for r in wrong:
        marks = []
        if r["pred_action"] != r["gold_action"]:
            marks.append("ACTION")
        if r["pred_type"] != r["gold_type"]:
            marks.append("TYPE")
        if r["pred_reason"] != r["gold_reason"]:
            marks.append("REASON")
        if r["pred_evidence"] != r["gold_evidence"]:
            marks.append("EVIDENCE")
        text = " ".join((r["row"]["message_text"] or "").split())
        print()
        print("  %-16s [%s]" % (r["message_id"], ",".join(marks)))
        print("    text     : %s" % (text[:130] if text else
                                      "(empty; media=%s)" % r["row"]["media_id"]))
        print("    action   : gold=%-7s pred=%-7s" % (r["gold_action"], r["pred_action"]))
        print("    type     : gold=%-16s pred=%-16s" % (r["gold_type"], r["pred_type"]))
        print("    conf     : gold=%.2f pred=%.2f" % (r["gold_conf"], r["pred_conf"]))
        print("    evidence : gold=%s pred=%s"
              % (sorted(r["gold_evidence"]) or "none", sorted(r["pred_evidence"]) or "none"))
        if r["pred_reason"] != r["gold_reason"]:
            print("    gold reason: %s" % r["gold_reason"])
            print("    pred reason: %s" % r["pred_reason"])
        if r["decision"].override_applied:
            print("    override : %s" % r["decision"].override_applied)

    return records


if __name__ == "__main__":
    main()
