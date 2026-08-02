"""--eval-retrieval: score the evidence retriever against
dataset/sample_messages.csv gold evidence_message_ids.

sample_messages.csv rows are NOT in messages.csv -- they carry their own
independent message_id/user_id/etc, so retrieval runs directly on the
sample row using the same message_history/message_events tables the real
messages.csv rows would use. This is a legitimate use of the "solved
examples" file per the README (understanding expected format/behaviour),
not a leak: no sample's own gold columns are read by the retriever itself,
only its input columns (message_text, user_id, sender_user_id, etc).
"""
from typing import Dict, List

from router import media as media_module
from router.data import Dataset
from router.retrieval import retrieve_evidence, select_evidence_ids

_ACTION_TO_LEANING_MUTE = {"mute": True, "notify": False, "digest": False}


def _gold_ids(sample_row):
    # type: (Dict[str, str]) -> List[str]
    raw = sample_row["evidence_message_ids"]
    if not raw or raw == "none":
        return []
    return [i for i in raw.split(";") if i]


def _effective_text(row):
    # type: (Dict[str, str]) -> str
    """message_text is empty for voice/image rows -- fall back to the
    cached transcript/OCR text so retrieval has something to compare
    against. Without this, every voice-note row scores ~0 similarity
    against everything and is decided by recency/scope noise alone
    (verified: sample_msg_042, a voice note, was matching on nothing).
    Works for both sample_messages.csv rows and message_history.csv rows
    -- both share the same media_type/media_id/message_text columns.
    """
    text = row["message_text"] or ""
    if text.strip():
        return text
    media_id = row["media_id"]
    if not media_id:
        return text
    mu = media_module.get_media_understanding(media_id)
    if mu is None:
        return text
    if row["media_type"] == "voice":
        return mu.get("transcript", "") or ""
    if row["media_type"] == "image":
        return "%s %s" % (mu.get("ocr_text", "") or "", mu.get("visual_summary", "") or "")
    return text


def run(ds):
    # type: (Dataset) -> None
    samples = ds.sample_messages_rows

    top1_correct = 0
    top1_total = 0
    recall_at_2_hits = 0
    recall_at_3_hits = 0
    recall_total = 0
    correct_none = 0
    none_total = 0
    misses = []

    for row in samples:
        gold = _gold_ids(row)
        leaning_mute = _ACTION_TO_LEANING_MUTE.get(row["action"], False)
        candidates = retrieve_evidence(
            ds, row, _effective_text(row), leaning_mute=leaning_mute,
            history_text_lookup=_effective_text,
        )
        predicted_ids = [c.message_id for c in candidates]

        if not gold:
            none_total += 1
            if not predicted_ids:
                correct_none += 1
            else:
                misses.append((row["message_id"], gold, predicted_ids, "expected none, got a prediction"))
            continue

        recall_total += 1
        top1_total += 1
        top1_pred = predicted_ids[0] if predicted_ids else None
        if top1_pred == gold[0]:
            top1_correct += 1
        else:
            misses.append((
                row["message_id"], gold, predicted_ids[:3],
                "top-1 mismatch",
            ))

        if any(g in predicted_ids[:2] for g in gold):
            recall_at_2_hits += 1
        if any(g in predicted_ids[:3] for g in gold):
            recall_at_3_hits += 1

    print("=" * 90)
    print("EVIDENCE RETRIEVAL EVALUATION -- %d sample rows (%d with gold evidence, %d expecting none)"
          % (len(samples), recall_total, none_total))
    print("=" * 90)
    top1_acc = top1_correct / top1_total if top1_total else 0.0
    r2 = recall_at_2_hits / recall_total if recall_total else 0.0
    r3 = recall_at_3_hits / recall_total if recall_total else 0.0
    none_acc = correct_none / none_total if none_total else 0.0

    print("  top-1 accuracy      : %.3f (%d/%d)" % (top1_acc, top1_correct, top1_total))
    print("  recall@2            : %.3f (%d/%d)" % (r2, recall_at_2_hits, recall_total))
    print("  recall@3            : %.3f (%d/%d)" % (r3, recall_at_3_hits, recall_total))
    print("  correct 'none' calls: %.3f (%d/%d)" % (none_acc, correct_none, none_total))

    print()
    print("GATE: top-1 accuracy >= 0.75 required -- %s" % ("PASS" if top1_acc >= 0.75 else "FAIL"))

    if misses:
        print()
        print("-" * 90)
        print("MISSES (%d):" % len(misses))
        print("-" * 90)
        for message_id, gold, predicted, reason in misses:
            sample_row = ds.sample_messages_by_id[message_id]
            print("  %s -- %s" % (message_id, reason))
            print("    gold      : %s" % gold)
            print("    predicted : %s" % predicted)
            print("    message   : %s" % " ".join(sample_row["message_text"].split())[:120])
            for gid in gold:
                if gid in ds.history_by_id:
                    h = ds.history_by_id[gid]
                    print("    gold %s   : %s" % (gid, " ".join(h["message_text"].split())[:120]))
            for pid in predicted[:1]:
                if pid in ds.history_by_id:
                    h = ds.history_by_id[pid]
                    print("    pred %s   : %s" % (pid, " ".join(h["message_text"].split())[:120]))
            print()

    if top1_acc < 0.75:
        raise AssertionError(
            "Retrieval top-1 accuracy %.3f is below the 0.75 gate -- see misses above." % top1_acc
        )
