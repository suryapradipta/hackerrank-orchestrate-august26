#!/usr/bin/env python3
"""Ablation study: score the pipeline with individual components disabled.

Each configuration degrades exactly one thing, so the delta against the
full system attributes score to that component. All configurations share
the same message set (the 30 solved samples), the same retriever, and the
same reason canon unless the configuration says otherwise.

Run from the repo root:
    python3 code/evaluation/ablation.py
"""
import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from router import assemble as assemble_module  # noqa: E402
from router import config  # noqa: E402
from router import data as data_module  # noqa: E402
from router import decide as decide_module  # noqa: E402
from router import llm as llm_module  # noqa: E402
from router.safety import Finding, SafetyReport  # noqa: E402


def _blank_safety():
    nofire = Finding(False)
    return SafetyReport(
        injection=nofire, credential_harvesting=nofire,
        payment_pressure=nofire, impostor_business=nofire,
        chain_forward=nofire, unsafe_advice=nofire,
    )


def _strip_personalization(bundle):
    """Remove the per-(user, sender) and per-(user, business) engagement
    signals plus the receiver's own group state. Global sender reputation
    is LEFT IN -- this isolates personalization specifically, rather than
    conflating it with 'knows anything about the sender at all'.
    """
    b = dict(bundle)
    d = copy.deepcopy(bundle["dossier"])
    d["personal_engagement"] = None
    d["business_engagement"] = None
    d["business_relationship"] = None
    if d.get("group"):
        d["group"]["receiver_muted_group"] = None
        d["group"]["receiver_notifications_dismissed_30d"] = None
        d["group"]["receiver_role"] = None
    b["dossier"] = d
    return b


def _strip_media(bundle):
    """Remove OCR text, transcripts and all derived media facts, leaving
    only that a media attachment exists.
    """
    b = dict(bundle)
    b["media_understanding"] = None
    d = copy.deepcopy(bundle["dossier"])
    d.pop("media", None)
    b["dossier"] = d
    # Retrieval used effective_text; without media the row falls back to
    # its (often empty) message_text, which is the honest ablation.
    b["effective_text"] = bundle["message_row"].get("message_text") or ""
    return b


def _strip_deterministic(bundle):
    """LLM-only: no dossier features, no safety findings, no retrieved
    evidence. The model sees the message and nothing else.
    """
    b = dict(bundle)
    row = bundle["message_row"]
    b["dossier"] = {
        "message_id": row["message_id"],
        "conversation_type": row["conversation_type"],
        "created_at": row["created_at"],
        "media_type": row.get("media_type") or None,
    }
    b["safety_report"] = _blank_safety()
    b["evidence_candidates"] = []
    b["media_understanding"] = None
    return b


CONFIGS = [
    ("1. full system", {}),
    ("2. no personalization", {"transform": _strip_personalization}),
    ("3. no media understanding", {"transform": _strip_media}),
    ("4. no safety overrides", {"no_overrides": True}),
    ("5. LLM only (no deterministic)", {"transform": _strip_deterministic,
                                          "no_overrides": True}),
    ("6. rules only (no LLM)", {"no_llm": True}),
]


def score(ds, client, model, cfg_name, cfg):
    samples = ds.sample_messages_rows
    bundles = [assemble_module.assemble(ds, row) for row in samples]

    transform = cfg.get("transform")
    if transform:
        bundles = [transform(b) for b in bundles]

    drafts = {}
    if not cfg.get("no_llm"):
        drafts = llm_module.judge_many(client, model, bundles, log=None)

    # Disabling overrides is done by blanking the safety report the ARBITER
    # sees, after the LLM has already been given the real findings -- except
    # in config 5, where the transform already blanked them for both.
    action_hits = type_hits = reason_hits = 0
    tp = fp = fn = 0
    brier_sum = 0.0

    for row, bundle in zip(samples, bundles):
        arb_bundle = bundle
        if cfg.get("no_overrides"):
            arb_bundle = dict(bundle)
            arb_bundle["safety_report"] = _blank_safety()

        d = decide_module.decide(ds, arb_bundle, drafts.get(row["message_id"]))

        if d.action == row["action"]:
            action_hits += 1
        if d.message_type == row["message_type"]:
            type_hits += 1
        if d.reason_text == row["reason"]:
            reason_hits += 1

        gold_ev = set(i for i in row["evidence_message_ids"].split(";")
                      if i and i != "none")
        pred_ev = set(d.evidence_message_ids)
        tp += len(pred_ev & gold_ev)
        fp += len(pred_ev - gold_ev)
        fn += len(gold_ev - pred_ev)

        brier_sum += (d.confidence - (1.0 if d.action == row["action"] else 0.0)) ** 2

    n = len(samples)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "config": cfg_name,
        "action": action_hits / n,
        "type": type_hits / n,
        "reason": reason_hits / n,
        "evidence_f1": f1,
        "brier": brier_sum / n,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="evaluation/ablation.py")
    parser.parse_args(argv)

    ds = data_module.load()

    from openai import OpenAI

    api_key = config.get_openai_api_key()
    if not api_key:
        raise SystemExit("OPENAI_API_KEY not set")
    client = OpenAI(api_key=api_key)
    model = config.get_openai_model()

    results = []
    for name, cfg in CONFIGS:
        sys.stderr.write("running %s...\n" % name)
        sys.stderr.flush()
        results.append(score(ds, client, model, name, cfg))

    full = results[0]

    print()
    print("=" * 104)
    print("ABLATION STUDY -- 30 solved samples")
    print("=" * 104)
    print("%-32s %8s %8s %8s %10s %8s   %s"
          % ("configuration", "action", "type", "reason", "evid_F1", "Brier", "action delta"))
    print("-" * 104)
    for r in results:
        delta = r["action"] - full["action"]
        delta_s = "--" if r is full else ("%+.3f" % delta)
        print("%-32s %8.3f %8.3f %8.3f %10.3f %8.4f   %s"
              % (r["config"], r["action"], r["type"], r["reason"],
                 r["evidence_f1"], r["brier"], delta_s))
    print("-" * 104)
    print("Brier: lower is better. action delta: change vs the full system.")
    return results


if __name__ == "__main__":
    main()
