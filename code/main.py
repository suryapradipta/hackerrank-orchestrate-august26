#!/usr/bin/env python3
"""Message Notification Router -- CLI entry point.

Run from the repo root:
    python3 code/main.py

See code/README.md for full setup and usage once written (Phase 10).
"""
import sys

# Fail loudly on unsupported interpreters rather than hitting a cryptic
# SyntaxError deep in a module (e.g. `X | Y` unions, `match`, py3.9+ typing).
if sys.version_info[:2] < (3, 8):
    sys.stderr.write(
        "ERROR: this project requires Python 3.8 or newer "
        "(found %d.%d).\n" % (sys.version_info[0], sys.version_info[1])
    )
    sys.exit(1)

import argparse  # noqa: E402
import os  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from router import assemble as assemble_module  # noqa: E402
from router import config  # noqa: E402
from router import data as data_module  # noqa: E402
from router import decide as decide_module  # noqa: E402
from router import eval_retrieval as eval_retrieval_module  # noqa: E402
from router import features as features_module  # noqa: E402
from router import llm as llm_module  # noqa: E402
from router import media as media_module  # noqa: E402
from router import report as report_module  # noqa: E402
from router import writer as writer_module  # noqa: E402


def _make_openai_client(required=True):
    """Build an OpenAI client, or return None when no key is available and
    the caller can proceed without one.

    Constructing this eagerly defeats the point of shipping the response
    cache: with every request already cached, a grader who has no API key
    can still reproduce output.csv exactly, and demanding a key up front
    would block that. The client is therefore created lazily and only
    dereferenced on an actual cache miss -- see LazyClient below.
    """
    from openai import OpenAI

    api_key = config.get_openai_api_key()
    if not api_key:
        if required:
            raise RuntimeError(
                "OPENAI_API_KEY not set (checked process env and .env)."
            )
        return None
    return OpenAI(api_key=api_key)


class LazyClient(object):
    """Defers both client construction and the missing-key error until an
    attribute is actually touched, which only happens on a cache miss.
    Fully-cached runs therefore need no key at all.
    """

    def __init__(self):
        self._client = None

    def _resolve(self):
        if self._client is None:
            self._client = _make_openai_client(required=True)
        return self._client

    def __getattr__(self, name):
        return getattr(self._resolve(), name)


def run_pipeline(ds, use_llm=True, log=print):
    """Assemble -> judge -> arbitrate for every messages.csv row.
    Returns (rows, decisions) with rows in messages.csv order.
    """
    client = LazyClient() if use_llm else None
    model = config.get_openai_model()

    bundles = [assemble_module.assemble(ds, row) for row in ds.messages_rows]

    drafts = {}
    if use_llm:
        log("Judging %d messages (max_workers=%d)..." % (len(bundles), llm_module.MAX_WORKERS))
        drafts = llm_module.judge_many(client, model, bundles, log=log)

    decisions = []
    for bundle in bundles:
        mid = bundle["message_row"]["message_id"]
        decisions.append(decide_module.decide(ds, bundle, drafts.get(mid)))

    rows = [d.to_row() for d in decisions]
    return rows, decisions


def build_arg_parser():
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Route dataset/messages.csv into output.csv "
                     "(notify / digest / mute).",
    )
    parser.add_argument(
        "--out",
        default=config.OUTPUT_CSV,
        help="Path to write predictions CSV (default: dataset/output.csv)",
    )
    parser.add_argument(
        "--data-report",
        action="store_true",
        help="Print the join/integrity report and exit (Phase 1.2).",
    )
    parser.add_argument(
        "--dossier",
        metavar="MESSAGE_ID",
        default=None,
        help="Print the full feature dossier for one message id and exit "
             "(Phase 2.2).",
    )
    parser.add_argument(
        "--media-dry-run",
        action="store_true",
        help="Print the media inventory (magic-byte sniff, size, "
             "downscale estimate) for all 33 files and exit. Makes NO "
             "API calls (Phase 4.1).",
    )
    parser.add_argument(
        "--refresh-media",
        action="store_true",
        help="Re-run OCR/ASR over all media files and rewrite the cache "
             "(Phase 4.2, requires OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--media-only",
        action="store_true",
        help="Combined with --refresh-media: build the media cache and "
             "exit without running the full pipeline.",
    )
    parser.add_argument(
        "--show-prompt",
        metavar="MESSAGE_ID",
        default=None,
        help="Print the exact system + user prompt that would be sent for "
             "one message id, then exit. Makes NO API calls (Phase 7.1).",
    )
    parser.add_argument(
        "--topic-match",
        action="store_true",
        help="With --show-prompt: also run the per-message image/text "
             "agreement check (costs one extra API call per image).",
    )
    parser.add_argument(
        "--eval-retrieval",
        action="store_true",
        help="Score the evidence retriever against sample_messages.csv "
             "gold evidence ids and exit (Phase 5.2).",
    )
    parser.add_argument(
        "--explain",
        metavar="MESSAGE_ID",
        default=None,
        help="Print the full decision trace for one message id and exit "
             "(Phase 8).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate an existing output CSV against the contract in "
             "AGENTS.md section 6.2 and exit.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Run the deterministic feature + safety layers only, "
             "skipping the LLM judge entirely.",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Each flag below is wired up in the phase named in its help text.
    # Scaffold intentionally raises for unimplemented paths rather than
    # silently no-op-ing, so a premature invocation fails loudly.
    if args.data_report:
        ds = data_module.load()
        report_module.run(ds)
        return
    if args.dossier:
        import json

        ds = data_module.load()
        message_row = ds.messages_by_id.get(args.dossier)
        if message_row is None:
            raise KeyError(
                "%r not found in messages.csv" % args.dossier
            )
        dossier = features_module.build_dossier(ds, message_row)
        print(json.dumps(dossier, indent=2, sort_keys=True, ensure_ascii=False))
        return
    if args.media_dry_run:
        ds = data_module.load()
        media_module.print_dry_run_report(ds)
        return
    if args.refresh_media:
        from openai import OpenAI

        api_key = config.get_openai_api_key()
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY not set (checked process env and .env). "
                "--refresh-media requires it."
            )
        ds = data_module.load()
        client = OpenAI(api_key=api_key)
        media_module.build_media_understanding(
            client,
            ds,
            vision_model=config.get_openai_vision_model(),
            transcription_model=config.get_openai_transcription_model(),
        )
        if args.media_only:
            return
        raise NotImplementedError(
            "--refresh-media without --media-only would continue into the "
            "full pipeline run, which lands in Phase 8."
        )
    if args.show_prompt:
        ds = data_module.load()
        message_row = ds.messages_by_id.get(args.show_prompt) or \
            ds.sample_messages_by_id.get(args.show_prompt)
        if message_row is None:
            raise KeyError(
                "%r not found in messages.csv or sample_messages.csv" % args.show_prompt
            )
        topic_client = None
        if args.topic_match:
            from openai import OpenAI

            api_key = config.get_openai_api_key()
            if not api_key:
                raise RuntimeError("--topic-match requires OPENAI_API_KEY")
            topic_client = OpenAI(api_key=api_key)
        bundle = assemble_module.assemble(
            ds, message_row,
            topic_match_client=topic_client,
            topic_match_model=config.get_openai_vision_model(),
        )
        system_prompt = llm_module.render_system_prompt()
        user_prompt = llm_module.render_user_prompt(
            bundle["message_row"], bundle["dossier"], bundle["safety_report"],
            bundle["evidence_candidates"], bundle["media_understanding"],
        )
        print("#" * 100)
        print("# SYSTEM TURN  (static file, no message-derived interpolation)")
        print("#" * 100)
        print(system_prompt)
        print()
        print("#" * 100)
        print("# USER TURN")
        print("#" * 100)
        print(user_prompt)
        return
    if args.eval_retrieval:
        ds = data_module.load()
        eval_retrieval_module.run(ds)
        return
    if args.explain:
        ds = data_module.load()
        message_row = ds.messages_by_id.get(args.explain)
        if message_row is None:
            raise KeyError("%r not found in messages.csv" % args.explain)
        bundle = assemble_module.assemble(ds, message_row)

        draft = None
        if not args.no_llm:
            client = _make_openai_client()
            draft = llm_module.judge_one(
                client, config.get_openai_model(),
                bundle["message_row"], bundle["dossier"], bundle["safety_report"],
                bundle["evidence_candidates"], bundle["media_understanding"],
            )

        decision = decide_module.decide(ds, bundle, draft)

        print("=" * 88)
        print("DECISION TRACE -- %s" % args.explain)
        print("=" * 88)
        text = " ".join((message_row["message_text"] or "").split())
        print("  text        : %s" % (text[:200] if text else "(empty)"))
        print("  media       : %s %s" % (message_row["media_type"] or "-", message_row["media_id"] or ""))
        print("  user/sender : %s <- %s%s"
              % (message_row["user_id"],
                 message_row["sender_user_id"] or message_row["business_id"] or "?",
                 " (group %s)" % message_row["group_id"] if message_row["group_id"] else ""))
        print()
        print("  DETECTORS")
        for name in bundle["safety_report"].__slots__:
            finding = getattr(bundle["safety_report"], name)
            mark = "FIRED" if finding.fired else "  -  "
            print("    [%s] %-24s %s" % (mark, name, finding.explanation if finding.fired else ""))
        print()
        print("  TRACE")
        for line in decision.trace:
            print("    %s" % line)
        print()
        print("  FINAL")
        print("    action       : %s" % decision.action)
        print("    message_type : %s" % decision.message_type)
        print("    reason_key   : %s" % decision.reason_key)
        print("    reason       : %s" % decision.reason_text)
        print("    confidence   : %.2f" % decision.confidence)
        print("    evidence     : %s" % (";".join(decision.evidence_message_ids) or "none"))
        print("    override     : %s" % (decision.override_applied or "none (LLM draft accepted)"))
        return

    if args.validate_only:
        ds = data_module.load()
        rows = writer_module.load_and_validate(args.out, ds)
        print("CONTRACT OK -- %s: %d rows, all checks passed." % (args.out, len(rows)))
        return

    # Full pipeline run.
    ds = data_module.load()
    rows, decisions = run_pipeline(ds, use_llm=not args.no_llm)
    writer_module.write(rows, ds, args.out)

    import collections

    print()
    print("Wrote %d rows to %s" % (len(rows), args.out))
    print("  action distribution      : %s"
          % dict(collections.Counter(r["action"] for r in rows)))
    print("  message_type distribution: %s"
          % dict(collections.Counter(r["message_type"] for r in rows)))
    print("  overrides applied        : %s"
          % dict(collections.Counter(
              d.override_applied for d in decisions if d.override_applied)))
    print("  rows citing evidence     : %d/%d"
          % (sum(1 for r in rows if r["evidence_message_ids"] != "none"), len(rows)))


if __name__ == "__main__":
    main()
