"""--data-report: a fail-loud integrity report over the loaded Dataset.

This is deliberately not "pretty" logging -- every section either proves an
invariant the rest of the pipeline depends on, or lists the exceptions to it
explicitly, so a broken join surfaces here rather than as silent empty
features three phases downstream.
"""
from typing import List

from router.data import Dataset, DataIntegrityError


_CSV_FILES = (
    ("messages.csv", "messages_rows"),
    ("sample_messages.csv", "sample_messages_rows"),
    ("users.csv", "users_rows"),
    ("groups.csv", "groups_rows"),
    ("group_members.csv", "group_members_rows"),
    ("business_accounts.csv", "business_accounts_rows"),
    ("user_business_history.csv", "user_business_history_rows"),
    ("message_history.csv", "message_history_rows"),
    ("message_events.csv", "message_events_rows"),
    ("images.csv", "images_rows"),
    ("voice_notes.csv", "voice_notes_rows"),
    ("daily_notification_summary.csv", "daily_notification_summary_rows"),
)


def _section(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def _row_counts(ds):
    # type: (Dataset) -> None
    _section("[1] Row counts per file")
    for filename, attr in _CSV_FILES:
        n = len(getattr(ds, attr))
        print("    %-34s %5d rows" % (filename, n))


def _message_join_resolution(ds):
    # type: (Dataset) -> List[str]
    """For all messages.csv rows, count how many resolve against each
    reference table. Returns the list of unresolved detail lines so callers
    can decide whether to raise.
    """
    _section("[2] Join resolution for the %d rows in messages.csv" % len(ds.messages_rows))

    n = len(ds.messages_rows)
    missing_user = []
    missing_group = []
    missing_group_member = []
    missing_business = []
    missing_ubh = []  # expected to be non-empty -- absence is a signal, not an error

    for row in ds.messages_rows:
        mid = row["message_id"]
        uid = row["user_id"]
        gid = row["group_id"]
        bid = row["business_id"]

        if uid not in ds.users_by_id:
            missing_user.append(mid)
        if gid:
            if gid not in ds.groups_by_id:
                missing_group.append(mid)
            if ds.group_member(gid, uid) is None:
                missing_group_member.append(mid)
        if bid:
            if bid not in ds.business_by_id:
                missing_business.append(mid)
            if ds.user_business_history(uid, bid) is None:
                missing_ubh.append((mid, uid, bid))

    print("    users.csv             : %d/%d resolve (missing: %s)"
          % (n - len(missing_user), n, missing_user or "none"))
    print("    groups.csv            : %d/%d group-bearing rows resolve (missing: %s)"
          % (sum(1 for r in ds.messages_rows if r["group_id"]) - len(missing_group),
             sum(1 for r in ds.messages_rows if r["group_id"]),
             missing_group or "none"))
    print("    group_members.csv     : %d/%d group-bearing rows resolve (missing: %s)"
          % (sum(1 for r in ds.messages_rows if r["group_id"]) - len(missing_group_member),
             sum(1 for r in ds.messages_rows if r["group_id"]),
             missing_group_member or "none"))
    print("    business_accounts.csv : %d/%d business-bearing rows resolve (missing: %s)"
          % (sum(1 for r in ds.messages_rows if r["business_id"]) - len(missing_business),
             sum(1 for r in ds.messages_rows if r["business_id"]),
             missing_business or "none"))

    n_biz_rows = sum(1 for r in ds.messages_rows if r["business_id"])
    print("    user_business_history.csv: %d/%d business-bearing rows have a prior-relationship row"
          % (n_biz_rows - len(missing_ubh), n_biz_rows))

    hard_failures = missing_user + missing_group + missing_group_member + missing_business
    return hard_failures, missing_ubh


def _missing_user_business_history(missing_ubh):
    # type: (List) -> None
    _section("[3] (user, business) pairs with no user_business_history row (%d expected)"
              % len(missing_ubh))
    for mid, uid, bid in sorted(missing_ubh, key=lambda t: t[0]):
        print("    %-16s user=%-8s business=%-14s -> no_prior_relationship"
              % (mid, uid, bid))


def _history_event_counts_per_user(ds):
    # type: (Dataset) -> None
    _section("[4] message_history row count per receiving user of messages.csv "
              "(flagging < 3)")
    receiving_users = sorted(set(r["user_id"] for r in ds.messages_rows))
    low = []
    for uid in receiving_users:
        n = len(ds.history_by_user.get(uid, []))
        flag = "  <-- FLAG: < 3 history rows" if n < 3 else ""
        if flag:
            low.append(uid)
        print("    %-8s %3d history rows%s" % (uid, n, flag))
    print()
    if low:
        print("    FLAGGED users with thin history: %s" % low)
    else:
        print("    No receiving user has fewer than 3 history rows.")


def _history_events_one_to_one(ds):
    # type: (Dataset) -> List[str]
    _section("[5] message_history <-> message_events 1:1 check across %d rows"
              % len(ds.message_history_rows))

    problems = []

    # Every history row must have exactly one matching event, keyed by
    # (user_id, message_id) -- not just message_id, since the same
    # historical message_id could in principle differ by user.
    history_keys = [(r["user_id"], r["message_id"]) for r in ds.message_history_rows]
    if len(history_keys) != len(set(history_keys)):
        problems.append("message_history.csv has duplicate (user_id, message_id) keys")

    missing_event = [k for k in history_keys if k not in ds.events_by_user_message]
    if missing_event:
        problems.append(
            "%d history rows have no matching event: %s"
            % (len(missing_event), missing_event[:5])
        )

    event_keys = [(r["user_id"], r["message_id"]) for r in ds.message_events_rows]
    if len(event_keys) != len(set(event_keys)):
        problems.append("message_events.csv has duplicate (user_id, message_id) keys")

    orphan_events = [k for k in event_keys if k not in {(r["user_id"], r["message_id"])
                                                         for r in ds.message_history_rows}]
    if orphan_events:
        problems.append(
            "%d events have no matching history row: %s"
            % (len(orphan_events), orphan_events[:5])
        )

    print("    history rows        : %d" % len(ds.message_history_rows))
    print("    event rows          : %d" % len(ds.message_events_rows))
    print("    unique history keys : %d" % len(set(history_keys)))
    print("    unique event keys   : %d" % len(set(event_keys)))
    print("    history rows w/ event  : %d/%d" % (len(history_keys) - len(missing_event), len(history_keys)))
    print("    event rows w/ history  : %d/%d" % (len(event_keys) - len(orphan_events), len(event_keys)))

    if problems:
        print()
        print("    PROBLEMS:")
        for p in problems:
            print("      - %s" % p)
    else:
        print()
        print("    CONFIRMED: message_history <-> message_events is exactly 1:1 "
              "across all %d rows." % len(ds.message_history_rows))

    return problems


def run(ds):
    # type: (Dataset) -> None
    """Run the full integrity report. Raises DataIntegrityError on any hard
    failure (a join that MUST resolve for the pipeline to be meaningful).
    The user_business_history gaps and the >=3-history flag are informational
    -- they are documented, expected signals, not failures.
    """
    _row_counts(ds)
    hard_failures, missing_ubh = _message_join_resolution(ds)
    _missing_user_business_history(missing_ubh)
    _history_event_counts_per_user(ds)
    event_problems = _history_events_one_to_one(ds)

    _section("RESULT")
    if hard_failures or event_problems:
        print("    FAILED -- see problems above.")
        raise DataIntegrityError(
            "data integrity report found %d hard join failure(s) and %d "
            "history/event problem(s); refusing to proceed with features "
            "that would silently be empty. See output above for detail."
            % (len(hard_failures), len(event_problems))
        )
    print("    PASSED -- all hard joins resolve; history/events confirmed 1:1.")
