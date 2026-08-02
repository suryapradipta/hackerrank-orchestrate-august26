"""Deterministic feature engine.

Computes, per incoming message, everything the LLM judge and the safety
layer need: sender reputation, personal (user, sender) and (user, business)
engagement, business relationship, group context, temporal/DND state, and
surface signals from the message row itself.

Engagement is always derived by joining message_history to message_events
(never from the aggregate *_30d columns on users.csv), because those
aggregates are per-user totals across every sender/business the user has
ever seen -- they cannot discriminate "how does this user treat messages
from THIS sender" the way msg_029 vs msg_030 requires. The join is a
mechanism: any sender_user_id or business_id, not specific message ids.
"""
import re
from typing import Dict, List, Optional

from router.data import Dataset

_MENTION_RE = re.compile(r"@u_\d+")

# Whether the message asks the recipient to DO something, and whether that
# ask carries a time bound. These are the strongest observable separators
# between notify and digest in the labelled data: measured across the 30
# gold samples, 100% of notify rows contain a request of the recipient
# versus 45% of digest rows, and request+deadline co-occurs on 56% of
# notify versus 9% of digest.
#
# Exposed as features for the judge to weigh, NOT as a rule that decides:
# 60% of mute rows also contain a request (scams ask for things too), so
# on its own this signal would mislabel fraud as urgent. It only means
# something in combination with sender trust and the safety findings.
# These patterns MUST cover the languages actually present in the dataset,
# not just English. Verified gap: an English-only version left 6 of the 9
# romanized-Hindi messages and the single French message with no request or
# time-bound signal at all, e.g. msg_037 "jaldi bucket le aao ... 10 min me
# nikalna padega" and msg_096 "merci de venir le recuperer avant 18h" both
# scored False/False despite being explicit time-boxed requests. Since these
# are the features that separate notify from digest, English messages were
# getting a signal that Hindi and French ones were not.
#
# Romanized Hindi marks a request with an IMPERATIVE VERB ENDING rather than
# a politeness particle -- karo / kar do / kar dena / le aao / batao / daal
# do / hata do -- so the English pattern shape ("please", "can you") could
# never have matched it. The patterns below follow that grammar.
_REQUEST_RE = re.compile(
    # English
    r"\b(can you|could you|would you|please|pls|kindly|need you|"
    r"when you get|let me know|get back to me|call me|reply|confirm|"
    r"send me|share the|join|check|submit|bring|come online|stay near)\b"
    # Romanized Hindi: imperative verb endings and common command verbs
    r"|\b(karo|kar do|kar dena|kar lo|karna|batao|bata do|bhejo|bhej do|"
    r"daal do|daalo|le aao|le lo|dekho|dekh lena|hata do|hatao|"
    r"aa jao|chalo|suno|dena|dijiye|kijiye|karein|bhejna|lena)\b"
    # French
    r"|\b(merci de|veuillez|pouvez[- ]vous|pourriez[- ]vous|priere de|"
    r"venir|apporter|confirmer|repondre|r[ée]pondre)\b",
    re.I,
)

_TIME_BOUND_RE = re.compile(
    # English
    r"\b(now|today|tonight|asap|immediately|"
    r"before \d|by \d|in \d+\s*(min|mins|minutes|hour|hours)|"
    r"this (morning|afternoon|evening|weekend)|"
    r"next \d+\s*(min|mins|minutes)|"
    r"\d{1,2}\s*(am|pm)|within \d+)\b"
    # Romanized Hindi: abhi (now), jaldi (quickly), aaj (today), kal
    # (tomorrow), raat ko (at night), "<n> baje tak" (by <n> o'clock),
    # "<n> min me" (in <n> minutes)
    r"|\b(abhi|jaldi|turant|aaj|aaj\s*hi|kal|raat ko|subah|shaam|"
    r"\d{1,2}\s*baje(\s*tak)?|\d+\s*min(ute)?s?\s*me|time kam hai)\b"
    # French
    r"|\b(avant \d{1,2}h?|aujourd'?hui|maintenant|ce soir|tout de suite|"
    r"des que possible)\b",
    re.I,
)

# Phrases that explicitly disclaim urgency. Present in genuine low-priority
# messages ("nothing urgent", "no rush") and useful precisely because they
# can co-occur with a request -- sample_msg_006 says "Nothing dramatic" yet
# is gold notify, so this is evidence for the judge, never a veto.
_URGENCY_DISCLAIMER_RE = re.compile(
    r"\b(nothing urgent|not urgent|no rush|no hurry|nothing dramatic|"
    r"no pressure|whenever you (get|have) time|when free|no need to reply|"
    r"tomorrow is fine|take your time)\b"
    # Romanized Hindi: "koi urgency nahi hai" / "koi jaldi nahi" -- msg_068
    # explicitly disclaims urgency and was previously invisible here.
    r"|\b(koi urgency nahi|koi jaldi nahi|jaldi nahi hai|urgent nahi|"
    r"baad me|fursat me)\b"
    # French
    r"|\b(pas urgent|aucune urgence|quand vous (pouvez|voulez))\b",
    re.I,
)
_URL_RE = re.compile(r"https?://\S+|bit\.ly/\S+|\b[\w-]+\.(?:in|com|co|sg|school)/\S+", re.I)
_SHORTENER_HOSTS = ("bit.ly", "wame.pro", "weurl.co", "tinyurl.com")


class EngagementStats(object):
    """Aggregate open/reply/dismiss/report counts over a set of history rows."""

    __slots__ = ("n", "opened", "replied", "dismissed", "reported")

    def __init__(self):
        self.n = 0
        self.opened = 0
        self.replied = 0
        self.dismissed = 0
        self.reported = 0

    def add(self, event):
        # type: (Dict[str, str]) -> None
        self.n += 1
        self.opened += int(event["message_opened"])
        self.replied += int(event["message_replied"])
        self.dismissed += int(event["notification_dismissed"])
        self.reported += int(event["message_reported"])

    @property
    def open_rate(self):
        return (self.opened / self.n) if self.n else None

    @property
    def reply_rate(self):
        return (self.replied / self.n) if self.n else None

    @property
    def dismiss_rate(self):
        return (self.dismissed / self.n) if self.n else None

    @property
    def report_rate(self):
        return (self.reported / self.n) if self.n else None

    def to_dict(self):
        return {
            "n": self.n,
            "opened": self.opened,
            "replied": self.replied,
            "dismissed": self.dismissed,
            "reported": self.reported,
            "open_rate": self.open_rate,
            "reply_rate": self.reply_rate,
            "dismiss_rate": self.dismiss_rate,
            "report_rate": self.report_rate,
        }


def _engagement_over(ds, history_rows, event_lookup):
    # type: (Dataset, List[Dict[str, str]], object) -> EngagementStats
    stats = EngagementStats()
    for h in history_rows:
        event = event_lookup(h)
        if event is not None:
            stats.add(event)
    return stats


def sender_reputation(ds, sender_user_id):
    # type: (Dataset, str) -> EngagementStats
    """Reputation of sender_user_id across ALL users who received a
    historical message from them -- a global trust signal for the sender,
    independent of who is receiving the current message.
    """
    rows = [
        h for h in ds.message_history_rows if h["sender_user_id"] == sender_user_id
    ]
    return _engagement_over(
        ds, rows, lambda h: ds.event_for(h["user_id"], h["message_id"])
    )


def personal_engagement(ds, user_id, sender_user_id):
    # type: (Dataset, str, str) -> EngagementStats
    """How THIS user has engaged with THIS sender historically. This is the
    feature that must separate msg_029 (u_032, opens everything from
    u_048) from msg_030 (u_033, dismisses everything from u_048) despite
    byte-identical message text.
    """
    rows = [
        h
        for h in ds.history_by_user.get(user_id, [])
        if h["sender_user_id"] == sender_user_id
    ]
    return _engagement_over(
        ds, rows, lambda h: ds.event_for(h["user_id"], h["message_id"])
    )


def business_engagement(ds, user_id, business_id):
    # type: (Dataset, str, str) -> EngagementStats
    """How THIS user has engaged with THIS business historically, from
    message_history/message_events -- distinct from the pre-aggregated
    columns on user_business_history.csv, which is a separate relationship
    signal handled by business_relationship() below.
    """
    rows = [
        h
        for h in ds.history_by_user.get(user_id, [])
        if h["business_id"] == business_id
    ]
    return _engagement_over(
        ds, rows, lambda h: ds.event_for(h["user_id"], h["message_id"])
    )


def business_relationship(ds, user_id, business_id):
    # type: (Dataset, str, str) -> Dict[str, object]
    """Relationship metadata from user_business_history.csv. Returns a
    no_prior_relationship marker (not an error) when the row is absent --
    verified absent for 11 of the 30 business-bearing messages in
    messages.csv, and that absence is itself a first-contact signal.
    """
    row = ds.user_business_history(user_id, business_id)
    if row is None:
        return {
            "has_relationship": False,
            "why_user_knows_account": "no_prior_relationship",
            "allows_promotions": None,
            "promotions_opted_out_at": None,
            "activity_count_180d": 0,
            "messages_opened_30d": 0,
            "messages_dismissed_30d": 0,
            "messages_replied_30d": 0,
            "last_reply_at": None,
            "last_activity_at": None,
        }
    return {
        "has_relationship": True,
        "why_user_knows_account": row["why_user_knows_account"],
        "allows_promotions": row["allows_promotions"] == "1",
        "promotions_opted_out_at": row["promotions_opted_out_at"] or None,
        "activity_count_180d": int(row["activity_count_180d"]),
        "messages_opened_30d": int(row["messages_opened_30d"]),
        "messages_dismissed_30d": int(row["messages_dismissed_30d"]),
        "messages_replied_30d": int(row["messages_replied_30d"]),
        "last_reply_at": row["last_reply_at"] or None,
        "last_activity_at": row["last_activity_at"] or None,
    }


def business_profile(ds, business_id):
    # type: (Dataset, str) -> Dict[str, object]
    """Static business_accounts.csv fields, typed, for the safety layer and
    the LLM dossier. Domain-mismatch interpretation is left to safety.py --
    this just surfaces the raw typed fields.
    """
    row = ds.business_by_id[business_id]
    return {
        "business_id": business_id,
        "display_name": row["display_name"],
        "brand_name": row["brand_name"],
        "category": row["category"],
        "verified": row["verified"] == "1",
        "official_domain": row["official_domain"] or None,
        "domain_used_by_sender": row["domain_used_by_sender"] or None,
        "account_age_days": int(row["account_age_days"]),
        "messages_sent_30d": int(row["messages_sent_30d"]),
        "user_reports_30d": int(row["user_reports_30d"]),
        "domain_used_by_sender_age_days": int(row["domain_used_by_sender_age_days"]),
    }


def group_context(ds, group_id, user_id, sender_user_id):
    # type: (Dataset, str, str, Optional[str]) -> Dict[str, object]
    """Group metadata plus the receiving user's own membership state and,
    when known, the sender's role within the group (admin vs member is a
    strong reputation prior independent of sender_reputation()).
    """
    group = ds.groups_by_id[group_id]
    member = ds.group_member(group_id, user_id)
    sender_member = (
        ds.group_member(group_id, sender_user_id) if sender_user_id else None
    )
    return {
        "group_id": group_id,
        "group_name": group["group_name"],
        "group_type": group["group_type"],
        "member_count": int(group["member_count"]),
        "admin_count": int(group["admin_count"]),
        "messages_30d": int(group["messages_30d"]),
        "receiver_role": member["role"] if member else None,
        "receiver_muted_group": (member["group_muted_by_user"] == "1") if member else None,
        "receiver_notifications_dismissed_30d": int(member["notifications_dismissed_30d"]) if member else None,
        "sender_role": sender_member["role"] if sender_member else None,
        "sender_is_admin": (sender_member["role"] == "admin") if sender_member else None,
    }


def _minutes_since_midnight(hhmm):
    # type: (str) -> int
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def in_dnd_window(dnd_window, created_at):
    # type: (str, str) -> bool
    """True if the HH:MM component of created_at falls inside dnd_window.

    dnd_window is "HH:MM-HH:MM". Two shapes occur in users.csv:
      - non-wrapping, e.g. never observed here but supported: "07:00-22:00"
      - wrapping midnight, e.g. "22:00-07:00" (u_001) and "00:00-06:30" (u_004)

    For a wrapping window (start > end), the DND period is
    [start, 24:00) union [00:00, end) -- i.e. everything EXCEPT the daytime
    gap (end, start). For a non-wrapping window (start <= end), it's the
    simple closed-open interval [start, end).

    "00:00-06:30" is the edge case that breaks a naive `start > end` test if
    start and end are compared as strings or if 00:00 is mishandled as
    "no window": here start==0 < end==390, so it correctly takes the
    non-wrapping branch and is treated as [00:00, 06:30).
    """
    start_str, end_str = dnd_window.split("-")
    start = _minutes_since_midnight(start_str)
    end = _minutes_since_midnight(end_str)
    time_of_day = created_at[11:16]
    t = _minutes_since_midnight(time_of_day)

    if start <= end:
        return start <= t < end
    return t >= start or t < end


def temporal_context(ds, user_id, created_at):
    # type: (Dataset, str, str) -> Dict[str, object]
    user = ds.users_by_id[user_id]
    dnd_window = user["do_not_disturb_window"]
    date = created_at[:10]
    daily = ds.daily_load_by_user_date.get((user_id, date))
    return {
        "do_not_disturb_window": dnd_window,
        "in_dnd_window": in_dnd_window(dnd_window, created_at),
        "date": date,
        "notifications_sent_today": int(daily["notifications_sent"]) if daily else None,
        "notifications_dismissed_today": int(daily["notifications_dismissed"]) if daily else None,
    }


def _detect_language_hint(text):
    # type: (str) -> str
    """Cheap heuristic, not a classifier -- just a hint for the dossier.
    Actual language handling is delegated to the multilingual LLM judge;
    this only flags non-English content so a reviewer can spot-check it.
    """
    if not text:
        return "n/a"
    romanized_hindi_markers = (
        " hai", " ho gaya", " karo", " kar do", " nahi", " abhi", " jaldi",
        " warna", " milte", " bhi", " sabko", " sabka", " bhala", " ka ",
    )
    lower = " " + text.lower() + " "
    if any(m in lower for m in romanized_hindi_markers):
        return "romanized_hindi_or_mixed"
    non_ascii = sum(1 for c in text if ord(c) > 127)
    if non_ascii > max(3, len(text) * 0.08):
        return "non_ascii_non_english_likely"
    return "english_likely"


def surface_features(message_row, effective_text=None):
    # type: (Dict[str, str], Optional[str]) -> Dict[str, object]
    """effective_text, when given, is the transcript (voice) or OCR text
    (image) used in place of an empty message_text. Request/time-bound
    detection MUST run over it: sample_msg_042's entire ask ("Please call
    now. Dad is unwell") exists only in its voice transcript, so scanning
    message_text alone finds nothing to weigh.
    """
    text = message_row["message_text"] or ""
    scan = effective_text if (effective_text and not text.strip()) else text

    forwarded_count = int(message_row["forwarded_count"])
    urls = _URL_RE.findall(text)
    shorteners = [h for h in _SHORTENER_HOSTS if h in text.lower()]

    request_match = _REQUEST_RE.search(scan)
    time_bound_match = _TIME_BOUND_RE.search(scan)
    disclaimer_match = _URGENCY_DISCLAIMER_RE.search(scan)

    return {
        "text_length": len(text),
        "forwarded_count": forwarded_count,
        "is_forwarded": forwarded_count > 0,
        "direct_mentions": _MENTION_RE.findall(scan),
        "has_direct_mention": bool(_MENTION_RE.search(scan)),
        "urls_found": urls,
        "has_url": bool(urls),
        "shortener_hosts_found": shorteners,
        "has_shortener": bool(shorteners),
        "language_hint": _detect_language_hint(text),
        "asks_recipient_for_action": bool(request_match),
        "request_phrase": request_match.group(0) if request_match else None,
        "has_time_bound": bool(time_bound_match),
        "time_bound_phrase": time_bound_match.group(0) if time_bound_match else None,
        "explicitly_disclaims_urgency": bool(disclaimer_match),
        "urgency_disclaimer_phrase": disclaimer_match.group(0) if disclaimer_match else None,
    }


def build_dossier(ds, message_row, effective_text=None):
    # type: (Dataset, Dict[str, str], Optional[str]) -> Dict[str, object]
    """Assemble the full feature dossier for one messages.csv row. This is
    the structured input the LLM judge (Phase 7) and safety layer
    (Phase 3) both consume -- no raw CSV access downstream of this call.
    """
    user_id = message_row["user_id"]
    sender_user_id = message_row["sender_user_id"] or None
    group_id = message_row["group_id"] or None
    business_id = message_row["business_id"] or None
    created_at = message_row["created_at"]

    dossier = {
        "message_id": message_row["message_id"],
        "conversation_type": message_row["conversation_type"],
        "user_id": user_id,
        "sender_user_id": sender_user_id,
        "group_id": group_id,
        "business_id": business_id,
        "created_at": created_at,
        "media_type": message_row["media_type"] or None,
        "media_id": message_row["media_id"] or None,
        "surface": surface_features(message_row, effective_text),
        "temporal": temporal_context(ds, user_id, created_at),
        "sender_reputation": None,
        "personal_engagement": None,
        "business_relationship": None,
        "business_engagement": None,
        "business_profile": None,
        "group": None,
    }

    if sender_user_id:
        dossier["sender_reputation"] = sender_reputation(ds, sender_user_id).to_dict()
        dossier["personal_engagement"] = personal_engagement(
            ds, user_id, sender_user_id
        ).to_dict()

    if business_id:
        dossier["business_relationship"] = business_relationship(
            ds, user_id, business_id
        )
        dossier["business_engagement"] = business_engagement(
            ds, user_id, business_id
        ).to_dict()
        dossier["business_profile"] = business_profile(ds, business_id)

    if group_id:
        dossier["group"] = group_context(ds, group_id, user_id, sender_user_id)

    return dossier
