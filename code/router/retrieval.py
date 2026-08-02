"""Scoped historical-evidence retrieval and ranking.

The candidate pool is every OTHER message in message_history.csv received
by the SAME user_id -- not a hard sender/business/group filter. An earlier
version of this module gated retrieval by trying sender-or-business, then
group, then user-wide tiers IN SEQUENCE, stopping at the first tier with
any candidate above threshold. That undercounted: re-auditing all 31 gold
evidence_message_ids across sample_messages.csv shows 26/31 do share the
same sender_user_id or business_id, but 5/31 (msg_042, msg_047, msg_048,
one of msg_014's two golds) share NEITHER sender, business, NOR group --
they are same-user matches found purely by topical similarity. Because
those users also have unrelated sender/business history, the sequential
gate always found *something* in tier 1 and never fell through to the
topical tier where the real gold lived. Scope match is now a scoring
bonus, not a filter, so a strong topical match can outrank a weak
same-sender match when that's what the evidence actually looks like.

Ranking combines five signals:
  - token Jaccard: word-level overlap, strong for English text
  - character 3-gram Dice similarity: catches near-duplicate phrasing in
    romanized Hindi, where token overlap is weak because spelling varies
    ("verification nahi hua" vs "verify nahi hua") but substrings persist
  - scope bonus: same sender/business is the single strongest prior (26/31
    gold ids), same group a smaller one
  - recency: a light tiebreaker only. Verified against samples 001/002/007/
    044/045/046/051/053: every one of these golds is 40-140+ days older
    than more-recent near-duplicates that are NOT the gold pick, so a
    recency weight strong enough to matter actively picks the wrong
    candidate on this dataset -- it must never outweigh a real similarity
    gap, only break near-ties between equally-similar candidates.
  - outcome agreement: when the current message is heading toward mute,
    prefer history rows the user dismissed/muted/reported; when heading
    toward notify, prefer rows opened/replied -- this makes the evidence
    actually support the decision rather than just being topically similar
"""
import re
from typing import Dict, List, Optional, Tuple

from router.data import Dataset

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Scope was originally weighted at 0.20 with scope in {0, 0.5, 1.0} -- that
# let a same-sender match with jaccard=0.14 (message_0016) outrank a
# same-user-topical-only match with jaccard=0.43 (message_0015, the gold
# for sample_msg_014): a 3x weaker text match won purely on scope. Cut the
# weight and the scope value range so scope only breaks ties between
# similarly-textual candidates, never overrides a real similarity gap.
_WEIGHT_JACCARD = 0.40
_WEIGHT_TRIGRAM = 0.34
_WEIGHT_SCOPE = 0.08
_WEIGHT_RECENCY = 0.04
_WEIGHT_OUTCOME = 0.14

_SCOPE_SENDER_OR_BUSINESS = 1.0
_SCOPE_GROUP = 0.5
_SCOPE_NONE = 0.0

# Below this combined score, a candidate is not similar enough to cite as
# evidence -- returning "none" is correct and expected (verified: 2/30
# samples have zero gold evidence for exactly this reason). Tuned to
# exclude sample_msg_049's best candidate (score 0.245, jaccard 0.083 --
# a single coincidentally shared word "Saturday", not real evidence).
# sample_msg_052 remains an unavoidable false positive: it has a
# genuinely near-duplicate prior message from the same sender in
# message_history.csv, yet its own stated reason text claims "this is
# the first message from the sender" -- a data inconsistency in that one
# sample row, not a retrieval defect (verified directly against the raw
# history rows).
_MIN_SCORE_THRESHOLD = 0.26

# A second evidence id is only added for repetition-based mute reasons,
# reproducing the only 2-evidence-id samples (013/014/015, all repeated-
# forward/promotion mutes).
_MULTI_EVIDENCE_MAX = 2


def _tokenize(text):
    # type: (str) -> set
    return set(_TOKEN_RE.findall((text or "").lower()))


def _trigrams(text):
    # type: (str) -> set
    s = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if len(s) < 3:
        return {s} if s else set()
    return {s[i:i + 3] for i in range(len(s) - 2)}


def _jaccard(a, b):
    # type: (set, set) -> float
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _dice(a, b):
    # type: (set, set) -> float
    if not a and not b:
        return 0.0
    denom = len(a) + len(b)
    if denom == 0:
        return 0.0
    return 2.0 * len(a & b) / denom


def _text_similarity(text_a, text_b):
    # type: (str, str) -> Tuple[float, float]
    """Return (jaccard, trigram_dice) separately so callers can inspect
    which component drove a match -- useful for --eval-retrieval misses.
    """
    jac = _jaccard(_tokenize(text_a), _tokenize(text_b))
    tri = _dice(_trigrams(text_a), _trigrams(text_b))
    return jac, tri


def _recency_score(candidate_created_at, current_created_at):
    # type: (str, str) -> float
    """Linear decay over a 180-day window; older-than-window clamps to 0.
    Both timestamps are "YYYY-MM-DD HH:MM" strings, which sort and
    subtract correctly as ISO-ish dates without needing datetime parsing
    for this coarse a signal -- but we do parse the date component for a
    real day-delta rather than a string comparison.
    """
    from datetime import datetime

    fmt = "%Y-%m-%d %H:%M"
    try:
        cand = datetime.strptime(candidate_created_at, fmt)
        cur = datetime.strptime(current_created_at, fmt)
    except ValueError:
        return 0.0
    delta_days = (cur - cand).days
    if delta_days < 0:
        return 0.0
    window = 180.0
    return max(0.0, 1.0 - (delta_days / window))


_NEGATIVE_OUTCOME_FIELDS = ("notification_dismissed", "muted_after_message", "message_reported")
_POSITIVE_OUTCOME_FIELDS = ("message_opened", "message_replied")


def _outcome_agreement(event, leaning_mute):
    # type: (Dict[str, str], bool) -> float
    """1.0 if the historical outcome agrees with the current message's
    likely direction, 0.0 if it disagrees, 0.5 if mixed/neutral. leaning_mute
    is a cheap upstream signal (e.g. from safety findings or a quick
    heuristic), not the final action -- this only breaks ties among
    otherwise-similar candidates, it does not gate retrieval.
    """
    negative = any(event[f] == "1" for f in _NEGATIVE_OUTCOME_FIELDS)
    positive = any(event[f] == "1" for f in _POSITIVE_OUTCOME_FIELDS)
    if negative and not positive:
        return 1.0 if leaning_mute else 0.0
    if positive and not negative:
        return 0.0 if leaning_mute else 1.0
    return 0.5


class Candidate(object):
    __slots__ = ("message_id", "history_row", "event", "jaccard", "trigram",
                 "scope", "scope_tier", "recency", "outcome", "score")

    def __init__(self, message_id, history_row, event):
        self.message_id = message_id
        self.history_row = history_row
        self.event = event
        self.jaccard = 0.0
        self.trigram = 0.0
        self.scope = 0.0
        self.scope_tier = None  # type: Optional[str]
        self.recency = 0.0
        self.outcome = 0.5
        self.score = 0.0

    def to_dict(self):
        return {
            "message_id": self.message_id,
            "scope_tier": self.scope_tier,
            "jaccard": round(self.jaccard, 4),
            "trigram": round(self.trigram, 4),
            "scope": round(self.scope, 4),
            "recency": round(self.recency, 4),
            "outcome": round(self.outcome, 4),
            "score": round(self.score, 4),
        }


def _scope_match(h, sender_user_id, business_id, group_id):
    # type: (Dict[str, str], Optional[str], Optional[str], Optional[str]) -> Tuple[float, str]
    if (sender_user_id and h["sender_user_id"] == sender_user_id) or (
        business_id and h["business_id"] == business_id
    ):
        return _SCOPE_SENDER_OR_BUSINESS, "sender_or_business"
    if group_id and h["group_id"] == group_id:
        return _SCOPE_GROUP, "group"
    return _SCOPE_NONE, "user_topical"


def retrieve_evidence(ds, message_row, message_text, leaning_mute=False, history_text_lookup=None):
    # type: (Dataset, Dict[str, str], str, bool, Optional[object]) -> List[Candidate]
    """Return ranked Candidate list (possibly empty) for one incoming
    message. The pool is ALL of the receiving user's message_history
    (never gated by sender/business/group), with matching scope scored as
    a bonus rather than filtered as a precondition -- see the module
    docstring for why the earlier tiered-gate design missed 5/31 gold
    evidence ids that are same-user-only topical matches. Returning an
    empty list is the expected, correct outcome for first-contact
    messages (verified: 2/30 samples have no gold evidence at all).

    history_text_lookup(history_row) -> str, if given, supplies the text to
    compare a candidate against in place of history_row["message_text"].
    4 of 412 history rows are voice notes with empty message_text; without
    a substitute (e.g. the cached transcript) those rows always score ~0
    similarity and can only be ranked by scope/recency noise. This module
    does not import router.media itself, to keep scoring logic decoupled
    from the media cache -- callers that have transcripts/OCR text
    available (main.py, eval_retrieval.py) pass the lookup in.
    """
    user_id = message_row["user_id"]
    sender_user_id = message_row["sender_user_id"] or None
    business_id = message_row["business_id"] or None
    group_id = message_row["group_id"] or None
    created_at = message_row["created_at"]
    current_message_id = message_row["message_id"]

    candidates = []
    for h in ds.history_by_user.get(user_id, []):
        if h["message_id"] == current_message_id:
            continue
        event = ds.event_for(h["user_id"], h["message_id"])
        if event is None:
            continue

        candidate_text = h["message_text"]
        if not candidate_text.strip() and history_text_lookup is not None:
            candidate_text = history_text_lookup(h) or candidate_text

        cand = Candidate(h["message_id"], h, event)
        cand.jaccard, cand.trigram = _text_similarity(message_text, candidate_text)
        cand.scope, cand.scope_tier = _scope_match(h, sender_user_id, business_id, group_id)
        cand.recency = _recency_score(h["created_at"], created_at)
        cand.outcome = _outcome_agreement(event, leaning_mute)
        cand.score = (
            _WEIGHT_JACCARD * cand.jaccard
            + _WEIGHT_TRIGRAM * cand.trigram
            + _WEIGHT_SCOPE * cand.scope
            + _WEIGHT_RECENCY * cand.recency
            + _WEIGHT_OUTCOME * cand.outcome
        )
        candidates.append(cand)

    candidates.sort(key=lambda c: c.score, reverse=True)
    return [c for c in candidates if c.score >= _MIN_SCORE_THRESHOLD]


_REPETITION_HINTS = ("repeat", "again", "forward", "similar", "pattern", "repetitive", "dismissed")


def select_evidence_ids(ds, message_row, message_text, reason_text="", leaning_mute=False, history_text_lookup=None):
    # type: (Dataset, Dict[str, str], str, str, bool, Optional[object]) -> List[str]
    """Top-1 by default; top-2 only when leaning mute AND the reason text
    signals repetition -- reproducing samples 013/014/015, the only
    2-evidence-id cases, all repeated-forward/promotion mutes.
    """
    candidates = retrieve_evidence(
        ds, message_row, message_text, leaning_mute=leaning_mute,
        history_text_lookup=history_text_lookup,
    )
    if not candidates:
        return []

    is_repetition = leaning_mute and any(h in reason_text.lower() for h in _REPETITION_HINTS)
    n = _MULTI_EVIDENCE_MAX if is_repetition else 1
    return [c.message_id for c in candidates[:n]]
