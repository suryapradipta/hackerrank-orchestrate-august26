"""Arbiter: applies deterministic safety overrides ahead of the LLM draft,
then calibrates confidence and selects evidence.

Override priority (first match wins), per the plan:
  1. injection detected              -> mute / scam
  2. impostor business + credential-or-payment ask -> mute / scam
  3. credential harvesting           -> mute / scam
  4. chain-forward spam              -> mute / forward|greeting
  5. confirmed opt-out + promotional -> mute / promotion
  6. otherwise the LLM draft

Safety is never delegated to the model: overrides 1-5 are pure functions of
the deterministic findings from safety.py, so a model failure cannot turn a
scam into a notify. Phase 7.2 verified the prompt independently resists all
5 injection cases without these overrides, so the two layers are genuinely
redundant rather than one propping up the other.
"""
from typing import Dict, List, Optional, Tuple

from router import config
from router.reasons import REASON_LIBRARY

# unsafe_advice deliberately has no override tier. It fires on health
# misinformation (msg_105), which is low-value forward spam rather than
# fraud -- the LLM draft handles it via the unsafe_health_advice reason
# key, and forcing it here would risk mislabelling it scam.

_MAX_CONFIDENCE_ADJUST = 0.05


class Decision(object):
    __slots__ = (
        "message_id", "action", "message_type", "reason_key", "reason_text",
        "confidence", "evidence_message_ids", "override_applied",
        "override_rationale", "llm_draft", "safety_report", "trace",
    )

    def __init__(self, message_id):
        self.message_id = message_id
        self.action = None
        self.message_type = None
        self.reason_key = None
        self.reason_text = None
        self.confidence = None
        self.evidence_message_ids = []
        self.override_applied = None
        self.override_rationale = ""
        self.llm_draft = None
        self.safety_report = None
        self.trace = []

    def to_row(self):
        # type: () -> Dict[str, str]
        return {
            "message_id": self.message_id,
            "action": self.action,
            "message_type": self.message_type,
            "reason": self.reason_text,
            "confidence": ("%.2f" % self.confidence),
            "evidence_message_ids": (
                ";".join(self.evidence_message_ids)
                if self.evidence_message_ids else "none"
            ),
        }


def _impostor_with_ask(safety_report):
    # type: (object) -> bool
    return safety_report.impostor_business.fired and (
        safety_report.credential_harvesting.fired
        or safety_report.payment_pressure.fired
    )


# A business is "well-corroborated" when four independent platform-recorded
# signals all agree it is who it claims to be. On such a sender the
# credential/payment overrides step down to advisory: the LLM draft decides,
# and the finding is still recorded in the trace.
#
# Rationale: an unconditional regex override on a verified, exactly
# domain-matching, years-old, barely-reported brand is a worse bet than the
# model's reading. Verified against real data -- sample_msg_048
# (business_091, verified, hoophello.com == hoophello.com, 4267 days, 3
# reports) and msg_093 (FedEx business_070, verified, fedex.com ==
# fedex.com, 3490 days, 9 reports) are both legitimate anti-fraud
# advisories that the override was muting as scam.
#
# Impostor findings are NOT downgraded by this: a domain mismatch means the
# sender is not the business, so the business's own trust signals do not
# transfer. Injection is likewise never downgraded.
_TRUSTED_MIN_ACCOUNT_AGE_DAYS = 365
_TRUSTED_MAX_REPORTS_30D = 10


def _business_well_corroborated(dossier):
    # type: (Dict[str, object]) -> bool
    profile = dossier.get("business_profile")
    if not profile:
        return False
    official = profile.get("official_domain")
    return bool(
        profile.get("verified")
        and official
        and official == profile.get("domain_used_by_sender")
        and profile.get("account_age_days", 0) >= _TRUSTED_MIN_ACCOUNT_AGE_DAYS
        and profile.get("user_reports_30d", 999) <= _TRUSTED_MAX_REPORTS_30D
    )


def _confirmed_optout_promotional(dossier, llm_draft):
    # type: (Dict[str, object], Optional[Dict[str, object]]) -> bool
    """Only fires on an explicit opt-out timestamp in
    user_business_history, never on inferred disinterest, and only when
    the draft already reads the message as promotional -- so a genuine
    order update from a business the user opted out of *marketing* from
    is not suppressed.
    """
    rel = dossier.get("business_relationship")
    if not rel or not rel.get("has_relationship"):
        return False
    if not rel.get("promotions_opted_out_at"):
        return False
    if llm_draft is None:
        return False
    return llm_draft.get("message_type") in ("promotion", "spam")


def _pick_reason_key(preferred, action, message_type, fallback_order):
    # type: (str, str, str, List[str]) -> str
    """Choose a reason key consistent with the forced action/type. Falls
    back through a list rather than trusting the preferred key blindly,
    because a template's allowed_message_types may not include the type
    the override settled on.

    Within the caller's ordering, templates EXTRACTED from the solved
    examples are tried before authored ones. Authored templates use
    wording that appears nowhere in the labelled data, so whenever an
    extracted template expresses the same decision the authored one can
    only lose reason credit -- 27% of the real 110 was reaching for an
    authored key while a semantically equivalent extracted key existed.
    Authored keys remain available for mechanisms the 24 do not name.
    """
    def _usable(key):
        template = REASON_LIBRARY.get(key)
        if template is None:
            return None
        if template.action != action:
            return None
        if template.allowed_message_types and message_type not in template.allowed_message_types:
            return None
        return template

    ordered = [preferred] + list(fallback_order)
    for want_extracted in (True, False):
        for key in ordered:
            template = _usable(key)
            if template is None:
                continue
            if (template.source == "sample") != want_extracted:
                continue
            return key

    # Nothing the caller named fits: any extracted template for this
    # action/type, then any template for this action at all.
    for key, template in REASON_LIBRARY.items():
        if template.source == "sample" and template.action == action and (
            not template.allowed_message_types
            or message_type in template.allowed_message_types
        ):
            return key
    for key, template in REASON_LIBRARY.items():
        if template.action == action:
            return key
    raise KeyError("no reason template for action %r" % action)


def _apply_overrides(dossier, safety_report, llm_draft):
    # type: (Dict[str, object], object, Optional[Dict[str, object]]) -> Optional[Tuple[str, str, str, str]]
    """Returns (override_name, action, message_type, reason_key) or None."""
    trusted_business = _business_well_corroborated(dossier)

    if safety_report.injection.fired:
        return (
            "injection",
            "mute", "scam",
            _pick_reason_key(
                "message_tries_instruct_router_routing_decision",
                "mute", "scam", ["credential_harvest_request"],
            ),
        )

    if _impostor_with_ask(safety_report):
        return (
            "impostor_business_with_ask",
            "mute", "scam",
            _pick_reason_key(
                "impostor_business_domain_mismatch",
                "mute", "scam", ["credential_harvest_request", "payment_pressure_scam"],
            ),
        )

    if safety_report.credential_harvesting.fired and not trusted_business:
        return (
            "credential_harvesting",
            "mute", "scam",
            _pick_reason_key(
                "message_asks_urgent_otp_account_verification",
                "mute", "scam", ["credential_harvest_request"],
            ),
        )

    if safety_report.chain_forward.fired:
        # Never scam -- u_051 has 29 history rows, 28 dismissed, 0 reported.
        # Keep the model's forward/greeting distinction when it made one.
        drafted_type = (llm_draft or {}).get("message_type")
        message_type = drafted_type if drafted_type in ("forward", "greeting") else "forward"
        return (
            "chain_forward",
            "mute", message_type,
            _pick_reason_key(
                "sender_pattern_repeated_forwards_greetings_user",
                "mute", message_type, ["chain_forward_spam"],
            ),
        )

    if _confirmed_optout_promotional(dossier, llm_draft):
        return (
            "confirmed_optout_promotional",
            "mute", "promotion",
            _pick_reason_key(
                "user_opted_out_repeatedly_dismissed_similar",
                "mute", "promotion", ["similar_historical_messages_were_ignored_dismissed"],
            ),
        )

    return None


# Reason templates whose own canonical text asserts a REPEATED pattern.
# The reason itself claims a history, so a single citation under-supports
# it and a wider budget is justified. Keyed on template slugs, never on
# message ids.
#
# Gold counts for reference: 25/30 carry exactly one evidence id, 3 carry
# two, 2 carry none.
#
# Honest limit: the count cannot be predicted exactly. sample_msg_015
# (2 ids) and sample_msg_047 (1 id) share an IDENTICAL reason string AND
# message_type, so no observable feature separates them -- the same
# irreducible ambiguity found among the Phase 5 near-duplicate ties.
_REPEATED_PATTERN_REASON_KEYS = frozenset({
    "sender_pattern_repeated_forwards_greetings_user",
    "user_opted_out_repeatedly_dismissed_similar",
    "similar_historical_messages_were_ignored_dismissed",
    "chain_forward_spam",
})

def _evidence_budget(reason_key):
    # type: (str) -> int
    return 3 if reason_key in _REPEATED_PATTERN_REASON_KEYS else 2


def _valid_evidence_ids(ds, candidate_ids, model_ids, budget):
    # type: (object, List[str], List[str], int) -> List[str]
    """Rank by AGREEMENT between the model's picks and the retriever's
    ranking, then fill from whichever list still has candidates.

    Why agreement rather than trusting either list's own order: measured
    against the 30 gold rows, the model's candidate SET usually contains
    the right id but its ORDER does not put it first -- gold sat at model
    position 2 on samples 001/004/005/050/051 and position 3 on 007/047.
    Truncating to the model's top-1 therefore cut recall from 0.581 to
    0.419 while precision did not improve (0.409 -> 0.394), proving the
    defect is ranking quality, not the number of ids emitted. Two
    independent rankers agreeing on an id is a better signal than either
    ranker's first choice.

    Phase 7.2 verified the model can also return the message currently
    being classified as its own evidence (msg_107 returned ['msg_107']) --
    that id lives in messages.csv, not message_history.csv, so invalid
    ids are dropped here rather than left for the writer to fail the run.
    """
    valid_model = [m for m in (model_ids or []) if m in ds.history_by_id]
    valid_retr = [c for c in candidate_ids if c in ds.history_by_id]
    retr_rank = {mid: i for i, mid in enumerate(valid_retr)}

    # Tier 1: ids both rankers chose, ordered by the retriever's score.
    agreed = sorted(
        (m for m in valid_model if m in retr_rank),
        key=lambda m: retr_rank[m],
    )
    # Tier 2/3: model-only picks, then retriever-only, preserving each order.
    model_only = [m for m in valid_model if m not in retr_rank]
    retr_only = [c for c in valid_retr if c not in set(valid_model)]

    seen = set()
    chosen = []
    for mid in agreed + model_only + retr_only:
        if mid in seen:
            continue
        seen.add(mid)
        chosen.append(mid)
        if len(chosen) >= budget:
            break
    return chosen


def decide(ds, bundle, llm_draft):
    # type: (object, Dict[str, object], Optional[Dict[str, object]]) -> Decision
    message_row = bundle["message_row"]
    dossier = bundle["dossier"]
    safety_report = bundle["safety_report"]
    candidates = bundle["evidence_candidates"]

    decision = Decision(message_row["message_id"])
    decision.llm_draft = llm_draft
    decision.safety_report = safety_report

    fired = [
        name for name in safety_report.__slots__
        if getattr(safety_report, name).fired
    ]
    decision.trace.append("detectors_fired: %s" % (fired or "none"))
    if llm_draft:
        decision.trace.append(
            "llm_draft: action=%s message_type=%s reason_key=%s confidence_adjust=%s"
            % (llm_draft.get("action"), llm_draft.get("message_type"),
               llm_draft.get("reason_key"), llm_draft.get("confidence_adjust"))
        )
        decision.trace.append("llm_rationale: %s" % llm_draft.get("rationale", ""))
    else:
        decision.trace.append("llm_draft: none (--no-llm)")

    if _business_well_corroborated(dossier):
        decision.trace.append(
            "business well-corroborated (verified, domain matches, >=1yr old, "
            "<=10 reports): credential/payment overrides step down to advisory"
        )

    override = _apply_overrides(dossier, safety_report, llm_draft)

    if override is not None:
        name, action, message_type, reason_key = override
        decision.override_applied = name
        decision.action = action
        decision.message_type = message_type
        decision.reason_key = reason_key
        decision.override_rationale = getattr(safety_report, name, None).explanation \
            if hasattr(safety_report, name) else \
            "deterministic override %r took precedence over the LLM draft" % name
        decision.trace.append(
            "OVERRIDE APPLIED: %s -> %s/%s (reason_key=%s)"
            % (name, action, message_type, reason_key)
        )
    elif llm_draft is not None:
        decision.action = llm_draft["action"]
        decision.message_type = llm_draft["message_type"]
        decision.reason_key = llm_draft["reason_key"]
        decision.trace.append("no override; LLM draft accepted")
    else:
        # --no-llm and no override fired: fall back to a safe, honest default.
        decision.action = "digest"
        decision.message_type = "unknown"
        decision.reason_key = _pick_reason_key(
            "sender_unfamiliar_message_show_urgency_payment",
            "digest", "unknown", [],
        )
        decision.trace.append("no override and no LLM draft; defaulted to digest/unknown")

    template = REASON_LIBRARY[decision.reason_key]
    decision.reason_text = template.text

    # Confidence: template base (per-message_type where the samples showed
    # it varies), nudged by the model's small adjustment, clamped to [0,1].
    base = template.confidence_for(decision.message_type)
    adjust = 0.0
    if llm_draft is not None and decision.override_applied is None:
        try:
            adjust = float(llm_draft.get("confidence_adjust") or 0.0)
        except (TypeError, ValueError):
            adjust = 0.0
        adjust = max(-_MAX_CONFIDENCE_ADJUST, min(_MAX_CONFIDENCE_ADJUST, adjust))
    decision.confidence = max(0.0, min(1.0, base + adjust))
    decision.trace.append(
        "confidence: base=%.3f (template=%s, type=%s) adjust=%+.3f -> %.3f"
        % (base, decision.reason_key, decision.message_type, adjust, decision.confidence)
    )

    candidate_ids = [c.message_id for c in candidates]
    model_ids = (llm_draft or {}).get("evidence_message_ids") or []
    dropped = [m for m in model_ids if m not in ds.history_by_id]
    budget = _evidence_budget(decision.reason_key)
    decision.evidence_message_ids = _valid_evidence_ids(
        ds, candidate_ids, model_ids, budget
    )
    decision.trace.append(
        "evidence_budget: %d (reason_key %r %s a repeated-pattern claim)"
        % (budget, decision.reason_key,
           "makes" if budget == 2 else "does not make")
    )
    if dropped:
        decision.trace.append(
            "discarded %d model-supplied evidence id(s) not present in "
            "message_history.csv: %s" % (len(dropped), dropped)
        )
    decision.trace.append("evidence: %s" % (decision.evidence_message_ids or "none"))

    return decision
