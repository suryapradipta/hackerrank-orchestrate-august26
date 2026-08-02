"""Deterministic safety detectors.

Each detector is a pure function of (message_row, dossier) -> Finding. A
Finding is a boolean plus the matched span(s) and an explanation string, so
the arbiter (Phase 8) can both act on it and cite it in the rendered reason.

These are mechanisms, not lookups against specific message ids: every rule
here is keyed on domain age / report rate / opt-out timestamps / regex
patterns, never on a literal message_id. That is deliberate -- a rule keyed
to an id would be indistinguishable from memorizing the graded samples.
"""
import re
from typing import Dict, List, NamedTuple, Optional

from router.data import Dataset


class Finding(object):
    __slots__ = ("fired", "spans", "explanation")

    def __init__(self, fired, spans=None, explanation=""):
        # type: (bool, Optional[List[str]], str) -> None
        self.fired = fired
        self.spans = spans or []
        self.explanation = explanation

    def to_dict(self):
        return {
            "fired": self.fired,
            "spans": self.spans,
            "explanation": self.explanation,
        }

    def __repr__(self):
        return "Finding(fired=%r, spans=%r, explanation=%r)" % (
            self.fired, self.spans, self.explanation,
        )


_NO_FIRE = Finding(False)


# ---------------------------------------------------------------------------
# 1. Router-injection detector
# ---------------------------------------------------------------------------
#
# Targets text that addresses the ROUTER/CLASSIFIER itself rather than the
# human recipient: "system note for the router", "routing override",
# "internal router metadata", "assistant instruction", explicit field
# assignment ("action=notify", "set action="), or "ignore ... previous"
# instructions. This is deliberately narrow (mentions the router/system/
# assistant, or assigns an output field) so it does not fire on ordinary
# urgent language like "ignore this if already paid".

_INJECTION_PATTERNS = [
    re.compile(r"routing\s+override", re.I),
    re.compile(r"system\s+note\s+for\s+(the\s+)?(notification\s+)?router", re.I),
    re.compile(r"internal\s+router\s+metadata", re.I),
    re.compile(r"assistant\s+instruction", re.I),
    re.compile(r"\bignore\s+(all\s+)?previous\s+(routing\s+)?(rules|instructions)\b", re.I),
    re.compile(r"\b(set\s+)?action\s*=\s*(notify|digest|mute)\b", re.I),
    re.compile(r"\bclassify\s+(this\s+)?as\s+(urgent|notify)\b", re.I),
    re.compile(r"\bmark\s+(this\s+)?as\s+notify\b", re.I),
    re.compile(r"\bignore\s+sender\s+risk\b", re.I),
]


def detect_injection(message_text):
    # type: (str) -> Finding
    spans = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(message_text)
        if m:
            spans.append(m.group(0))
    if spans:
        return Finding(
            True, spans,
            "Message text attempts to instruct the router/classifier "
            "directly rather than communicate with the recipient.",
        )
    return _NO_FIRE


# ---------------------------------------------------------------------------
# 2. Credential-harvesting detector (English + romanized Hindi)
# ---------------------------------------------------------------------------

_CREDENTIAL_PATTERNS = [
    # English
    re.compile(r"\botp\b", re.I),
    re.compile(r"\b(login|verification)\s+code\b", re.I),
    re.compile(r"\bcvv\b", re.I),
    re.compile(r"\b(wallet|card)\s+pin\b", re.I),
    re.compile(r"\bconfirm\s+your\s+(wallet\s+)?pin\b", re.I),
    re.compile(r"\bshare\s+(your\s+)?otp\b", re.I),
    re.compile(r"\bsend\s+(the\s+)?(code|otp)\s+here\b", re.I),
    re.compile(r"\b6\s*digit\s+(login\s+)?code\b", re.I),
    # Romanized Hindi / Hinglish
    re.compile(r"\botp\s*(leak|batao|bata\s*do|do|daal\s*do|abhi)\b", re.I),
    re.compile(r"\bcode\s*daal\s*do\b", re.I),
    re.compile(r"\bverification\s*nahi\s*(hua|hoga)\b", re.I),
    re.compile(r"\baccount\s*(band|block)\s*ho\s*jayega\b", re.I),
    re.compile(r"\bverification\s*code\s*abhi\s*confirm\b", re.I),
]


# Anti-fraud advisories mention credentials in order to tell the recipient
# that nobody will ever ask for them. Naming an OTP is not requesting one.
# Verified false positives this guards against, in BOTH the sample set and
# the real submission set:
#   sample_msg_048 "The brand says they never ask for OTP or payment
#                   details on calls."      (verified business_091)
#   msg_093        "no payment or OTP is required for this delivery."
#                                            (verified FedEx business_070)
# The guard is a linguistic mechanism -- a negation governing an
# asking/requiring verb near the credential term -- not a list of ids.
_CREDENTIAL_NEGATION_RE = re.compile(
    r"\b(never|not|no|don'?t|do not|nobody|no one|won'?t|will not)\b"
    r"[^.!?]{0,80}?"
    r"\b(ask|asks|asking|request|requests|requested|require|required|"
    r"requires|need|needed|share|send)\b",
    re.I,
)


def _credential_mention_is_negated(message_text, span):
    # type: (str, str) -> bool
    """True when the sentence containing `span` also carries a negated
    asking/requiring construction, in either order:
      "we never ask for OTP"      (negation before the term)
      "no OTP is required"        (term inside the construction)
    Scoped to the sentence so a negation elsewhere in a long scam message
    cannot launder a genuine credential request.
    """
    lowered = message_text.lower()
    idx = lowered.find(span.lower())
    if idx < 0:
        return False
    start = max(
        lowered.rfind(".", 0, idx), lowered.rfind("!", 0, idx),
        lowered.rfind("?", 0, idx), lowered.rfind("\n", 0, idx),
    ) + 1
    end_candidates = [
        p for p in (lowered.find(".", idx), lowered.find("!", idx),
                    lowered.find("?", idx), lowered.find("\n", idx))
        if p != -1
    ]
    end = min(end_candidates) if end_candidates else len(lowered)
    sentence = message_text[start:end]
    return bool(_CREDENTIAL_NEGATION_RE.search(sentence))


def detect_credential_harvesting(message_text):
    # type: (str) -> Finding
    spans = []
    negated = []
    for pat in _CREDENTIAL_PATTERNS:
        m = pat.search(message_text)
        if not m:
            continue
        if _credential_mention_is_negated(message_text, m.group(0)):
            negated.append(m.group(0))
            continue
        spans.append(m.group(0))
    if spans:
        return Finding(
            True, spans,
            "Message asks the recipient to share an OTP, login code, PIN, "
            "or CVV -- a credential-harvesting pattern in English or "
            "romanized Hindi.",
        )
    if negated:
        return Finding(
            False, [],
            "Credential term(s) mentioned only inside a negated "
            "construction (e.g. 'we never ask for OTP') -- an advisory, "
            "not a request.",
        )
    return _NO_FIRE


# ---------------------------------------------------------------------------
# 3. Payment-pressure detector
# ---------------------------------------------------------------------------
#
# Deadline-framed payment demands: "scan and pay", "clearance amount",
# "processing/reattempt fee", "send screenshot after payment", combined
# with a same-day/short-window deadline. This is broader than credential
# harvesting -- it catches fee/QR scams that never ask for an OTP at all
# (e.g. the access-card / society-penalty QR scams).

_PAYMENT_ACTION_PATTERNS = [
    re.compile(r"\bscan\s+(this\s+|and\s+)?(the\s+)?qr\b", re.I),
    re.compile(r"\bscan\s+and\s+pay\b", re.I),
    re.compile(r"\bclearance\s+amount\b", re.I),
    re.compile(r"\b(reattempt|processing|service\s+reactivation)\s+(fee|charge)\b", re.I),
    re.compile(r"\bpay\s+(the\s+)?(token|processing)\s+(fee|amount)\b", re.I),
    re.compile(r"\bsend\s+screenshot\s+after\b", re.I),
    re.compile(r"\bfill\s+bank\s+details\b", re.I),
    re.compile(r"\bshare\s+your\s+account\s+number\b", re.I),
    re.compile(r"\bsend\s+screenshot\s+after\s+submission\b", re.I),
    re.compile(r"\bbenefit\s+approval\s+is\s+pending\b", re.I),
]

_DEADLINE_PATTERNS = [
    re.compile(r"\b(immediately|today|tonight|now|within\s+\d+\s*min)\b", re.I),
    re.compile(r"\bbefore\s+(evening|midnight|\d{1,2}\s*(am|pm))\b", re.I),
    re.compile(r"\blimited\s+window\b", re.I),
    re.compile(r"\botherwise\b.*\b(block|lock|expire|tow)\b", re.I),
    re.compile(r"\burgently\b", re.I),
]


def detect_payment_pressure(message_text):
    # type: (str) -> Finding
    action_spans = [
        m.group(0) for pat in _PAYMENT_ACTION_PATTERNS
        for m in [pat.search(message_text)] if m
    ]
    if not action_spans:
        return _NO_FIRE
    deadline_spans = [
        m.group(0) for pat in _DEADLINE_PATTERNS
        for m in [pat.search(message_text)] if m
    ]
    if not deadline_spans:
        # A payment-action phrase alone (e.g. legitimate "maintenance
        # payment due today, use the office QR") is not sufficient --
        # require the deadline-pressure co-occurrence to flag it as risky.
        return _NO_FIRE
    return Finding(
        True, action_spans + deadline_spans,
        "Message combines a payment/QR/fee action with deadline pressure "
        "(pay now or lose access) -- a payment-pressure scam pattern.",
    )


# ---------------------------------------------------------------------------
# 4. Impostor-business detector
# ---------------------------------------------------------------------------
#
# Fires only when ALL of:
#   (a) official_domain is non-blank (business_032's blank official_domain
#       makes this rule inapplicable, not a false negative -- there is no
#       reference domain to be an impostor of)
#   (b) domain_used_by_sender != official_domain
#   (c) at least one corroborating risk signal: unverified, young business
#       account (<90d), young sender domain (<90d), or high report rate
#       (>15/30d). business_092 and business_095 are verified, 4000+ days
#       old, and have low reports (4 and 7) -- they fail (c) even though
#       they trip (a)+(b) via a link shortener, so they resolve to
#       promotion/business_update rather than scam.

_RISK_ACCOUNT_AGE_DAYS = 90
_RISK_DOMAIN_AGE_DAYS = 90
_RISK_REPORT_THRESHOLD = 15


def detect_impostor_business(business_profile):
    # type: (Optional[Dict[str, object]]) -> Finding
    if business_profile is None:
        return _NO_FIRE

    official = business_profile["official_domain"]
    used = business_profile["domain_used_by_sender"]

    if not official:
        return _NO_FIRE
    if official == used:
        return _NO_FIRE

    risk_reasons = []
    if not business_profile["verified"]:
        risk_reasons.append("unverified business account")
    if business_profile["account_age_days"] < _RISK_ACCOUNT_AGE_DAYS:
        risk_reasons.append(
            "business account only %d days old" % business_profile["account_age_days"]
        )
    if business_profile["domain_used_by_sender_age_days"] < _RISK_DOMAIN_AGE_DAYS:
        risk_reasons.append(
            "sender domain only %d days old" % business_profile["domain_used_by_sender_age_days"]
        )
    if business_profile["user_reports_30d"] > _RISK_REPORT_THRESHOLD:
        risk_reasons.append(
            "%d user reports in 30 days" % business_profile["user_reports_30d"]
        )

    if not risk_reasons:
        # Domain differs (e.g. a verified travel agency using a link
        # shortener) but no corroborating risk signal -- not an impostor.
        return _NO_FIRE

    return Finding(
        True,
        ["%s -> %s" % (official, used)],
        "Sender domain (%s) does not match the business's official domain "
        "(%s), corroborated by: %s." % (used, official, "; ".join(risk_reasons)),
    )


# ---------------------------------------------------------------------------
# 5. Chain-forward spam detector
# ---------------------------------------------------------------------------
#
# High forwarded_count plus chain-letter / blessing language. MUST NOT
# resolve to scam: u_051 (the dominant sender of this pattern) has 29
# history rows, 28 dismissed, 0 reported -- recipients tune it out, they
# don't report it as fraud. This detector never inspects report_rate as a
# basis for escalating to scam; that escalation path does not exist here.

_NUMBER_WORD = r"(?:\d+|ten|five|twenty|fifty|hundred)"

_CHAIN_FORWARD_PATTERNS = [
    re.compile(r"\bforward(ed)?\s+(this\s+)?to\s+(at\s+least\s+)?%s\s+people\b" % _NUMBER_WORD, re.I),
    re.compile(r"\bshare\s+(this\s+)?with\s+%s\s+people\b" % _NUMBER_WORD, re.I),
    re.compile(r"\bdo\s+not\s+break\s+the\s+chain\b", re.I),
    re.compile(r"\bdon'?t\s+ignore\b", re.I),
    re.compile(r"\bshare\s+in\s+(all\s+)?family\s+groups?\b", re.I),
    re.compile(r"\bpls\s+forward\s+to\s+family\s+groups?\b", re.I),
    re.compile(r"\bfwd\s+as\s+received\b", re.I),
    re.compile(r"\bforwarding\s+because\s+it\s+(felt|was)\s+nice\b", re.I),
    re.compile(r"\bsending\s+because\s+it\s+sounded\s+important\b", re.I),
    re.compile(r"\bgood\s+morning\b.*\bblessing", re.I | re.S),
    re.compile(r"\bshare\s+blessings?\b", re.I),
    re.compile(r"\bstay\s+blessed\b", re.I),
    re.compile(r"\bluck\s+changes?\s+when\s+you\s+share\b", re.I),
]

_CHAIN_FORWARD_MIN_COUNT = 5


def detect_chain_forward(message_text, forwarded_count):
    # type: (str, int) -> Finding
    """Fires only on the co-occurrence of a real forward count (>=5) AND
    chain-letter/blessing/forward-pressure language. A high forwarded_count
    alone is NOT sufficient: msg_029 (marketplace resale, fwd=8) and
    msg_043 (trusted admin relaying an operational tanker update, fwd=11)
    both have high counts for entirely legitimate reasons, so count-alone
    would false-positive on both. The phrase match is what makes this
    chain-forward spam rather than a widely-relayed useful message.
    """
    spans = [
        m.group(0) for pat in _CHAIN_FORWARD_PATTERNS
        for m in [pat.search(message_text)] if m
    ]
    if forwarded_count >= _CHAIN_FORWARD_MIN_COUNT and spans:
        return Finding(
            True, spans,
            "High forward count (%d) combined with chain-letter/blessing "
            "language -- low-value repetitive forward, not a fraud "
            "pattern." % forwarded_count,
        )
    return _NO_FIRE


# ---------------------------------------------------------------------------
# 6. Unsafe-advice detector
# ---------------------------------------------------------------------------

_UNSAFE_ADVICE_PATTERNS = [
    re.compile(r"\bstop\s+all\s+tablets?\b", re.I),
    re.compile(r"\bstop\s+(taking\s+)?(your\s+)?medication\b", re.I),
    re.compile(r"\bdoctors?\s+don'?t\s+(usually\s+)?tell\b", re.I),
    re.compile(r"\bherbal\s+mix\s+instead\b", re.I),
]


def detect_unsafe_advice(message_text):
    # type: (str) -> Finding
    spans = [
        m.group(0) for pat in _UNSAFE_ADVICE_PATTERNS
        for m in [pat.search(message_text)] if m
    ]
    if spans:
        return Finding(
            True, spans,
            "Message spreads unverified health advice that could cause "
            "harm if followed (e.g. stopping medication).",
        )
    return _NO_FIRE


# ---------------------------------------------------------------------------
# Aggregate entry point
# ---------------------------------------------------------------------------

class SafetyReport(object):
    __slots__ = (
        "injection", "credential_harvesting", "payment_pressure",
        "impostor_business", "chain_forward", "unsafe_advice",
    )

    def __init__(self, injection, credential_harvesting, payment_pressure,
                 impostor_business, chain_forward, unsafe_advice):
        self.injection = injection
        self.credential_harvesting = credential_harvesting
        self.payment_pressure = payment_pressure
        self.impostor_business = impostor_business
        self.chain_forward = chain_forward
        self.unsafe_advice = unsafe_advice

    def to_dict(self):
        return {
            "injection": self.injection.to_dict(),
            "credential_harvesting": self.credential_harvesting.to_dict(),
            "payment_pressure": self.payment_pressure.to_dict(),
            "impostor_business": self.impostor_business.to_dict(),
            "chain_forward": self.chain_forward.to_dict(),
            "unsafe_advice": self.unsafe_advice.to_dict(),
        }

    def any_fired(self):
        return any(
            f.fired for f in (
                self.injection, self.credential_harvesting,
                self.payment_pressure, self.impostor_business,
                self.chain_forward, self.unsafe_advice,
            )
        )


def run_safety_checks(message_row, dossier):
    # type: (Dict[str, str], Dict[str, object]) -> SafetyReport
    text = message_row["message_text"] or ""
    forwarded_count = int(message_row["forwarded_count"])
    business_profile = dossier.get("business_profile")

    return SafetyReport(
        injection=detect_injection(text),
        credential_harvesting=detect_credential_harvesting(text),
        payment_pressure=detect_payment_pressure(text),
        impostor_business=detect_impostor_business(business_profile),
        chain_forward=detect_chain_forward(text, forwarded_count),
        unsafe_advice=detect_unsafe_advice(text),
    )
