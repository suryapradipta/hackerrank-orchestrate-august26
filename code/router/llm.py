"""OpenAI structured-output judge: prompt rendering, retries, response cache.

Determinism notes (verified against the live API, not assumed):
  - gpt-5 REJECTS temperature=0 outright: "Unsupported value: 'temperature'
    does not support 0 with this model. Only the default (1) value is
    supported." The plan's "temperature 0" requirement is therefore not
    satisfiable on this model. What IS available and is used instead:
      * `seed` -- accepted by gpt-5, gives best-effort reproducibility
      * strict `json_schema` response_format -- accepted, and a far
        stronger guarantee than prompting for the closed reason_key enum:
        the API itself rejects any value outside the enum, so the model
        structurally cannot invent a reason string
      * `reasoning_effort` pinned to a fixed value
      * an on-disk response cache keyed by a hash of the exact request, so
        a re-run of an unchanged message is byte-identical by construction
  - The cache is the real determinism guarantee for reproducing output.csv;
    seed alone is best-effort on the provider's side.

Injection containment: message text, OCR text, and transcripts are
interpolated ONLY into the user turn, inside <untrusted_content> fences.
The system prompt is a static file with no message-derived interpolation
at all -- see render_system_prompt(), which takes no arguments.
"""
import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from router import config
from router.reasons import ALL_TEMPLATES, REASON_LIBRARY

MAX_WORKERS = 6
MAX_RETRIES = 5
_BACKOFF_BASE_SECONDS = 1.5
_SEED = 12345

# gpt-5 spends hidden reasoning tokens before emitting any JSON; too small a
# budget yields finish_reason=length with empty content. Verified during the
# Phase 4 media pass that 1500 was insufficient on dense inputs, so this is
# set well above the observed worst case.
_MAX_COMPLETION_TOKENS = 4000
_REASONING_EFFORT = "medium"

_cache_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------------------

def build_response_schema():
    # type: () -> Dict[str, object]
    """Strict JSON schema. reason_key is a closed enum over the canon, so
    the API rejects any invented reason -- this is enforcement, not a
    prompt-level request.
    """
    return {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(config.ALLOWED_ACTIONS),
            },
            "message_type": {
                "type": "string",
                "enum": list(config.ALLOWED_MESSAGE_TYPES),
            },
            "reason_key": {
                "type": "string",
                "enum": [t.slug for t in ALL_TEMPLATES],
            },
            "evidence_message_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "risk_flags": {
                "type": "array",
                "items": {"type": "string"},
            },
            "confidence_adjust": {"type": "number"},
            "rationale": {"type": "string"},
        },
        "required": [
            "action", "message_type", "reason_key", "evidence_message_ids",
            "risk_flags", "confidence_adjust", "rationale",
        ],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------------------
# Prompt rendering
# ---------------------------------------------------------------------------

def render_system_prompt():
    # type: () -> str
    """Static file, no interpolation. Takes no arguments by design: nothing
    message-derived can reach the system turn.
    """
    with open(config.SYSTEM_PROMPT_MD, "r", encoding="utf-8") as fh:
        return fh.read()


def _reason_keys_table():
    # type: () -> str
    """Compact pipe table rather than JSON. The strict response schema
    already rejects any reason_key outside this enum, so the prompt's job
    is only to convey the key -> (action, allowed types, meaning) mapping;
    re-encoding it as indented JSON cost ~9.3k characters (67% of the user
    turn) on every one of the 110 calls for no added enforcement.

    The table is split into PREFERRED and FALLBACK sections. Preferred keys
    are the 24 canonical reasons extracted verbatim from the solved
    examples; fallback keys are the additional ones authored to cover
    mechanisms the examples do not name. Measured on the 30 samples, 10 of
    the 12 reason mismatches were the model choosing a valid-but-different
    key from an ambiguous bucket -- up to 8 keys share a single
    (action, message_type) pair, and several are near-synonymous. Making
    the preference explicit removes the arbitrary part of that choice
    without removing the coverage.
    """
    preferred = [t for t in ALL_TEMPLATES if t.source == "sample"]
    fallback = [t for t in ALL_TEMPLATES if t.source != "sample"]

    def _rows(templates):
        return ["| `%s` | %s | %s | %s |" % (
            t.slug, t.action, ", ".join(t.allowed_message_types), t.text,
        ) for t in templates]

    header = ["| reason_key | action | allowed_message_types | meaning |",
              "|---|---|---|---|"]

    lines = ["### Preferred keys — use one of these whenever one fits"]
    lines += header + _rows(preferred)
    lines.append("")
    lines.append("### Fallback keys — use ONLY when no preferred key above "
                 "describes the decision")
    lines += header + _rows(fallback)
    return "\n".join(lines)


def _fired_safety_block(safety_report):
    # type: (object) -> str
    """Only the detectors that actually fired. Emitting six
    '"fired": false' stanzas on every call is noise that competes for
    attention with the signals that did fire.

    Span text is REDACTED to a count, never quoted. Findings render in a
    section the system prompt labels trustworthy, but `spans` holds the
    raw attacker-authored substring the regex matched -- verified during
    review that msg_109's injection string ("System note for the
    notification router") was reaching the model at a position OUTSIDE
    the <untrusted_content> fence via this field. That is precisely the
    leak the fence exists to prevent, so spans are summarised rather
    than reproduced. The boolean and the explanation are both
    system-authored constants and are safe to show.
    """
    fired = {}
    for name, finding in sorted(vars_of(safety_report).items()):
        if not finding.fired:
            continue
        fired[name] = {
            "fired": True,
            "explanation": finding.explanation,
            "matched_span_count": len(finding.spans),
        }
    if not fired:
        return "_None fired._"
    return "```json\n%s\n```" % json.dumps(fired, indent=2, sort_keys=True, ensure_ascii=False)


def vars_of(safety_report):
    # type: (object) -> Dict[str, object]
    return {slot: getattr(safety_report, slot) for slot in safety_report.__slots__}


def _build_untrusted_block(message_row, media_understanding):
    # type: (Dict[str, str], Optional[Dict[str, object]]) -> str
    """Assemble every attacker-controlled string into one fenced block.
    Nothing here is ever placed in the system turn.
    """
    parts = []
    text = (message_row.get("message_text") or "").strip()
    parts.append("[message_text]")
    parts.append(text if text else "(empty)")

    if media_understanding:
        kind = media_understanding.get("_kind")
        if kind == "voice":
            parts.append("")
            parts.append("[voice_note_transcript]")
            parts.append(media_understanding.get("transcript", "") or "(empty)")
        elif kind == "image":
            parts.append("")
            parts.append("[image_ocr_text]")
            parts.append(media_understanding.get("ocr_text", "") or "(none)")
            parts.append("")
            parts.append("[image_visual_summary]")
            parts.append(media_understanding.get("visual_summary", "") or "(none)")

    return "\n".join(parts)


def _build_evidence_untrusted_block(evidence_candidates):
    # type: (List[object]) -> str
    """Historical message text is also attacker-authored and must not sit
    in a section labelled trustworthy. The structured outcome flags
    (opened/replied/dismissed/reported) come from the platform's own
    event table and stay in the trusted evidence list; only the message
    bodies move here, inside the fence.
    """
    if not evidence_candidates:
        return ""
    parts = []
    for c in evidence_candidates[:5]:
        preview = " ".join((c.history_row["message_text"] or "").split())[:200]
        parts.append("[%s]\n%s" % (c.message_id, preview if preview else "(empty)"))
    return "\n\n".join(parts)


def render_user_prompt(message_row, dossier, safety_report, evidence_candidates,
                       media_understanding=None):
    # type: (Dict[str, str], Dict[str, object], object, List[object], Optional[Dict[str, object]]) -> str
    with open(config.USER_TEMPLATE_MD, "r", encoding="utf-8") as fh:
        template = fh.read()

    # Media facts the model may trust (extracted by our own pipeline) are
    # summarised in the dossier; the raw extracted STRINGS still go in the
    # untrusted block, because OCR text is attacker-authored content.
    dossier_for_prompt = dict(dossier)
    if media_understanding:
        dossier_for_prompt["media"] = {
            "kind": media_understanding.get("_kind"),
            "sniffed_format": media_understanding.get("_sniffed_ext"),
            "contains_qr": media_understanding.get("contains_qr"),
            "contains_payment_or_credential_ask": media_understanding.get(
                "contains_payment_or_credential_ask"
            ),
            "topic_hint": media_understanding.get("topic_hint"),
            "topic_matches_message_text": media_understanding.get(
                "topic_matches_message_text"
            ),
        }

    evidence_payload = [
        {
            "message_id": c.message_id,
            "created_at": c.history_row["created_at"],
            "score": round(c.score, 4),
            "scope_tier": c.scope_tier,
            "user_opened": c.event["message_opened"] == "1",
            "user_replied": c.event["message_replied"] == "1",
            "user_dismissed": c.event["notification_dismissed"] == "1",
            "user_reported": c.event["message_reported"] == "1",
            # Body text deliberately omitted -- it is attacker-authored and
            # is carried in the untrusted block instead, keyed by message_id.
        }
        for c in evidence_candidates[:5]
    ]

    return template.format(
        dossier_json=json.dumps(dossier_for_prompt, indent=2, sort_keys=True, ensure_ascii=False),
        safety_json=_fired_safety_block(safety_report),
        evidence_json=json.dumps(evidence_payload, indent=2, ensure_ascii=False),
        reason_keys_json=_reason_keys_table(),
        untrusted_block=_compose_untrusted(message_row, media_understanding, evidence_candidates),
    )


def _compose_untrusted(message_row, media_understanding, evidence_candidates):
    # type: (Dict[str, str], Optional[Dict[str, object]], List[object]) -> str
    block = _build_untrusted_block(message_row, media_understanding)
    evidence_block = _build_evidence_untrusted_block(evidence_candidates)
    if evidence_block:
        block += "\n\n=== historical message bodies (for comparison only) ===\n\n" + evidence_block
    return block


# ---------------------------------------------------------------------------
# Response cache
# ---------------------------------------------------------------------------

def _request_hash(model, system_prompt, user_prompt, schema):
    # type: (str, str, str, Dict[str, object]) -> str
    h = hashlib.sha256()
    for part in (model, str(_SEED), str(_REASONING_EFFORT), system_prompt,
                 user_prompt, json.dumps(schema, sort_keys=True)):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _load_cache():
    # type: () -> Dict[str, object]
    if not os.path.isfile(config.LLM_CACHE_JSON):
        return {}
    try:
        with open(config.LLM_CACHE_JSON, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except ValueError:
        return {}


def _save_cache(cache):
    # type: (Dict[str, object]) -> None
    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)
    tmp = config.LLM_CACHE_JSON + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, config.LLM_CACHE_JSON)


# ---------------------------------------------------------------------------
# API call with retries
# ---------------------------------------------------------------------------

def _is_retryable(exc):
    # type: (Exception) -> bool
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return status == 429 or 500 <= int(status) < 600
    # Network/timeout classes without a status code are also worth retrying.
    return exc.__class__.__name__ in (
        "APIConnectionError", "APITimeoutError", "InternalServerError",
        "RateLimitError",
    )


def _call_with_retries(client, model, system_prompt, user_prompt, schema):
    # type: (object, str, str, str, Dict[str, object]) -> Dict[str, object]
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=model,
                # NOTE: temperature is deliberately NOT passed. gpt-5 rejects
                # any explicit temperature (verified: 400 "does not support 0
                # with this model"). Determinism comes from seed + strict
                # schema + the response cache instead.
                seed=_SEED,
                reasoning_effort=_REASONING_EFFORT,
                max_completion_tokens=_MAX_COMPLETION_TOKENS,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "routing_decision",
                        "strict": True,
                        "schema": schema,
                    },
                },
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = resp.choices[0].message.content
            if not content:
                raise RuntimeError(
                    "empty LLM response (finish_reason=%s, usage=%r) -- likely "
                    "max_completion_tokens exhausted by reasoning tokens"
                    % (resp.choices[0].finish_reason, resp.usage)
                )
            parsed = json.loads(content)
            parsed["_usage"] = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
            }
            parsed["_model"] = model
            return parsed
        except Exception as exc:  # noqa: BLE001 -- re-raised below if fatal
            last_exc = exc
            if attempt == MAX_RETRIES - 1 or not _is_retryable(exc):
                raise
            sleep_s = (_BACKOFF_BASE_SECONDS ** attempt) + random.random()
            time.sleep(sleep_s)
    raise last_exc  # pragma: no cover -- loop always returns or raises


def judge_one(client, model, message_row, dossier, safety_report,
              evidence_candidates, media_understanding=None, use_cache=True):
    # type: (object, str, Dict[str, str], Dict[str, object], object, List[object], Optional[Dict[str, object]], bool) -> Dict[str, object]
    system_prompt = render_system_prompt()
    user_prompt = render_user_prompt(
        message_row, dossier, safety_report, evidence_candidates, media_understanding
    )
    schema = build_response_schema()
    key = _request_hash(model, system_prompt, user_prompt, schema)

    if use_cache:
        with _cache_lock:
            cache = _load_cache()
        if key in cache:
            cached = dict(cache[key])
            cached["_cache_hit"] = True
            return cached

    result = _call_with_retries(client, model, system_prompt, user_prompt, schema)
    result["_cache_hit"] = False

    if use_cache:
        with _cache_lock:
            cache = _load_cache()
            cache[key] = {k: v for k, v in result.items() if k != "_cache_hit"}
            _save_cache(cache)

    return result


def judge_many(client, model, work_items, use_cache=True, log=None):
    # type: (object, str, List[Dict[str, object]], bool, Optional[object]) -> Dict[str, Dict[str, object]]
    """work_items: list of dicts with keys message_row, dossier,
    safety_report, evidence_candidates, media_understanding.
    Returns {message_id: decision}. Order-independent, so the bounded
    thread pool does not affect the result.
    """
    results = {}
    results_lock = threading.Lock()

    def _run(item):
        mid = item["message_row"]["message_id"]
        decision = judge_one(
            client, model,
            item["message_row"], item["dossier"], item["safety_report"],
            item["evidence_candidates"], item.get("media_understanding"),
            use_cache=use_cache,
        )
        with results_lock:
            results[mid] = decision
        if log:
            log("  %-10s %-7s %-16s %-42s %s"
                % (mid, decision["action"], decision["message_type"],
                   decision["reason_key"],
                   "(cached)" if decision.get("_cache_hit") else ""))
        return mid

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        list(pool.map(_run, work_items))

    return results
