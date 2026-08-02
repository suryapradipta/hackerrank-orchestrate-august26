"""Assembles the per-message inputs the LLM judge and arbiter both need.

Single source of truth for "what does the system know about this message",
so --show-prompt, --explain, and the full pipeline run cannot drift apart.
"""
from typing import Dict, List, Optional

from router import features as features_module
from router import media as media_module
from router import retrieval as retrieval_module
from router import safety as safety_module
from router.data import Dataset


def effective_text(row):
    # type: (Dict[str, str]) -> str
    """message_text, or the cached transcript/OCR text when the row is a
    voice/image message with empty text. Shared by retrieval scoring and
    prompt assembly so both see the same content.
    """
    text = row.get("message_text") or ""
    if text.strip():
        return text
    media_id = row.get("media_id")
    if not media_id:
        return text
    mu = media_module.get_media_understanding(media_id)
    if mu is None:
        return text
    if row.get("media_type") == "voice":
        return mu.get("transcript", "") or ""
    if row.get("media_type") == "image":
        return "%s %s" % (mu.get("ocr_text", "") or "", mu.get("visual_summary", "") or "")
    return text


_topic_match_memo = {}  # type: Dict[tuple, Dict[str, object]]


def _topic_match(client, model, media_id, message_id, media_understanding, message_text):
    # type: (object, Optional[str], str, str, Dict[str, object], str) -> Dict[str, object]
    key = (media_id, message_id)
    if key in _topic_match_memo:
        return _topic_match_memo[key]
    if not message_text.strip():
        # No caption to compare against -- "matches" is not meaningful.
        verdict = {"topic_matches_message_text": None, "match_explanation": "no message text to compare"}
    else:
        verdict = media_module.compute_topic_match(
            client, model or "gpt-5", media_understanding, message_text
        )
    _topic_match_memo[key] = verdict
    return verdict


def _leaning_mute(safety_report):
    # type: (object) -> bool
    """Cheap pre-LLM hint used only to order evidence candidates, never to
    decide the action itself.
    """
    return bool(
        safety_report.injection.fired
        or safety_report.credential_harvesting.fired
        or safety_report.payment_pressure.fired
        or safety_report.impostor_business.fired
        or safety_report.chain_forward.fired
        or safety_report.unsafe_advice.fired
    )


def assemble(ds, message_row, topic_match_client=None, topic_match_model=None):
    # type: (Dataset, Dict[str, str], Optional[object], Optional[str]) -> Dict[str, object]
    """Assemble everything known about one message.

    topic_match_client/model, when supplied, enable the per-message
    image-vs-text agreement check. That verdict CANNOT live in the media
    cache: img_003, img_008 and img_010 are each reused across multiple
    messages.csv rows with different captions (verified in Phase 4), so
    whether the image matches "the" text is a property of the pairing,
    not of the image. Results are memoised per (media_id, message_id) for
    the life of the process so a --show-prompt and a subsequent pipeline
    run don't pay for it twice.
    """
    # effective_text must be resolved BEFORE the dossier is built, so
    # surface_features can scan a voice transcript / image OCR text for the
    # request and time-bound signals when message_text is empty.
    text = effective_text(message_row)
    dossier = features_module.build_dossier(ds, message_row, effective_text=text)
    safety_report = safety_module.run_safety_checks(message_row, dossier)

    media_understanding = None
    media_id = message_row.get("media_id")
    if media_id:
        media_understanding = media_module.get_media_understanding(media_id)
        if (
            media_understanding is not None
            and message_row.get("media_type") == "image"
            and topic_match_client is not None
        ):
            media_understanding = dict(media_understanding)
            media_understanding.update(_topic_match(
                topic_match_client, topic_match_model, media_id,
                message_row["message_id"], media_understanding,
                message_row.get("message_text") or "",
            ))

    evidence_candidates = retrieval_module.retrieve_evidence(
        ds, message_row, text,
        leaning_mute=_leaning_mute(safety_report),
        history_text_lookup=effective_text,
    )

    return {
        "message_row": message_row,
        "dossier": dossier,
        "safety_report": safety_report,
        "evidence_candidates": evidence_candidates,
        "media_understanding": media_understanding,
        "effective_text": text,
    }
