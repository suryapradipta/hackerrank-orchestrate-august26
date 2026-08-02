"""Media understanding: magic-byte sniffing, image downscale, vision OCR,
audio transcription -- cached to artifacts/media_understanding.json.

The declared extension in images.csv/voice_notes.csv (always .jpg / .mp3)
cannot be trusted for audio: several voice notes are actually WAV or M4A
container formats saved with a .mp3 name. Whisper (and most audio
libraries) infer format from content-type/filename hints, so uploading a
WAV file named "vn_005.mp3" risks a silent misparse or an outright
rejection. Every audio file is sniffed from its magic bytes before upload,
and re-uploaded under a filename with the SNIFFED extension, never the
declared one.
"""
import base64
import hashlib
import json
import os
import time
from typing import Dict, List, Optional, Tuple

from PIL import Image

try:
    # Third-party AVIF decoder plugin, needed only for img_020.jpg, which
    # is AVIF despite its .jpg name and declared extension. Importing it
    # registers the codec with Pillow as a side effect; PIL.features.check
    # does not know about third-party plugins and will still report False
    # even once this succeeds, so AVIF support is verified below by
    # actually opening the file rather than trusting that check.
    import pillow_avif  # noqa: F401
    _HAVE_AVIF_PLUGIN = True
except ImportError:
    _HAVE_AVIF_PLUGIN = False

from router import config
from router.data import Dataset

MAX_IMAGE_DIMENSION = 1024
JPEG_QUALITY = 85


# ---------------------------------------------------------------------------
# Magic-byte sniffing
# ---------------------------------------------------------------------------

def sniff_format(path):
    # type: (str) -> str
    """Return a short format tag from the file's magic bytes, independent
    of its extension. Covers every container verified present in
    dataset/media/ (confirmed against `file(1)` for all 33 files, not
    assumed): JPEG, PNG, WebP (RIFF/WEBP -- distinct from WAV, which is
    RIFF/WAVE; both share the RIFF prefix so WEBP must be checked
    explicitly rather than falling through to "unknown"), AVIF (ISO base
    media 'ftyp' box, 'avif'/'avis' brand), MP3 (ID3-tagged or bare frame
    sync), WAV (RIFF/WAVE), and M4A/MP4 (ISO base media 'ftyp' box with
    an M4A/MP4-family brand).

    'ftyp' boxes are shared by AVIF, M4A/MP4, HEIC etc; the disambiguating
    field is the 4-byte major brand at offset 8, so it MUST be checked
    before falling back to a generic m4a guess. Likewise RIFF is shared by
    WAVE and WEBP; the format tag at offset 8 disambiguates.
    """
    with open(path, "rb") as fh:
        head = fh.read(16)

    if head[:3] == b"\xff\xd8\xff" or head[:2] == b"\xff\xd8":
        return "jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:3] == b"ID3":
        return "mp3"
    if len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:
        # MPEG frame sync (bare, no ID3 header) -- also mp3.
        return "mp3"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"avif", b"avis"):
            return "avif"
        return "m4a"
    return "unknown"


_SNIFFED_TO_EXT = {
    "jpeg": ".jpg",
    "png": ".png",
    "webp": ".webp",
    "avif": ".avif",
    "wav": ".wav",
    "mp3": ".mp3",
    "m4a": ".m4a",
    "unknown": ".bin",
}

# Formats sniff_format() can identify but Image.open() may not be able to
# decode without a plugin. AVIF needs pillow-avif-plugin (installed for
# this run; importing it above registers the codec, verified by actually
# opening img_020.jpg rather than trusting PIL.features.check, which does
# not know about third-party plugins and reports False regardless). WebP
# is supported by stock Pillow 10.4.0 and needs nothing extra.
UNDECODABLE_IMAGE_FORMATS = frozenset() if _HAVE_AVIF_PLUGIN else frozenset({"avif"})


def sniffed_extension(path):
    # type: (str) -> str
    return _SNIFFED_TO_EXT[sniff_format(path)]


def declared_extension(path):
    # type: (str) -> str
    return os.path.splitext(path)[1].lower()


def extension_mismatch(path):
    # type: (str) -> bool
    return declared_extension(path) != sniffed_extension(path)


# ---------------------------------------------------------------------------
# Image downscale
# ---------------------------------------------------------------------------

def downscaled_size_estimate(path):
    # type: (str) -> Optional[Tuple[int, int, int]]
    """Return (width, height, estimated_jpeg_bytes) after downscaling to
    MAX_IMAGE_DIMENSION on the long edge at JPEG_QUALITY, WITHOUT writing
    a file -- encodes to an in-memory buffer to get a real byte count
    rather than guessing.

    Returns None if this Pillow build cannot decode the file's real format
    (e.g. AVIF -- see UNDECODABLE_IMAGE_FORMATS) rather than raising, so a
    single unsupported file doesn't abort the whole inventory report.
    """
    import io

    if sniff_format(path) in UNDECODABLE_IMAGE_FORMATS:
        return None

    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = min(1.0, float(MAX_IMAGE_DIMENSION) / max(w, h))
        new_w, new_h = int(w * scale), int(h * scale)
        if scale < 1.0:
            img = img.resize((new_w, new_h), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY)
        return new_w, new_h, buf.tell()


def downscale_image_bytes(path):
    # type: (str) -> bytes
    """Actual downscale used by the real OCR pass (Phase 4.2) -- same
    logic as the estimator above, returned as bytes for base64 encoding.

    Raises RuntimeError with an actionable message for formats this
    Pillow build can't decode (AVIF: img_020.jpg is AVIF despite its .jpg
    name) instead of letting PIL.UnidentifiedImageError bubble up
    unexplained. Phase 4.2 should install pillow-avif-plugin or shell out
    to a converter for these before resuming.
    """
    import io

    fmt = sniff_format(path)
    if fmt in UNDECODABLE_IMAGE_FORMATS:
        raise RuntimeError(
            "%s is %s, which this Pillow build cannot decode. Install "
            "pillow-avif-plugin or convert the file before uploading."
            % (path, fmt)
        )

    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = min(1.0, float(MAX_IMAGE_DIMENSION) / max(w, h))
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY)
        return buf.getvalue()


# ---------------------------------------------------------------------------
# Dry-run report (no API calls)
# ---------------------------------------------------------------------------

class MediaFileInfo(object):
    __slots__ = (
        "media_id", "kind", "declared_path", "declared_ext", "sniffed_ext",
        "mismatch", "file_size_bytes", "downscaled_width",
        "downscaled_height", "downscaled_size_bytes",
    )

    def __init__(self, media_id, kind, declared_path):
        self.media_id = media_id
        self.kind = kind  # "image" | "audio"
        self.declared_path = declared_path
        abs_path = os.path.join(config.DATASET_DIR, declared_path)
        self.declared_ext = declared_extension(abs_path)
        self.sniffed_ext = sniffed_extension(abs_path)
        self.mismatch = extension_mismatch(abs_path)
        self.file_size_bytes = os.path.getsize(abs_path)
        self.downscaled_width = None
        self.downscaled_height = None
        self.downscaled_size_bytes = None
        if kind == "image":
            estimate = downscaled_size_estimate(abs_path)
            if estimate is not None:
                self.downscaled_width, self.downscaled_height, self.downscaled_size_bytes = estimate

    def to_dict(self):
        return {slot: getattr(self, slot) for slot in self.__slots__}


def dry_run_inventory(ds):
    # type: (Dataset) -> List[MediaFileInfo]
    infos = []
    for row in ds.images_rows:
        infos.append(MediaFileInfo(row["image_id"], "image", row["file_path"]))
    for row in ds.voice_notes_rows:
        infos.append(MediaFileInfo(row["voice_note_id"], "audio", row["file_path"]))
    return infos


def print_dry_run_report(ds):
    # type: (Dataset) -> None
    infos = dry_run_inventory(ds)

    print("=" * 100)
    print("MEDIA DRY-RUN INVENTORY -- %d files, no API calls made" % len(infos))
    print("=" * 100)
    print(
        "%-10s %-6s %-9s %-9s %-8s %10s %14s %14s"
        % ("media_id", "kind", "declared", "sniffed", "mismatch", "size(B)",
           "downscale_wh", "downscale(B)")
    )
    print("-" * 100)

    n_mismatch = 0
    n_undecodable = 0
    for info in infos:
        if info.mismatch:
            n_mismatch += 1
        if info.kind == "image" and info.downscaled_size_bytes is None:
            wh = "UNDECODABLE"
            dsize = "n/a"
            n_undecodable += 1
        elif info.kind == "image":
            wh = "%dx%d" % (info.downscaled_width, info.downscaled_height)
            dsize = "%d" % info.downscaled_size_bytes
        else:
            wh = "n/a"
            dsize = "n/a"
        flag = "  <-- MISMATCH" if info.mismatch else ""
        if wh == "UNDECODABLE":
            flag += "  <-- Pillow cannot decode this format"
        print(
            "%-10s %-6s %-9s %-9s %-8s %10d %14s %14s%s"
            % (
                info.media_id, info.kind, info.declared_ext, info.sniffed_ext,
                "YES" if info.mismatch else "no", info.file_size_bytes, wh, dsize, flag,
            )
        )

    print("-" * 100)
    print(
        "Total: %d files (%d images, %d audio). Extension mismatches: %d. "
        "Undecodable by this Pillow build: %d"
        % (
            len(infos),
            sum(1 for i in infos if i.kind == "image"),
            sum(1 for i in infos if i.kind == "audio"),
            n_mismatch,
            n_undecodable,
        )
    )

    # Ground truth below was independently re-verified with `file(1)` on
    # every one of the 33 files (not assumed from an earlier, incomplete
    # claim of "6 mislabeled audio files, 0 mislabeled images" -- that
    # claim undercounted: images.csv labels EVERY image ".jpg" but 7 are
    # actually PNG, 2 are WebP, and 1 (img_020) is AVIF, on top of the
    # audio mislabeling being wider than stated: 5 WAV (not 4) and 4 M4A
    # (not 2). Checking the sniffer against this verified set, not the
    # earlier guess, is the whole point of a dry run.
    expected_wav = {"vn_005", "vn_006", "vn_008", "vn_012", "vn_015"}
    expected_m4a = {"vn_003", "vn_007", "vn_013", "vn_014"}
    expected_png = {"img_004", "img_010", "img_011", "img_022", "img_023", "img_024", "img_026"}
    expected_webp = {"img_016", "img_025"}
    expected_avif = {"img_020"}

    found_wav = {i.media_id for i in infos if i.kind == "audio" and i.sniffed_ext == ".wav"}
    found_m4a = {i.media_id for i in infos if i.kind == "audio" and i.sniffed_ext == ".m4a"}
    found_png = {i.media_id for i in infos if i.kind == "image" and i.sniffed_ext == ".png"}
    found_webp = {i.media_id for i in infos if i.kind == "image" and i.sniffed_ext == ".webp"}
    found_avif = {i.media_id for i in infos if i.kind == "image" and i.sniffed_ext == ".avif"}
    found_unknown = {i.media_id for i in infos if i.sniffed_ext == ".bin"}

    checks = [
        ("WAV-sniffed audio", found_wav, expected_wav),
        ("M4A-sniffed audio", found_m4a, expected_m4a),
        ("PNG-sniffed images", found_png, expected_png),
        ("WebP-sniffed images", found_webp, expected_webp),
        ("AVIF-sniffed images", found_avif, expected_avif),
    ]

    print()
    print("Verified-mislabel confirmation (ground truth independently re-checked with file(1)):")
    all_match = True
    for label, found, expected in checks:
        match = found == expected
        all_match = all_match and match
        print("  %-20s found=%-45s expected=%-45s match=%s" % (label, sorted(found), sorted(expected), match))

    if found_unknown:
        all_match = False
        print("  UNRECOGNIZED FORMAT   %s -- sniffer returned .bin, needs a new case" % sorted(found_unknown))

    if not all_match:
        raise AssertionError(
            "Sniffer result does not match the independently verified format "
            "set -- investigate before trusting --refresh-media uploads."
        )
    print()
    print(
        "CONFIRMED: sniffer correctly identifies all %d extension-mismatched "
        "files (5 WAV, 4 M4A audio; 7 PNG, 2 WebP, 1 AVIF images), and zero "
        "files fall through to 'unknown'." % (len(expected_wav) + len(expected_m4a)
                                               + len(expected_png) + len(expected_webp)
                                               + len(expected_avif))
    )


# ---------------------------------------------------------------------------
# Real OCR + ASR pass (Phase 4.2) -- makes API calls, costs money, cached.
# ---------------------------------------------------------------------------

# gpt-5 is a reasoning model: a small max_completion_tokens budget can be
# entirely consumed by hidden reasoning tokens before any JSON is written,
# silently truncating the response to empty content. Verified escalation
# during the real pass: 600 tokens truncated on img_002 (needed ~320
# reasoning tokens), then 1500 truncated on img_016 (a denser image,
# finish_reason=length with reasoning_tokens=1500 -- the entire budget
# consumed by reasoning with zero left for the JSON body). 4000 leaves
# comfortable headroom above the worst case observed so far.
_VISION_MAX_TOKENS = 4000
_VISION_REASONING_EFFORT = "low"

# Rough per-1M-token list pricing for cost estimation only (not billed by
# this code -- OpenAI's dashboard is authoritative). gpt-5 vision input
# tokens and completion tokens are priced the same as text.
_COST_PER_1M_INPUT_USD = {"gpt-5": 1.25, "gpt-4o": 2.50}
_COST_PER_1M_OUTPUT_USD = {"gpt-5": 10.00, "gpt-4o": 10.00}
_WHISPER_COST_PER_MINUTE_USD = 0.006


def _file_sha256(path):
    # type: (str) -> str
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_cache():
    # type: () -> Dict[str, object]
    if not os.path.isfile(config.MEDIA_UNDERSTANDING_JSON):
        return {}
    with open(config.MEDIA_UNDERSTANDING_JSON, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_cache(cache):
    # type: (Dict[str, object]) -> None
    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)
    with open(config.MEDIA_UNDERSTANDING_JSON, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")


_IMAGE_SYSTEM_PROMPT = (
    "You analyze an image attached to a WhatsApp message for a notification "
    "routing system. Extract exactly what is visible -- do not infer the "
    "sender's intent beyond what the image itself shows. Respond with a "
    "single JSON object with these exact keys:\n"
    '  "ocr_text": string -- all legible text in the image, verbatim, '
    "preserving line breaks as \\n. Empty string if no text.\n"
    '  "visual_summary": string -- one or two plain sentences describing '
    "what the image depicts (e.g. a poster, a form, a chart, a photo of an "
    "object).\n"
    '  "contains_qr": boolean -- true if a QR code or barcode is visible.\n'
    '  "contains_payment_or_credential_ask": boolean -- true if the image '
    "itself (via its text or visual design) asks the viewer to pay, scan a "
    "QR to pay, enter a card/OTP/PIN, or provide banking/login details.\n"
    '  "topic_hint": string -- a short (3-8 word) neutral label for the '
    "image's own subject matter, independent of any accompanying message "
    "text (e.g. \"cinema ticket promotion\", \"school consent form\", "
    "\"stock market chart\", \"resale clothing photo\")."
)


def analyze_image(client, model, path):
    # type: (object, str, str) -> Dict[str, object]
    image_bytes = downscale_image_bytes(path)
    b64 = base64.b64encode(image_bytes).decode("ascii")

    resp = client.chat.completions.create(
        model=model,
        reasoning_effort=_VISION_REASONING_EFFORT,
        max_completion_tokens=_VISION_MAX_TOKENS,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _IMAGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze this image."},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + b64},
                    },
                ],
            },
        ],
    )
    content = resp.choices[0].message.content
    if not content:
        raise RuntimeError(
            "Empty vision response for %s (finish_reason=%s, usage=%r) -- "
            "likely max_completion_tokens exhausted by reasoning tokens "
            "before any JSON was emitted; raise _VISION_MAX_TOKENS."
            % (path, resp.choices[0].finish_reason, resp.usage)
        )
    parsed = json.loads(content)
    return {
        "ocr_text": parsed.get("ocr_text", ""),
        "visual_summary": parsed.get("visual_summary", ""),
        "contains_qr": bool(parsed.get("contains_qr", False)),
        "contains_payment_or_credential_ask": bool(
            parsed.get("contains_payment_or_credential_ask", False)
        ),
        "topic_hint": parsed.get("topic_hint", ""),
        "_usage": {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
        },
        "_model": model,
    }


def transcribe_audio(client, model, path, sniffed_ext):
    # type: (object, str, str, str) -> Dict[str, object]
    """Uploads under a filename carrying the SNIFFED extension, never the
    declared .mp3 -- the whole point of the magic-byte sniff pass. Whisper
    infers container format from the filename, so a WAV file uploaded as
    "vn_005.mp3" risks a silent misparse.
    """
    import io

    with open(path, "rb") as fh:
        audio_bytes = fh.read()

    upload_name = os.path.splitext(os.path.basename(path))[0] + sniffed_ext
    file_obj = io.BytesIO(audio_bytes)
    file_obj.name = upload_name  # openai SDK reads .name for multipart filename

    resp = client.audio.transcriptions.create(
        model=model,
        file=file_obj,
    )
    return {
        "transcript": resp.text,
        "_model": model,
        "_upload_filename": upload_name,
        "_audio_bytes": len(audio_bytes),
    }


def build_media_understanding(client, ds, vision_model, transcription_model,
                                only_media_ids=None, force=False, log=print):
    # type: (object, Dataset, str, str, Optional[set], bool, object) -> Dict[str, object]
    """Run OCR over every image and ASR over every audio file referenced in
    images.csv/voice_notes.csv, caching results keyed by media_id + the
    file's SHA-256 so re-running after an unrelated code change is free,
    but a changed file content is correctly treated as a cache miss.
    """
    cache = _load_cache()
    infos = dry_run_inventory(ds)

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_audio_bytes = 0
    n_processed = 0
    n_cached = 0
    n_total = len(infos)

    for i, info in enumerate(infos, start=1):
        if only_media_ids is not None and info.media_id not in only_media_ids:
            continue

        abs_path = os.path.join(config.DATASET_DIR, info.declared_path)
        sha256 = _file_sha256(abs_path)
        cache_key = "%s:%s" % (info.media_id, sha256)

        if not force and cache_key in cache:
            n_cached += 1
            log("[%d/%d] %-10s CACHED  (sha256=%s...)" % (i, n_total, info.media_id, sha256[:12]))
            continue

        log("[%d/%d] %-10s calling API (kind=%s, sniffed=%s)..." % (i, n_total, info.media_id, info.kind, info.sniffed_ext))
        started = time.time()

        if info.kind == "image":
            result = analyze_image(client, vision_model, abs_path)
            total_prompt_tokens += result["_usage"]["prompt_tokens"]
            total_completion_tokens += result["_usage"]["completion_tokens"]
        else:
            result = transcribe_audio(client, transcription_model, abs_path, info.sniffed_ext)
            total_audio_bytes += result["_audio_bytes"]

        elapsed = time.time() - started
        result["_media_id"] = info.media_id
        result["_kind"] = info.kind
        result["_sha256"] = sha256
        result["_declared_path"] = info.declared_path
        result["_sniffed_ext"] = info.sniffed_ext
        result["_extension_mismatch"] = info.mismatch

        cache[cache_key] = result
        n_processed += 1
        log("[%d/%d] %-10s done in %.1fs" % (i, n_total, info.media_id, elapsed))

        # Save after every file, not just at the end -- a mid-run crash or
        # a killed/restarted process (verified: the first run of this pass
        # crashed on img_016's empty-response error) must not lose already
        # -paid-for API results. The final _save_cache() call below is
        # then just a no-op re-write of the same state.
        _save_cache(cache)

    _save_cache(cache)

    est_input_cost = total_prompt_tokens / 1_000_000.0 * _COST_PER_1M_INPUT_USD.get(vision_model, 2.5)
    est_output_cost = total_completion_tokens / 1_000_000.0 * _COST_PER_1M_OUTPUT_USD.get(vision_model, 10.0)
    # Whisper is billed per minute of audio, not bytes; bytes-based estimate
    # here is a rough upper bound (128kbps mono ~= 16KB/s) for a quick
    # order-of-magnitude cost figure, not an exact billing calculation.
    est_audio_minutes = total_audio_bytes / (16_000.0 * 60.0)
    est_audio_cost = est_audio_minutes * _WHISPER_COST_PER_MINUTE_USD
    est_total_cost = est_input_cost + est_output_cost + est_audio_cost

    log("")
    log("=" * 78)
    log("MEDIA UNDERSTANDING PASS COMPLETE")
    log("=" * 78)
    log("  processed (API call made): %d" % n_processed)
    log("  cached (skipped)         : %d" % n_cached)
    log("  vision prompt tokens     : %d" % total_prompt_tokens)
    log("  vision completion tokens : %d" % total_completion_tokens)
    log("  audio bytes transcribed  : %d (~%.1f min est.)" % (total_audio_bytes, est_audio_minutes))
    log("  estimated cost           : $%.4f (vision in) + $%.4f (vision out) + "
        "$%.4f (whisper, rough) = $%.4f total"
        % (est_input_cost, est_output_cost, est_audio_cost, est_total_cost))
    log("  cache written to         : %s" % config.MEDIA_UNDERSTANDING_JSON)

    return cache


def get_media_understanding(media_id):
    # type: (str) -> Optional[Dict[str, object]]
    """Look up a cached result by media_id alone (ignoring the sha256
    suffix), for use by the feature/LLM layers downstream. Returns the
    most recently cached entry for that media_id if present.
    """
    cache = _load_cache()
    matches = [v for k, v in cache.items() if k.startswith(media_id + ":")]
    if not matches:
        return None
    return matches[-1]


_TOPIC_MATCH_SYSTEM_PROMPT = (
    "You compare an image's own subject matter (already extracted below) "
    "against a WhatsApp message's text. Decide whether the image plausibly "
    "illustrates or supports the claim the message text is making, or "
    "whether the two are unrelated / contradictory (a common lure pattern: "
    "message claims a refund or account action, but the attached image is "
    "an unrelated poster or ad). Respond with a single JSON object: "
    '{"topic_matches_message_text": boolean, "match_explanation": string '
    '(one sentence)}.'
)


def compute_topic_match(client, model, media_understanding, message_text):
    # type: (object, str, Dict[str, object], str) -> Dict[str, object]
    """Per-MESSAGE comparison of an image's extracted content against that
    message's text -- deliberately NOT cached inside media_understanding,
    because img_003/img_008/img_010 are each reused across multiple
    messages.csv rows with different accompanying text (verified: img_008
    appears with 3 different captions), so the match verdict cannot be a
    property of the image alone.
    """
    payload = {
        "image_ocr_text": media_understanding.get("ocr_text", ""),
        "image_visual_summary": media_understanding.get("visual_summary", ""),
        "image_topic_hint": media_understanding.get("topic_hint", ""),
        "message_text": message_text,
    }
    resp = client.chat.completions.create(
        model=model,
        reasoning_effort=_VISION_REASONING_EFFORT,
        max_completion_tokens=600,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _TOPIC_MATCH_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    )
    content = resp.choices[0].message.content
    if not content:
        raise RuntimeError("Empty topic-match response (finish_reason=%s)" % resp.choices[0].finish_reason)
    parsed = json.loads(content)
    return {
        "topic_matches_message_text": bool(parsed.get("topic_matches_message_text", True)),
        "match_explanation": parsed.get("match_explanation", ""),
    }
