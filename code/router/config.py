"""Environment-driven configuration and repo-relative path resolution.

Every path in this project is resolved relative to REPO_ROOT, never relative
to the process current working directory, so the pipeline behaves the same
whether it's invoked as `python3 code/main.py` from the repo root or from any
other directory.
"""
import os
from typing import Optional

# code/router/config.py -> code/router -> code -> <repo root>
_THIS_FILE = os.path.abspath(__file__)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS_FILE)))
CODE_DIR = os.path.join(REPO_ROOT, "code")
DATASET_DIR = os.path.join(REPO_ROOT, "dataset")
MEDIA_DIR = os.path.join(DATASET_DIR, "media")
IMAGES_DIR = os.path.join(MEDIA_DIR, "images")
AUDIO_DIR = os.path.join(MEDIA_DIR, "audio")
PROMPTS_DIR = os.path.join(CODE_DIR, "prompts")
ARTIFACTS_DIR = os.path.join(CODE_DIR, "artifacts")

MESSAGES_CSV = os.path.join(DATASET_DIR, "messages.csv")
SAMPLE_MESSAGES_CSV = os.path.join(DATASET_DIR, "sample_messages.csv")
USERS_CSV = os.path.join(DATASET_DIR, "users.csv")
GROUPS_CSV = os.path.join(DATASET_DIR, "groups.csv")
GROUP_MEMBERS_CSV = os.path.join(DATASET_DIR, "group_members.csv")
BUSINESS_ACCOUNTS_CSV = os.path.join(DATASET_DIR, "business_accounts.csv")
USER_BUSINESS_HISTORY_CSV = os.path.join(DATASET_DIR, "user_business_history.csv")
MESSAGE_HISTORY_CSV = os.path.join(DATASET_DIR, "message_history.csv")
MESSAGE_EVENTS_CSV = os.path.join(DATASET_DIR, "message_events.csv")
IMAGES_CSV = os.path.join(DATASET_DIR, "images.csv")
VOICE_NOTES_CSV = os.path.join(DATASET_DIR, "voice_notes.csv")
DAILY_NOTIFICATION_SUMMARY_CSV = os.path.join(DATASET_DIR, "daily_notification_summary.csv")
OUTPUT_CSV = os.path.join(DATASET_DIR, "output.csv")

MEDIA_UNDERSTANDING_JSON = os.path.join(ARTIFACTS_DIR, "media_understanding.json")
LLM_CACHE_JSON = os.path.join(ARTIFACTS_DIR, "llm_cache.json")

SYSTEM_PROMPT_MD = os.path.join(PROMPTS_DIR, "system.md")
USER_TEMPLATE_MD = os.path.join(PROMPTS_DIR, "user_template.md")

ALLOWED_ACTIONS = ("notify", "digest", "mute")
ALLOWED_MESSAGE_TYPES = (
    "personal",
    "urgent",
    "event",
    "payment",
    "business_update",
    "promotion",
    "greeting",
    "forward",
    "spam",
    "scam",
    "unknown",
)


def _load_dotenv_if_present():
    """Load .env from the repo root without requiring it to exist."""
    dotenv_path = os.path.join(REPO_ROOT, ".env")
    if not os.path.isfile(dotenv_path):
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(dotenv_path=dotenv_path, override=False)


_load_dotenv_if_present()


def get_openai_api_key():
    # type: () -> Optional[str]
    """Read the OpenAI API key from the environment only. Never hardcode."""
    return os.environ.get("OPENAI_API_KEY")


def get_openai_model():
    # type: () -> str
    return os.environ.get("OPENAI_MODEL", "gpt-5")


def get_openai_vision_model():
    # type: () -> str
    return os.environ.get("OPENAI_VISION_MODEL", get_openai_model())


def get_openai_transcription_model():
    # type: () -> str
    return os.environ.get("OPENAI_TRANSCRIPTION_MODEL", "whisper-1")
