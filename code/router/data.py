"""CSV loaders and join indices over dataset/.

Everything here is read-only stdlib csv -- no pandas, no organizer-only
files. All 12 participant-facing CSVs are loaded into plain dicts/lists so
downstream feature code can join without re-parsing. Loading fails loudly
(FileNotFoundError, or a raised DataIntegrityError from the report) rather
than degrading to empty features on a missing or malformed file.
"""
import csv
import os
from typing import Dict, List, Optional, Tuple

from router import config


class DataIntegrityError(Exception):
    """Raised when a join or invariant the pipeline depends on doesn't hold."""


def _read_csv(path):
    # type: (str) -> List[Dict[str, str]]
    if not os.path.isfile(path):
        raise FileNotFoundError("required dataset file missing: %s" % path)
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise DataIntegrityError("dataset file has no rows: %s" % path)
    return rows


class Dataset(object):
    """Loads all 12 dataset CSVs and exposes them as rows + join indices.

    Attributes ending in `_rows` are the raw list-of-dict CSV contents, in
    file order. Attributes ending in `_by_*` are dict indices built from
    those rows for O(1) joins.
    """

    def __init__(self):
        # ---- raw rows, one attribute per CSV -----------------------------
        self.messages_rows = _read_csv(config.MESSAGES_CSV)
        self.sample_messages_rows = _read_csv(config.SAMPLE_MESSAGES_CSV)
        self.users_rows = _read_csv(config.USERS_CSV)
        self.groups_rows = _read_csv(config.GROUPS_CSV)
        self.group_members_rows = _read_csv(config.GROUP_MEMBERS_CSV)
        self.business_accounts_rows = _read_csv(config.BUSINESS_ACCOUNTS_CSV)
        self.user_business_history_rows = _read_csv(config.USER_BUSINESS_HISTORY_CSV)
        self.message_history_rows = _read_csv(config.MESSAGE_HISTORY_CSV)
        self.message_events_rows = _read_csv(config.MESSAGE_EVENTS_CSV)
        self.images_rows = _read_csv(config.IMAGES_CSV)
        self.voice_notes_rows = _read_csv(config.VOICE_NOTES_CSV)
        self.daily_notification_summary_rows = _read_csv(
            config.DAILY_NOTIFICATION_SUMMARY_CSV
        )

        # ---- join indices --------------------------------------------------
        self.users_by_id = self._index_unique(self.users_rows, "user_id")
        self.groups_by_id = self._index_unique(self.groups_rows, "group_id")
        self.business_by_id = self._index_unique(
            self.business_accounts_rows, "business_id"
        )
        self.images_by_id = self._index_unique(self.images_rows, "image_id")
        self.voice_notes_by_id = self._index_unique(
            self.voice_notes_rows, "voice_note_id"
        )

        self.group_members_by_group_user = self._index_unique(
            self.group_members_rows, ("group_id", "user_id")
        )
        self.user_business_by_user_business = self._index_unique(
            self.user_business_history_rows, ("user_id", "business_id")
        )

        # message_history <-> message_events is documented as exactly 1:1
        # keyed by (user_id, message_id); build both directions and let the
        # integrity report prove the 1:1 claim rather than assume it.
        self.history_by_id = self._index_unique(
            self.message_history_rows, "message_id"
        )
        self.events_by_user_message = self._index_unique(
            self.message_events_rows, ("user_id", "message_id")
        )

        self.history_by_user = self._group_by(self.message_history_rows, "user_id")
        self.events_by_message = self._group_by(
            self.message_events_rows, "message_id"
        )

        self.daily_load_by_user_date = self._index_unique(
            self.daily_notification_summary_rows, ("user_id", "date")
        )

        self.messages_by_id = self._index_unique(self.messages_rows, "message_id")
        self.sample_messages_by_id = self._index_unique(
            self.sample_messages_rows, "message_id"
        )

    # -- helpers --------------------------------------------------------------

    @staticmethod
    def _key(row, key_field):
        # type: (Dict[str, str], object) -> object
        if isinstance(key_field, tuple):
            return tuple(row[f] for f in key_field)
        return row[key_field]

    @classmethod
    def _index_unique(cls, rows, key_field):
        # type: (List[Dict[str, str]], object) -> Dict[object, Dict[str, str]]
        """Build a dict keyed by key_field, raising if the key isn't unique."""
        index = {}  # type: Dict[object, Dict[str, str]]
        for row in rows:
            k = cls._key(row, key_field)
            if k in index:
                raise DataIntegrityError(
                    "duplicate key %r for field(s) %r -- expected a unique index"
                    % (k, key_field)
                )
            index[k] = row
        return index

    @classmethod
    def _group_by(cls, rows, key_field):
        # type: (List[Dict[str, str]], object) -> Dict[object, List[Dict[str, str]]]
        groups = {}  # type: Dict[object, List[Dict[str, str]]]
        for row in rows:
            k = cls._key(row, key_field)
            groups.setdefault(k, []).append(row)
        return groups

    # -- convenience joins used throughout features/retrieval -----------------

    def event_for(self, user_id, message_id):
        # type: (str, str) -> Optional[Dict[str, str]]
        return self.events_by_user_message.get((user_id, message_id))

    def group_member(self, group_id, user_id):
        # type: (str, str) -> Optional[Dict[str, str]]
        return self.group_members_by_group_user.get((group_id, user_id))

    def user_business_history(self, user_id, business_id):
        # type: (str, str) -> Optional[Dict[str, str]]
        return self.user_business_by_user_business.get((user_id, business_id))


def load():
    # type: () -> Dataset
    return Dataset()
