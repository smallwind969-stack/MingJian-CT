"""Review the differences between one study's annotations and its new detector run.

SQLite records only the decisions. The model snapshot and original notes stay
intact. Consumers must request the derived view again when either input changes.
"""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json

from .ai_snapshot import load_ai_snapshot
from .doctor_review import (
    ReviewRevisionConflict,
    _latest,
    _write_transaction,
    merge_ai_with_review,
    retained_by_physician,
)


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass
class Item:
    number: int
    note: dict
    options: tuple[int, ...]
    reason: str
    state: str = "pending"
    target: int | None = None


def _compare(old, new):
    """Build an exact, bidirectional anchor graph. Numbers are scoped to one run."""
    by_key = defaultdict(list)
    for index, row in enumerate(new, 1):
        anchors = set(row.get("member_candidate_keys") or [])
        anchors.add(row.get("candidate_key"))
        for key in anchors:
            if isinstance(key, str) and key.startswith("world_mm:"):
                by_key[key].append(index)

    links = [tuple(by_key[note.get("candidate_key")]) for note in old]
    owners = defaultdict(set)
    for index, options in enumerate(links):
        for target in options:
            owners[target].add(index)

    items = []
    for i, (note, options) in enumerate(zip(old, links), 1):
        item = Item(i, note, options, "missing")
        if len(options) > 1:
            item.reason = "split"
        elif options:
            target = options[0]
            row = new[target - 1]
            if len(owners[target]) > 1:
                item.reason = "merge"
            elif (
                row.get("ambiguous_match")
                or not row.get("representative_key")
                or note["candidate_key"] not in (row.get("member_candidate_keys") or [])
            ):
                # Missing member provenance in old snapshots can hide a split.
                item.reason = "ambiguous"
            else:
                item.reason = (
                    "same" if row.get("representative_key") == note["candidate_key"] else "member"
                )
                item.state, item.target = "automatic", target
        items.append(item)
    return items


@dataclass
class Board:
    version: str
    items: list[Item]
    candidates: list[dict]
    history: list[dict]
    review: dict
    detection_revision: str | None

    @property
    def pending(self):
        return [item for item in self.items if item.target is None]

    def merged(self):
        """Project a read-only view, applying only explicitly resolved pairs.

        The existing single-study merger owns the field precedence rules. Pass
        a single pair at a time to prevent a second match by display number.
        Never replace the detector's identity or its probability with old data.
        """
        rows = [dict(row) for row in self.candidates]
        for item in self.items:
            if item.target is None:
                continue
            index = item.target - 1
            incoming = rows[index]
            key = incoming["candidate_key"]
            paired = dict(item.note, candidate_key=key)
            result = merge_ai_with_review(
                {"model_findings": [paired]},
                {
                    "findings": [dict(incoming, ambiguous_match=False)],
                    "detection_revision": self.detection_revision,
                },
            )
            (merged,) = result["model_findings"]
            merged["ambiguous_match"] = bool(incoming.get("ambiguous_match"))
            rows[index] = merged
        # Preserve the source coordinates of unresolved notes for the next
        # comparison but keep them outside the list of current detections.
        unmatched = [dict(item.note, prob=None) for item in self.pending]
        return dict(
            self.review,
            model_findings=rows,
            detection_revision=self.detection_revision,
            unmatched_physician_reviews=unmatched,
        )


class Queue:
    """Use the same per-study SQLite write lock as snapshot and review updates."""

    def __init__(self, base_dir, study):
        self.base_dir = base_dir
        self.study = study

    def _board(self, db):
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS reconciliation_events(
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                scope TEXT NOT NULL,
                item INTEGER NOT NULL,
                action TEXT NOT NULL CHECK(action IN ('confirm','defer','undo')),
                target INTEGER,
                previous_target INTEGER,
                created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """
        )
        db.execute("CREATE INDEX IF NOT EXISTS recheck_scope ON reconciliation_events(scope, seq)")
        review = _latest(db, self.study)
        snapshot = load_ai_snapshot(self.base_dir, self.study)
        revision = snapshot["detection_revision"]
        # Include the content, not only the detector's supplied revision label.
        scope = _digest(["recheck-v1", self.study, review, snapshot])
        deleted = set(map(str, review.get("deleted_nodule_ids") or []))
        old = [
            row
            for group in ("model_findings", "unmatched_physician_reviews")
            for row in review.get(group) or []
            if retained_by_physician(row) and str(row.get("nodule_id")) not in deleted
        ]
        new = [
            row
            for row in snapshot["findings"]
            if revision and str(row.get("nodule_id")) not in deleted
        ]
        items = _compare(old, new)
        cursor = db.execute(
            """
            SELECT seq,item,action,target,previous_target,created_utc
            FROM reconciliation_events WHERE scope=? ORDER BY seq
        """,
            (scope,),
        )
        names = [field[0] for field in cursor.description]
        history = [dict(zip(names, row)) for row in cursor]
        latest = {event["item"]: event for event in history}
        for item in items:
            event = latest.get(item.number)
            if event and event["action"] != "undo":
                item.target = event["target"]
                item.state = "confirmed" if item.target is not None else "deferred"
        version = _digest([scope, history[-1]["seq"] if history else 0])
        return scope, Board(version, items, new, history, review, revision)

    def read(self):
        with _write_transaction(self.base_dir, self.study) as db:
            return self._board(db)[1]

    def act(self, version, number, action, target=None):
        """Check both source revisions and the last action inside BEGIN IMMEDIATE."""
        with _write_transaction(self.base_dir, self.study) as db:
            scope, board = self._board(db)
            if board.version != version:
                raise ReviewRevisionConflict(
                    board.review["revision"], "检测、批注或处理记录已更新，请刷新后重试。"
                )
            if type(number) is not int or number < 1 or number > len(board.items):
                raise ValueError("批注不在当前任务内。")
            item = board.items[number - 1]
            if action == "confirm":
                if type(target) is not int or target not in item.options:
                    raise ValueError("该候选与原批注没有共同定位点。")
                if any(row.target == target for row in board.items):
                    raise ValueError("候选已关联其他批注或已确认。")
            elif action == "undo":
                if item.state not in ("confirmed", "deferred") or target is not None:
                    raise ValueError("没有可撤回的人工操作。")
            elif action != "defer" or target is not None or item.state == "deferred":
                raise ValueError("当前状态不支持此操作。")
            db.execute(
                """
                INSERT INTO reconciliation_events(scope,item,action,target,previous_target)
                VALUES(?,?,?,?,?)
            """,
                (scope, number, action, target, item.target),
            )
            return self._board(db)[1]
