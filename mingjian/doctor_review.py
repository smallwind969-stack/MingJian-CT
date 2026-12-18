"""Study-local review history and reconciliation with a detector snapshot.

Use an isolated directory and a synthetic study key for examples. This store
is plain SQLite/JSON and does not provide authentication or encryption.
"""
from collections import Counter
import hashlib
import json
import math
import os
import sqlite3
import tempfile
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime
from pathlib import Path


def case_context_dir(base_dir, patient_id, *, create=False):
    patient_id = str(patient_id)
    if (not patient_id or patient_id in {".", ".."} or len(patient_id) > 80
            or any(char in patient_id for char in ("/", "\\", ":", "\x00"))):
        raise ValueError("invalid patient ID for case context")
    root = (Path(base_dir) / "case_context").resolve()
    path = (root / patient_id).resolve()
    if path.parent != root:
        raise ValueError("case context escaped study directory")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _read_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def _write_json(path, data):
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def normalize_nodule(item, index=0):
    source = item.get("source") or "doctor"
    nodule_id = item.get("nodule_id") or item.get("id") or f"{source}_{index + 1:03d}"
    position = item.get("display_position")
    return {
        "nodule_id": str(nodule_id),
        "source": source,
        "doctor_confirmed": bool(item.get("doctor_confirmed", source == "doctor")),
        "physician_edited": bool(item.get("physician_edited", False)),
        "display_position": position if type(position) is int and position >= 0 and (
            source == "doctor" or retained_by_physician(item)) else None,
        "geometry_edited": item.get("geometry_edited"),
        "keep_in_main_list": source == "model" and item.get("keep_in_main_list") is True,
        "slice_idx": item.get("slice_idx", item.get("slice_index")),
        "x": item.get("x"),
        "y": item.get("y"),
        "bbox_3d": item.get("bbox_3d", {}),
        "area": item.get("area"),
        "diameter_mm": item.get("diameter_mm"),
        "prob": item.get("prob", item.get("detection_prob")),
        "score_kind": item.get("score_kind", "doctor_added_no_model_score" if source == "doctor"
                               else "candidate_detection_confidence"),
        "malignancy_prob": item.get("malignancy_prob"),
        "research_classification": item.get("research_classification"),
        "screen_tier": item.get("screen_tier"),
        "presence_score": item.get("presence_score"),
        "lesion_presence": item.get("lesion_presence"),
        "slice_boxes": item.get("slice_boxes"),
        "image_observation": item.get("image_observation"),
        "candidate_key": item.get("candidate_key"),
        "detector_candidate_id": item.get("detector_candidate_id"),
        "world_xyz_mm": item.get("world_xyz_mm"),
        "status": item.get("status", "confirmed" if source == "doctor" else "pending"),
        "doctor_assessment": item.get("doctor_assessment", ""),
        "imaging_features": item.get("imaging_features", {}),
        "created_by_user_id": item.get("created_by_user_id"),
        "updated_by_user_id": item.get("updated_by_user_id"),
        "watermarked_at": item.get("watermarked_at"),
    }


def _legacy_review(folder, patient_id):
    result = _read_json(folder / "doctor_review.json", {
        "patient_id": patient_id,
        "model_findings": [],
        "doctor_nodules": [],
        "clinical_context": {},
        "deleted_nodule_ids": [],
        "unmatched_physician_reviews": [],
    })
    result["revision"] = int(result.get("revision") or 0)
    result["patient_id"] = patient_id
    return result


def _latest(db, patient_id):
    row = db.execute("SELECT payload FROM review_versions ORDER BY revision DESC LIMIT 1").fetchone()
    if row is None:
        return None
    value = json.loads(row[0])
    value["patient_id"] = patient_id
    return value


def load_review(base_dir, patient_id):
    """Reads are side-effect free, including during a workflow's version guard."""
    folder = case_context_dir(base_dir, patient_id)
    database = folder / "doctor_reviews.sqlite3"
    if database.exists():
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            # A concurrent first writer may still be initializing a legacy case.
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='review_versions'").fetchone():
                review = _latest(db, patient_id)
                if review is not None:
                    return review
    return _legacy_review(folder, patient_id)


@contextmanager
def _write_transaction(base_dir, patient_id):
    folder = case_context_dir(base_dir, patient_id, create=True)
    with closing(sqlite3.connect(folder / "doctor_reviews.sqlite3", timeout=15)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS review_versions "
                   "(revision INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        if not db.execute("SELECT 1 FROM review_versions LIMIT 1").fetchone():
            legacy = _legacy_review(folder, patient_id)
            db.execute("INSERT INTO review_versions VALUES(?, ?)",
                       (legacy["revision"], json.dumps(legacy, ensure_ascii=False)))
        yield db


@contextmanager
def lock_review_versions(base_dir, study_ids):
    """Hold review writers for all compared studies while committing a decision."""
    with ExitStack() as stack:
        for study_id in sorted(set(study_ids)):
            stack.enter_context(_write_transaction(base_dir, study_id))
        yield


class ReviewRevisionConflict(Exception):
    def __init__(self, current_revision, message="复核已被修改，请重新载入最新版本。"):
        self.current_revision = current_revision
        super().__init__(message)


_ATTRIBUTION = ("created_by_user_id", "updated_by_user_id", "watermarked_at")


def _nodule_content(item):
    fields = {key: value for key, value in normalize_nodule(item).items() if key not in _ATTRIBUTION}
    # The legacy UI serializes an unavailable probability and unfilled measurement as "".
    for key in ("malignancy_prob", "diameter_mm"):
        if fields[key] == "":
            fields[key] = None
    size = fields["diameter_mm"]
    if isinstance(size, str):
        try:
            parsed = float(size)
        except ValueError:
            pass
        else:
            if math.isfinite(parsed):
                fields["diameter_mm"] = parsed
    return fields


def _normalized_marks(items, prior, source, actor, now):
    previous = {str(item.get("nodule_id")): item for item in prior}
    rows = []
    for index, item in enumerate(items):
        row = normalize_nodule({"source": source, **item}, index)
        old = previous.get(row["nodule_id"])
        if actor is not None:
            for key in _ATTRIBUTION:
                row[key] = (old or {}).get(key)
            changed = old is None or _nodule_content(row) != _nodule_content(old)
            if changed and (source == "doctor" or _physician_owned(row) or row["keep_in_main_list"]):
                row["created_by_user_id"] = row["created_by_user_id"] or actor
                row["updated_by_user_id"] = actor
                row["watermarked_at"] = now
        rows.append(row)
    return rows


def _review_content(value):
    content = {"clinical_context": value.get("clinical_context") or {},
               "deleted_nodule_ids": sorted(set(value.get("deleted_nodule_ids") or []))}
    for key in ("model_findings", "doctor_nodules", "unmatched_physician_reviews"):
        content[key] = [_nodule_content(item) for item in value.get(key) or []]
    return content


def save_review(base_dir, patient_id, findings=None, doctor_nodules=None, clinical_context=None,
                deleted_nodule_ids=None, unmatched_physician_reviews=None,
                actor_user_id=None, expected_review_revision=None):
    review, _prior = commit_review(base_dir, patient_id, findings, doctor_nodules, clinical_context,
                                   deleted_nodule_ids, unmatched_physician_reviews, actor_user_id,
                                   expected_review_revision)
    return review


def commit_review(base_dir, patient_id, findings=None, doctor_nodules=None, clinical_context=None,
                  deleted_nodule_ids=None, unmatched_physician_reviews=None,
                  actor_user_id=None, expected_review_revision=None, snapshot_is_current=None):
    """Return the committed result and actual predecessor for idempotent auditing."""
    path = case_context_dir(base_dir, patient_id, create=True) / "doctor_review.json"
    with _write_transaction(base_dir, patient_id) as db:
        prior = _latest(db, patient_id)
        if snapshot_is_current is not None and not snapshot_is_current():
            raise ReviewRevisionConflict(prior["revision"], "AI 结果已变化，请重新加载病例后保存。")
        if expected_review_revision is not None and expected_review_revision > prior["revision"]:
            raise ReviewRevisionConflict(prior["revision"])
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        context = {
            "patient_id": patient_id, "updated_at": now, "revision": prior["revision"] + 1,
            "model_findings": _normalized_marks(findings or [], prior.get("model_findings") or [],
                                                "model", actor_user_id, now),
            "doctor_nodules": _normalized_marks(doctor_nodules or [], prior.get("doctor_nodules") or [],
                                               "doctor", actor_user_id, now),
            "clinical_context": clinical_context or {},
            "deleted_nodule_ids": sorted({str(value) for value in deleted_nodule_ids or [] if value}),
            "unmatched_physician_reviews": [normalize_nodule(item, idx) for idx, item in
                                             enumerate(unmatched_physician_reviews or [])],
        }
        if (prior["revision"] or prior.get("updated_at")) and _review_content(context) == _review_content(prior):
            context = prior
        elif expected_review_revision is not None and prior["revision"] != expected_review_revision:
            raise ReviewRevisionConflict(prior["revision"])
        else:
            db.execute("INSERT INTO review_versions VALUES(?, ?)",
                       (context["revision"], json.dumps(context, ensure_ascii=False)))

        # Commit authoritative history first. Serialize the compatibility export
        # separately and always export the latest row, even after a lost response.
        db.commit()
        db.execute("BEGIN IMMEDIATE")
        latest = _latest(db, patient_id)
        if _read_json(path, None) != latest:
            _write_json(path, latest)
        return context, prior


_AI_OWNED_FIELDS = (
    "screen_tier", "presence_score", "lesion_presence", "slice_boxes",
    "prob", "malignancy_prob", "research_classification", "image_observation",
    "world_xyz_mm", "score_kind", "detector_candidate_id", "candidate_key",
)


def _physician_owned(item):
    return bool(item.get("doctor_confirmed") or item.get("physician_edited")
                or item.get("status") == "dismissed" or item.get("doctor_assessment")
                or item.get("diameter_mm"))


def retained_by_physician(item):
    return (item.get('keep_in_main_list') or _physician_owned(item)
            or item.get('status') in ('confirmed', 'benign', 'malignant'))


def has_confirmed_box(item):
    box = item.get('bbox_3d') or {}
    return bool(item.get('doctor_confirmed') and isinstance(box, dict)
                and all(type(box.get(k)) in (int, float) and math.isfinite(box[k])
                        for k in ('x1', 'y1', 'x2', 'y2', 'z1', 'z2'))
                and box['x2'] > box['x1'] and box['y2'] > box['y1'] and box['z2'] >= box['z1'])


def physician_edited_geometry(old, incoming):
    """Disambiguate older note-only edits from hand-adjusted CT boxes."""
    if old.get('geometry_edited') is not None:
        return bool(old['geometry_edited'])
    if not old.get('physician_edited'):
        return False
    box = old.get('bbox_3d') or {}
    if box and box == incoming.get('bbox_3d') and old.get('slice_idx') == incoming.get('slice_idx'):
        return False
    if box and box.get('z1') == box.get('z2') == old.get('slice_idx'):
        old_xy = [box.get(k) for k in ('x1','y1','x2','y2')]
        if any(s['slice_index'] == old['slice_idx'] and s['bbox_xyxy'] == old_xy
               for s in incoming.get('slice_boxes') or []):
            return False
    return True


def _without_ai_evidence(item):
    retained = dict(item)
    for key in _AI_OWNED_FIELDS:
        retained[key] = None
    return retained


def candidate_key(item):
    """Hash quantized centre and box size; compare only within a single study."""
    world = item.get("world_xyz_mm")
    if isinstance(world, (list, tuple)) and len(world) >= 3:
        location = [round(float(value) * 2) / 2 for value in world[:3]]
        coordinate_system = "world_mm"
    else:
        voxel = item.get("voxel_xyz") or [
            (item["bbox_xyxy"][0] + item["bbox_xyxy"][2]) / 2,
            (item["bbox_xyxy"][1] + item["bbox_xyxy"][3]) / 2,
            item.get("slice_index", 0),
        ]
        location = [round(float(value), 1) for value in voxel[:3]]
        coordinate_system = "voxel"
    size = [round(float(value), 1) for value in (item.get("box_size_mm") or [])[:2]]
    payload = json.dumps({"coordinate_system": coordinate_system, "location": location, "box_size_mm": size},
                         sort_keys=True, separators=(",", ":"))
    return f"{coordinate_system}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def assign_stable_ids(candidates, previous_findings=(), deleted_ids=()):
    """Keep a reviewed lesion's identity when the new representative slice changes."""
    previous = [f for f in previous_findings if f.get('candidate_key') and retained_by_physician(f)]
    prior_counts = Counter(f['candidate_key'] for f in previous)
    reviewed = {f['candidate_key']: f for f in previous if prior_counts[f['candidate_key']] == 1}
    deleted_ids = set(deleted_ids)
    keyed, counts = [], Counter()
    for candidate in candidates:
        key = candidate_key(candidate)
        members = {candidate_key(m) for m in candidate.get('presence_members', []) if m.get('box_size_mm')}
        members.add(key)
        counts.update(members)
        keyed.append({**candidate, 'stable_id':'C-' + key.rsplit(':', 1)[1][:12], 'candidate_key':key,
                      'member_candidate_keys':sorted(members), 'representative_key':key})
    for item in keyed:
        shared = [k for k in item['member_candidate_keys'] if k in prior_counts]
        matches = [k for k in shared if k in reviewed and counts[k] == 1]
        if shared and (len(shared) != 1 or len(matches) != 1):
            item['ambiguous_match'] = True
            continue
        if len(matches) == 1:
            old = reviewed[matches[0]]
            item.update(stable_id=old['nodule_id'], candidate_key=old['candidate_key'])
        elif not matches:
            tombstones = [k for k in item['member_candidate_keys'] if counts[k] == 1
                          and 'C-' + k.rsplit(':', 1)[1][:12] in deleted_ids]
            if len(tombstones) == 1:
                key = tombstones[0]
                item.update(candidate_key=key, stable_id='C-' + key.rsplit(':', 1)[1][:12])
    return keyed


def snapshot_findings(candidates):
    """Convert keyed candidates into the compact records expected by the merger."""
    return [
        {
            "source": "model",
            "nodule_id": row["stable_id"],
            "candidate_key": row["candidate_key"],
            "member_candidate_keys": sorted(set(row.get("member_candidate_keys") or [])),
            "representative_key": row.get("representative_key"),
            "ambiguous_match": bool(row.get("ambiguous_match")),
            "slice_idx": row.get("slice_index"),
            "world_xyz_mm": row.get("world_xyz_mm"),
            "slice_boxes": row.get("slice_boxes", []),
            "prob": row.get("score"),
            "score_kind": row.get("score_kind", "detection_confidence"),
            "doctor_confirmed": False,
        }
        for row in candidates
    ]


def merge_ai_with_review(review, snapshot):
    """Hydrate server AI evidence without replacing physician-owned review fields."""
    result = dict(review)
    deleted = set(map(str, review.get("deleted_nodule_ids") or []))
    prior_model = [item for item in review.get("model_findings") or []
                   if str(item.get("nodule_id")) not in deleted]
    unmatched_prior = [item for item in review.get("unmatched_physician_reviews") or []
                       if str(item.get("nodule_id")) not in deleted]
    prior = prior_model + unmatched_prior
    revision = snapshot.get("detection_revision")
    result["detection_revision"] = revision
    result["ai_cleared"] = bool(snapshot.get("cleared"))
    if not revision:
        result["model_findings"] = prior_model
        result["unmatched_physician_reviews"] = unmatched_prior
        if snapshot.get("cleared"):
            result["model_findings"] = [
                _without_ai_evidence(item) for item in prior_model if _physician_owned(item)
            ]
        return result

    incoming_rows = snapshot.get("findings") or []
    # A duplicated geometry key cannot establish a one-to-one correspondence.
    # Legacy unkeyed records are retained separately instead of trusting a row number.
    old_counts = Counter(row.get("candidate_key") for row in prior)
    new_counts = Counter(row.get("candidate_key") for row in incoming_rows)
    by_key = {row["candidate_key"]: row for row in prior
              if row.get("candidate_key") and old_counts[row["candidate_key"]] == 1}
    matched = set()
    merged = []
    for incoming in incoming_rows:
        if str(incoming.get("nodule_id")) in deleted:
            continue
        item = dict(incoming)
        key = item.get("candidate_key")
        old = by_key.get(key) if new_counts[key] == 1 and not item.get("ambiguous_match") else None
        if old is not None:
            matched.add(id(old))
            if old.get("keep_in_main_list"):
                item["keep_in_main_list"] = True
            if retained_by_physician(old) and old.get("display_position") is not None:
                item["display_position"] = old["display_position"]
            if _physician_owned(old):
                for key in ("doctor_confirmed", "physician_edited", "status",
                            "doctor_assessment", "diameter_mm", "imaging_features",
                            "created_by_user_id", "updated_by_user_id", "watermarked_at"):
                    if key in old:
                        item[key] = old[key]
                item['geometry_edited'] = physician_edited_geometry(old, incoming)
                if item['geometry_edited'] or has_confirmed_box(old):
                    for key in ("bbox_3d", "slice_idx", "x", "y"):
                        if key in old:
                            item[key] = old[key]
                        else:
                            item.pop(key, None)
                    for key in ('world_xyz_mm', 'slice_boxes'):
                        item[key] = old.get(key)
        merged.append(item)
    # Keep unlinked annotations out of the current detector results. Preserve
    # their matching key for a subsequent scan of this same study.
    result["unmatched_physician_reviews"] = [
        {**_without_ai_evidence(item), "candidate_key": item.get("candidate_key")}
        for item in prior if id(item) not in matched and _physician_owned(item)
    ]
    result["model_findings"] = merged
    return result
