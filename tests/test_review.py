"""Detector output and hand-authored review data have separate lifetimes."""
import pytest

from mingjian.ai_snapshot import clear_ai_snapshot, load_ai_snapshot, save_ai_snapshot
from mingjian.doctor_review import (
    ReviewRevisionConflict, assign_stable_ids, candidate_key, commit_review,
    load_review, merge_ai_with_review, save_review, snapshot_findings,
)


def anchor(x):
    return {"world_xyz_mm": [x, 0, 3], "box_size_mm": [4, 5]}


def annotated(x, label):
    return {"source": "model", "nodule_id": label, "candidate_key": candidate_key(anchor(x)),
            "physician_edited": True, "geometry_edited": True, "diameter_mm": 5,
            "world_xyz_mm": [x, 1, 3], "prob": .3}


def test_changed_representative_uses_unique_member_and_preserves_corrections():
    old = annotated(2, "A")
    new = dict(anchor(4), presence_members=[anchor(2), anchor(4)], score=.8)
    keyed = assign_stable_ids([new], [old])
    assert keyed[0]["stable_id"] == "A"
    snapshot = {"detection_revision": "next", "findings": snapshot_findings(keyed)}
    merged = merge_ai_with_review({"model_findings": [old]}, snapshot)
    result, = merged["model_findings"]
    assert result["world_xyz_mm"] == [2, 1, 3] and result["diameter_mm"] == 5
    assert result["prob"] == .8
    assert snapshot["findings"][0]["world_xyz_mm"] == [4, 0, 3]


def test_ambiguous_split_does_not_duplicate_a_review():
    old = annotated(2, "A")
    rows = [dict(anchor(i), presence_members=[anchor(2)]) for i in (2, 4)]
    keyed = assign_stable_ids(rows, [old])
    assert all(row["ambiguous_match"] for row in keyed)
    merged = merge_ai_with_review(
        {"model_findings": [old]}, {"detection_revision": "next", "findings": snapshot_findings(keyed)}
    )
    assert all("diameter_mm" not in row for row in merged["model_findings"])
    orphan, = merged["unmatched_physician_reviews"]
    assert orphan["diameter_mm"] == 5 and orphan["prob"] is None


def test_ambiguous_merge_does_not_choose_a_review_by_position_in_list():
    prior = [annotated(3, "A"), annotated(5, "B")]
    joined = dict(anchor(3), presence_members=[anchor(3), anchor(5)])
    keyed = assign_stable_ids([joined], prior)
    merged = merge_ai_with_review(
        {"model_findings": prior}, {"detection_revision": "next", "findings": snapshot_findings(keyed)}
    )
    assert "diameter_mm" not in merged["model_findings"][0]
    assert [row["nodule_id"] for row in merged["unmatched_physician_reviews"]] == ["A", "B"]


def test_reused_display_id_does_not_transfer_diameter():
    prior = annotated(3, "A")
    snapshot = {"detection_revision": "next", "findings": [
        {"nodule_id": "A", "candidate_key": candidate_key(anchor(30))}
    ]}
    merged = merge_ai_with_review({"model_findings": [prior]}, snapshot)
    assert "diameter_mm" not in merged["model_findings"][0]
    assert merged["unmatched_physician_reviews"][0]["diameter_mm"] == 5


def test_model_clear_preserves_review_and_stale_write_is_rejected(tmp_path):
    study = "generated-study"
    mark = annotated(4, "A")
    findings = snapshot_findings(assign_stable_ids([anchor(4)]))
    save_ai_snapshot(tmp_path, study, "first", findings)
    assert load_ai_snapshot(tmp_path, study)["detection_revision"] == "first"
    saved = save_review(tmp_path, study, findings=[mark], expected_review_revision=0)
    assert saved["revision"] == 1
    # A retry carrying the same content is idempotent, even with a stale version.
    assert save_review(tmp_path, study, findings=[mark], expected_review_revision=0) == saved
    with pytest.raises(ReviewRevisionConflict):
        save_review(tmp_path, study, findings=[dict(mark, diameter_mm=7)], expected_review_revision=0)
    with pytest.raises(ReviewRevisionConflict):
        commit_review(tmp_path, study, findings=[mark], snapshot_is_current=lambda: False)
    clear_ai_snapshot(tmp_path, study)
    assert load_review(tmp_path, study) == saved
    assert load_review(tmp_path, "separate-study")["revision"] == 0
    clean = merge_ai_with_review(saved, load_ai_snapshot(tmp_path, study))
    row, = clean["model_findings"]
    assert row["prob"] is None and row["diameter_mm"] == 5
