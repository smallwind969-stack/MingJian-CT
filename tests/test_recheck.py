"""Synthetic studies only. No external data or services."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from mingjian.ai_snapshot import clear_ai_snapshot, load_ai_snapshot, save_ai_snapshot
from mingjian.doctor_review import (
    ReviewRevisionConflict,
    assign_stable_ids,
    candidate_key,
    load_review,
    save_review,
    snapshot_findings,
)


def anchor(x):
    return dict(world_xyz_mm=[x, 1, 3], box_size_mm=[4, 5], score=0.6)


def mark(x, number):
    return dict(
        source="model",
        nodule_id=f"R{number}",
        candidate_key=candidate_key(anchor(x)),
        world_xyz_mm=[x, 2, 3],
        physician_edited=True,
        geometry_edited=True,
        diameter_mm=number + 2,
    )


@pytest.fixture
def task(tmp_path):
    from mingjian.recheck import Queue

    old = [mark(x, i) for i, x in enumerate([1, 3, 5, 7, 9], 1)]
    notes = save_review(tmp_path, "sandbox", findings=old)
    new = [
        dict(anchor(2), presence_members=[anchor(1)]),
        dict(anchor(4), presence_members=[anchor(3)]),
        dict(anchor(6), presence_members=[anchor(3)]),
        dict(anchor(8), presence_members=[anchor(5), anchor(7)]),
        anchor(11),
    ]
    rows = snapshot_findings(assign_stable_ids(new, notes["model_findings"]))
    save_ai_snapshot(tmp_path, "sandbox", "second", rows)
    return Queue(tmp_path, "sandbox")


def test_snapshot_retains_all_anchor_keys_to_explain_a_split():
    old = mark(1, 1)
    split = [dict(anchor(x), presence_members=[anchor(1)]) for x in (2, 3)]
    rows = snapshot_findings(assign_stable_ids(split, [old]))
    assert all(old["candidate_key"] in r.get("member_candidate_keys", []) for r in rows)


def test_only_unique_pairs_leave_the_queue(task):
    board = task.read()
    assert [x.reason for x in board.items] == ["member", "split", "merge", "merge", "missing"]
    assert [x.number for x in board.pending] == [2, 3, 4, 5]
    assert [x.options for x in board.pending] == [(2, 3), (4,), (4,), ()]
    assert board.items[0].target == 1
    assert board.merged()["model_findings"][0]["diameter_mm"] == 3
    assert len(board.merged()["unmatched_physician_reviews"]) == 4


def test_decisions_reload_undo_preserve_both_sources(task, tmp_path):
    before = load_review(tmp_path, "sandbox"), load_ai_snapshot(tmp_path, "sandbox")
    board = task.read()
    with pytest.raises(ValueError):
        task.act(board.version, 2, "confirm", 5)
    task.act(board.version, 2, "defer")
    reopened = type(task)(tmp_path, "sandbox")
    deferred = reopened.read()
    assert deferred.items[1].state == "deferred" and len(deferred.pending) == 4
    reopened.act(deferred.version, 2, "confirm", 3)
    confirmed = task.read()
    assert len(confirmed.pending) == 3
    merged = confirmed.merged()
    assert merged["model_findings"][2]["diameter_mm"] == 4
    assert merged["model_findings"][2]["world_xyz_mm"] == [3, 2, 3]
    assert len(merged["unmatched_physician_reviews"]) == 3
    task.act(confirmed.version, 2, "undo")
    assert task.read().items[1].state == "pending"
    assert [a["action"] for a in task.read().history] == ["defer", "confirm", "undo"]
    assert before == (load_review(tmp_path, "sandbox"), load_ai_snapshot(tmp_path, "sandbox"))


def test_merge_rejects_double_claim_even_with_new_version(task):
    task.act(task.read().version, 3, "confirm", 4)
    board = task.read()
    with pytest.raises(ValueError):
        task.act(board.version, 4, "confirm", 4)
    assert task.read().version == board.version
    assert task.read().items[3].state == "pending"


@pytest.mark.parametrize("change", ["revision", "same_id_changed_content", "clear", "review"])
def test_previous_decisions_do_not_leak_across_input_versions(task, tmp_path, change):
    task.act(task.read().version, 2, "confirm", 2)
    old = task.read().version
    rows = load_ai_snapshot(tmp_path, "sandbox")["findings"]
    if change == "clear":
        clear_ai_snapshot(tmp_path, "sandbox")
    elif change == "review":
        save_review(tmp_path, "sandbox", findings=[mark(1, 1)])
    elif change == "revision":
        save_ai_snapshot(tmp_path, "sandbox", "third", rows)
    else:
        save_ai_snapshot(tmp_path, "sandbox", "second", rows[::-1])
    with pytest.raises(ReviewRevisionConflict):
        task.act(old, 3, "defer")
    assert not task.read().history


def test_two_sessions_commit_exactly_one_decision(task):
    barrier = Barrier(2)
    version = task.read().version

    def decide(index):
        barrier.wait(5)
        try:
            task.act(version, index, "confirm", 4)
            return True
        except ReviewRevisionConflict:
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(decide, [3, 4])) == 1
    assert len(task.read().history) == 1


def test_deletion_and_ambiguous_coordinates_fail_closed(tmp_path):
    from mingjian.recheck import Queue

    old = [mark(1, 1), mark(1, 2), mark(3, 3), mark(4, 4)]
    old[2].pop("candidate_key")
    save_review(tmp_path, "x", findings=old, deleted_nodule_ids=["R4"])
    save_ai_snapshot(
        tmp_path, "x", "next", snapshot_findings(assign_stable_ids([anchor(1), anchor(4)]))
    )
    board = Queue(tmp_path, "x").read()
    assert len(board.items) == len(board.pending) == 3
    assert len(board.merged()["unmatched_physician_reviews"]) == 3
    assert board.items[2].options == ()
    assert not any(r.get("diameter_mm") for r in board.merged()["model_findings"])


def test_snapshot_projection_compatible_with_prekeyed_rows():
    row = {"stable_id": "C1", "candidate_key": "legacy"}
    assert snapshot_findings([row])[0]["candidate_key"] == "legacy"


def test_missing_member_evidence_requires_confirmation(tmp_path):
    from mingjian.recheck import Queue

    note = mark(1, 1)
    save_review(tmp_path, "old", findings=[note])
    legacy = {"candidate_key": note["candidate_key"], "nodule_id": "C1"}
    save_ai_snapshot(tmp_path, "old", "second", [legacy])
    task = Queue(tmp_path, "old")
    initial = task.read()
    assert len(initial.pending) == 1
    assert initial.pending[0].reason == "ambiguous"
    assert not initial.merged()["model_findings"][0].get("diameter_mm")


def test_unrelated_study_cannot_reuse_a_version(task, tmp_path):
    from mingjian.recheck import Queue

    other = Queue(tmp_path, "other")
    with pytest.raises(ReviewRevisionConflict):
        other.act(task.read().version, 1, "defer")
    assert not other.read().history


def test_auto_match_can_be_withheld_without_mutating_model(task):
    state = task.act(task.read().version, 1, "defer")
    assert state.items[0].state == "deferred"
    assert len(state.merged()["unmatched_physician_reviews"]) == 5
    assert not state.merged()["model_findings"][0].get("diameter_mm")
    reset = task.act(state.version, 1, "undo")
    assert reset.items[0].state == "automatic"
