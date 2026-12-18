"""Exercise the generated comparison, including permutations and stale windows."""

import json

import pytest


def test_replay_compares_to_known_truth_for_every_rotation(tmp_path):
    from mingjian.recheck_demo import benchmark

    report = benchmark(tmp_path)
    assert report["baseline_reviews"] == 12
    assert report["automatic_links"] == 8
    assert report["wrong_automatic_links"] == 0
    assert report["unresolved_notes"] == 4
    assert report["new_candidates"] == 12
    assert report["reordered_inputs_checked"] == 12
    assert report["after_manual"] == {"confirmed": 1, "remaining": 3, "deferred": 1}
    assert report["reasons"] == {"same": 4, "member": 4, "split": 1, "merge": 2, "missing": 1}


def test_demo_startup_is_idempotent_and_honors_state(tmp_path):
    from mingjian.recheck_demo import open_example

    q = open_example(tmp_path)
    before = q.read()
    split = before.pending[0]
    q.act(before.version, split.number, "confirm", split.options[-1])
    again = open_example(tmp_path).read()
    assert len(again.pending) == 3
    assert len(again.history) == 1


def test_interactive_session(tmp_path, monkeypatch, capsys):
    from mingjian.recheck_demo import interactive, open_example

    commands = iter(["confirm 9 99", "confirm 9 3", "defer 12", "undo 9", "log", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    q = open_example(tmp_path)
    interactive(q)
    output = capsys.readouterr().out
    assert "没有共同定位点" in output and "暂缓" in output
    assert [e["action"] for e in q.read().history] == ["confirm", "defer", "undo"]


def test_cli_output_is_machine_readable_and_contains_no_ids(capsys):
    from mingjian.recheck_demo import main

    main([])
    result = json.loads(capsys.readouterr().out)
    assert result["baseline_reviews"] == result["automatic_links"] + result["unresolved_notes"]
    assert "nodule_id" not in str(result) and "candidate_key" not in str(result)
