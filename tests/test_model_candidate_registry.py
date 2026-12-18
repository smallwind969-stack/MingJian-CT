import sqlite3
import json
import sys

import pytest

from experiments.model_candidate_registry import evaluation_set_sha256, file_sha256, register_comparison
from experiments.froc_eval import Annotation
from experiments.paired_bootstrap_froc_gain import resumable_paired_bootstrap_gain
from experiments.paired_bootstrap_froc_gain import main as compare


def test_resume_matches_uninterrupted_even_with_empty_resamples():
    labels = [Annotation("positive", 0, 0, 0, 6)]
    scans = ["positive", "negative-1", "negative-2"]
    first = resumable_paired_bootstrap_gain(labels, [], [], scans, n_boot=4, seed=32)
    full = resumable_paired_bootstrap_gain(labels, [], [], scans, n_boot=13, seed=32)
    resumed = resumable_paired_bootstrap_gain(labels, [], [], scans, n_boot=13, seed=32,
                                              existing_samples=first["samples"])
    assert resumed["next_sample_index"] == full["next_sample_index"] > 13
    assert resumed["samples"] == full["samples"]
    with pytest.raises(ValueError):
        resumable_paired_bootstrap_gain([], [], [], scans, n_boot=4)


def test_candidate_registration_is_idempotent_and_checks_split(tmp_path):
    base, candidate = (tmp_path / s for s in ("a.pt", "b.pt"))
    base.write_bytes(b"baseline")
    candidate.write_bytes(b"candidate")
    db = tmp_path / "registry.sqlite"
    inputs = {"baseline_weights": file_sha256(base), "candidate_weights": file_sha256(candidate),
              "evaluation_set": evaluation_set_sha256({"private-test-id"})}
    for fixture in ("annotations", "baseline", "candidate", "evaluation_series", "evaluator", "bootstrap", "interval_method"):
        inputs[fixture] = "a" * 64
    summary = {"evaluation_inputs":inputs, "seed":1, "n_boot_accepted":1000,
               "series_count":1, "annotation_count":2, "gain_ci95":{
                   "cpm":{"lower":0.01,"upper":0.1},
                   "sensitivity_at_1.0_fp_per_scan":{"lower":0.0,"upper":0.2}}}
    split = tmp_path / "development.txt"
    split.write_text("private-train-id\n")
    def register(split_path):
        return register_comparison(db, summary, base, candidate, {"private-test-id"}, split_path)
    assert register(None)["decision"] == "missing_development_split"
    inputs["development_series"] = file_sha256(split)
    receipt = register(split)
    assert receipt["decision"] == "shadow_review" and register(split) == receipt
    split.write_text("private-test-id\n")
    with pytest.raises(ValueError, match="fingerprints"):
        register(split)
    inputs["development_series"] = file_sha256(split)
    assert register(split)["decision"] == "split_overlap"
    candidate.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="fingerprints"):
        register(split)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM model_comparisons").fetchone()[0] == 3
        assert "private-test-id" not in str(con.execute("SELECT * FROM model_comparisons").fetchall())


def test_cli_resume_detects_changed_checkpoint(tmp_path, monkeypatch):
    labels = tmp_path / "ann.csv"
    base, candidate = tmp_path / "base.csv", tmp_path / "candidate.csv"
    scans = tmp_path / "eval.txt"
    out = tmp_path / "results"
    labels.write_text("seriesuid,coordX,coordY,coordZ,diameter_mm\nscan,0,0,0,6\n")
    columns = "seriesuid,coordX,coordY,coordZ,probability\n"
    base.write_text(columns)
    candidate.write_text(columns + "scan,0,0,0,0.7\n")
    scans.write_text("scan\n")
    args = ["paired", "--annotations", str(labels), "--baseline-predictions", str(base),
            "--experimental-predictions", str(candidate), "--seriesuids", str(scans), "--out-dir", str(out)]
    monkeypatch.setattr(sys, "argv", args + ["--n-boot", "2"])
    compare()
    monkeypatch.setattr(sys, "argv", args + ["--n-boot", "4", "--resume"])
    compare()
    checkpoint = out / "paired_bootstrap_gain_summary.json"
    stored = json.loads(checkpoint.read_bytes())
    assert stored["n_boot_accepted"] == 4
    stored["samples"]["cpm"][0] = 0.2
    checkpoint.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        compare()
