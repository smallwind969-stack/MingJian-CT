"""Local, aggregate-only register of detector candidate evaluations."""
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3


def file_sha256(path):
    signature = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            signature.update(block)
    return signature.hexdigest()


def evaluation_set_sha256(seriesuids):
    canonical = json.dumps(sorted(set(seriesuids)), ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def register_comparison(db_path, summary, baseline_weights, candidate_weights, evaluation_ids, development_file):
    evaluation_ids = set(evaluation_ids)
    inputs = summary["evaluation_inputs"]
    required_hashes = {"annotations", "baseline", "candidate", "evaluation_series", "evaluation_set",
                       "evaluator", "bootstrap", "interval_method", "baseline_weights", "candidate_weights"}
    if (not isinstance(inputs, dict) or not required_hashes.issubset(inputs)
            or set(inputs) - required_hashes - {"development_series"}
            or any(not isinstance(v, str) or not re.fullmatch("[a-f0-9]{64}", v) for v in inputs.values())):
        raise ValueError("Missing or invalid evaluation fingerprints")
    if not evaluation_ids or summary["series_count"] != len(evaluation_ids):
        raise ValueError("Evaluation scan count differs from the comparison")
    bound = {"baseline_weights": file_sha256(baseline_weights), "candidate_weights": file_sha256(candidate_weights),
             "evaluation_set": evaluation_set_sha256(evaluation_ids)}
    development = set()
    if development_file:
        data = Path(development_file).read_bytes()
        bound["development_series"] = hashlib.sha256(data).hexdigest()
        development = {line.strip() for line in data.decode("utf-8-sig").splitlines() if line.strip()}
    if (any(inputs.get(k) != value for k, value in bound.items()) or
            ("development_series" in inputs) != bool(development_file)):
        raise ValueError("Registry weights or split differ from the evaluated input fingerprints")
    overlap = len(development.intersection(evaluation_ids))
    intervals = summary["gain_ci95"]
    if type(summary["n_boot_accepted"]) is not int or summary["n_boot_accepted"] < 1:
        raise ValueError("Invalid accepted sample count")
    for key in ("cpm", "sensitivity_at_1.0_fp_per_scan"):
        lower, upper = intervals[key]["lower"], intervals[key]["upper"]
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (lower, upper)) or not -1 <= lower <= upper <= 1:
            raise ValueError("Invalid confidence interval")
    if not development:
        decision = "missing_development_split"
    elif overlap:
        decision = "split_overlap"
    elif summary["n_boot_accepted"] < 1000:
        decision = "exploratory"
    elif intervals["cpm"]["lower"] > 0 and intervals["sensitivity_at_1.0_fp_per_scan"]["lower"] >= 0:
        decision = "shadow_review"
    else:
        decision = "hold"

    fields = ("n_boot_requested", "n_boot_accepted", "seed", "series_count", "annotation_count",
              "baseline_prediction_count", "experimental_prediction_count", "baseline_point",
              "experimental_point", "gain_point", "gain_ci95", "p_gain_positive", "evaluation_inputs")
    record = {k: summary[k] for k in fields if k in summary}
    record.update(policy="research-shadow-v1", decision=decision, overlap_count=overlap,
                  development_sha256=bound.get("development_series"),
                  baseline_weights_sha256=bound["baseline_weights"], candidate_weights_sha256=bound["candidate_weights"])
    content = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    receipt_id = hashlib.sha256(content.encode()).hexdigest()
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as con, con:
        con.execute("""CREATE TABLE IF NOT EXISTS model_comparisons (
            receipt_id TEXT PRIMARY KEY, recorded_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            decision TEXT NOT NULL, record_json TEXT NOT NULL)""")
        con.execute("""INSERT INTO model_comparisons(receipt_id,decision,record_json) VALUES(?,?,?)
                       ON CONFLICT(receipt_id) DO NOTHING""", (receipt_id, decision, content))
    return {"receipt_id": receipt_id, "decision": decision}
