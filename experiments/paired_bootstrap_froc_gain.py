import argparse
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.bootstrap_froc import percentile_interval
from experiments.model_candidate_registry import evaluation_set_sha256, file_sha256, register_comparison
from experiments.froc_eval import FP_RATES, evaluate_froc, read_annotations, read_predictions, read_seriesuids


def group_by_series(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row.seriesuid, []).append(row)
    return groups


def clone_annotation(annotation, seriesuid):
    return type(annotation)(seriesuid, annotation.x, annotation.y, annotation.z, annotation.diameter_mm)


def clone_prediction(prediction, seriesuid):
    return type(prediction)(seriesuid, prediction.x, prediction.y, prediction.z, prediction.probability)


def summarize(annotations, predictions, seriesuids):
    _points, sensitivities, cpm = evaluate_froc(annotations, predictions, seriesuids)
    values = {"cpm": cpm}
    for rate in FP_RATES:
        values[f"sensitivity_at_{rate}_fp_per_scan"] = sensitivities[rate]
    return values


def paired_resample(annotations, baseline_predictions, experimental_predictions, seriesuids, rng):
    ann_by_series = group_by_series(annotations)
    base_by_series = group_by_series(baseline_predictions)
    exp_by_series = group_by_series(experimental_predictions)
    sampled_annotations = []
    sampled_baseline = []
    sampled_experimental = []
    sampled_seriesuids = []
    for index in range(len(seriesuids)):
        source = rng.choice(seriesuids)
        sampled_id = f"{source}__boot{index}"
        sampled_seriesuids.append(sampled_id)
        sampled_annotations.extend(clone_annotation(item, sampled_id) for item in ann_by_series.get(source, []))
        sampled_baseline.extend(clone_prediction(item, sampled_id) for item in base_by_series.get(source, []))
        sampled_experimental.extend(clone_prediction(item, sampled_id) for item in exp_by_series.get(source, []))
    return sampled_annotations, sampled_baseline, sampled_experimental, sampled_seriesuids


def summarize_gain_samples(samples):
    ci95 = {}
    for key, values in samples.items():
        lower, upper = percentile_interval(values, alpha=0.05)
        ci95[key] = {"lower": lower, "upper": upper}
    p_gain_positive = {
        key: sum(1 for value in values if value > 0) / len(values) if values else None
        for key, values in samples.items()
    }
    return ci95, p_gain_positive


def one_paired_bootstrap_sample(annotations, baseline_predictions, experimental_predictions, seriesuids, seed, sample_index):
    rng = random.Random(f"{seed}:{sample_index}")
    sample_annotations, sample_baseline, sample_experimental, sample_seriesuids = paired_resample(
        annotations, baseline_predictions, experimental_predictions, seriesuids, rng
    )
    if not sample_annotations:
        return None
    baseline = summarize(sample_annotations, sample_baseline, sample_seriesuids)
    experimental = summarize(sample_annotations, sample_experimental, sample_seriesuids)
    return {key: experimental[key] - baseline[key] for key in baseline}


def resumable_paired_bootstrap_gain(
    annotations,
    baseline_predictions,
    experimental_predictions,
    seriesuids,
    n_boot=1000,
    seed=20260615,
    existing_samples=None,
):
    return _paired_gain(annotations, baseline_predictions, experimental_predictions, seriesuids,
                        n_boot, seed, existing_samples, verify_prefix=True)


def _paired_gain(annotations, baseline_predictions, experimental_predictions, seriesuids,
                 n_boot, seed, existing_samples, *, verify_prefix):
    cohort = set(seriesuids)
    if (len(cohort) != len(seriesuids) or any(not isinstance(uid, str) or not uid.strip() for uid in seriesuids)
            or any(r.seriesuid not in cohort for table in (annotations, baseline_predictions, experimental_predictions)
                   for r in table)):
        raise ValueError("Evaluation rows must belong to a unique, explicit scan cohort")
    positive = set(a.seriesuid for a in annotations).intersection(seriesuids)
    if type(n_boot) is not int or n_boot < 1 or not positive:
        raise ValueError("Bootstrap requires a positive replicate count and an annotated evaluation scan")
    for rows in (baseline_predictions, experimental_predictions):
        if any(not 0 <= r.probability <= 1 or not all(math.isfinite(x) for x in (r.x, r.y, r.z)) for r in rows):
            raise ValueError("Invalid prediction score or coordinates")
    if any(not all(math.isfinite(x) for x in (a.x,a.y,a.z,a.diameter_mm)) or a.diameter_mm <= 0 for a in annotations):
        raise ValueError("Invalid annotation coordinates or size")
    point_baseline = summarize(annotations, baseline_predictions, seriesuids)
    point_experimental = summarize(annotations, experimental_predictions, seriesuids)
    point_gain = {key: point_experimental[key] - point_baseline[key] for key in point_baseline}
    if existing_samples and (set(existing_samples) != set(point_gain) or
            len({len(values) for values in existing_samples.values()}) != 1):
        raise ValueError("Inconsistent bootstrap checkpoint")
    if existing_samples and any(type(v) not in (int, float) or not -1 <= v <= 1
                                for values in existing_samples.values() for v in values):
        raise ValueError("Invalid checkpoint sample")
    samples = {key: list((existing_samples or {}).get(key, []))[:n_boot] for key in point_gain}

    sample_index = 0
    skipped = 0
    # Rejected draws consume a seed index but do not appear in the saved samples.
    while skipped < len(samples["cpm"]):
        rng = random.Random(f"{seed}:{sample_index}")
        if any(rng.choice(seriesuids) in positive for _ in seriesuids):
            if verify_prefix:
                gain = one_paired_bootstrap_sample(annotations, baseline_predictions, experimental_predictions,
                                                   seriesuids, seed, sample_index)
                if any(samples[key][skipped] != gain[key] for key in gain):
                    raise ValueError("Bootstrap sample does not match the evaluation inputs and seed")
            skipped += 1
        sample_index += 1
    while len(next(iter(samples.values()))) < n_boot:
        gain = one_paired_bootstrap_sample(
            annotations, baseline_predictions, experimental_predictions, seriesuids, seed, sample_index
        )
        sample_index += 1
        if gain is None:
            continue
        for key in samples:
            samples[key].append(gain[key])

    ci95, p_gain_positive = summarize_gain_samples(samples)
    return {
        "n_boot_requested": n_boot,
        "next_sample_index": sample_index,
        "n_boot_accepted": len(next(iter(samples.values()))),
        "seed": seed,
        "series_count": len(seriesuids),
        "annotation_count": len(annotations),
        "baseline_prediction_count": len(baseline_predictions),
        "experimental_prediction_count": len(experimental_predictions),
        "baseline_point": point_baseline,
        "experimental_point": point_experimental,
        "gain_point": point_gain,
        "gain_ci95": ci95,
        "p_gain_positive": p_gain_positive,
        "samples": samples,
    }


def paired_bootstrap_gain(annotations, baseline_predictions, experimental_predictions, seriesuids, n_boot=1000, seed=20260615):
    return resumable_paired_bootstrap_gain(
        annotations, baseline_predictions, experimental_predictions, seriesuids, n_boot=n_boot, seed=seed
    )


def write_gain_csv(path, summary):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "gain", "ci95_lower", "ci95_upper", "p_gain_positive"])
        writer.writeheader()
        for metric, gain in summary["gain_point"].items():
            ci = summary["gain_ci95"][metric]
            writer.writerow({
                "metric": metric,
                "gain": gain,
                "ci95_lower": ci["lower"],
                "ci95_upper": ci["upper"],
                "p_gain_positive": summary["p_gain_positive"][metric],
            })


def checkpoint_digest(summary):
    payload = {key: summary[key] for key in ("seed", "evaluation_inputs", "samples", "n_boot_accepted")}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Paired series-bootstrap gain CI between two LUNA16 FROC prediction sets.")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--baseline-predictions", required=True)
    parser.add_argument("--experimental-predictions", required=True)
    parser.add_argument("--seriesuids", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260615)
    parser.add_argument("--resume", action="store_true", help="Continue from paired_bootstrap_gain_summary.json in out-dir.")
    parser.add_argument("--registry", type=Path, help="Register aggregate research results in a local SQLite file")
    parser.add_argument("--baseline-weights", type=Path)
    parser.add_argument("--candidate-weights", type=Path)
    parser.add_argument("--development-seriesuids", type=Path, help="Combined training, tuning and calibration series, one per line")
    args = parser.parse_args()
    if args.registry and not (args.baseline_weights and args.candidate_weights):
        parser.error("--registry needs --baseline-weights and --candidate-weights")
    def input_hashes():
        return {key: file_sha256(value) for key, value in {
            "annotations": args.annotations, "baseline": args.baseline_predictions,
            "candidate": args.experimental_predictions, "evaluation_series": args.seriesuids,
            "evaluator": Path(__file__).with_name("froc_eval.py"), "bootstrap": __file__,
            "interval_method": Path(__file__).with_name("bootstrap_froc.py"),
            "baseline_weights": args.baseline_weights, "candidate_weights": args.candidate_weights,
            "development_series": args.development_seriesuids,
        }.items() if value is not None}
    fingerprints = input_hashes()

    annotations = read_annotations(args.annotations)
    baseline_predictions = read_predictions(args.baseline_predictions)
    experimental_predictions = read_predictions(args.experimental_predictions)
    seriesuids = read_seriesuids(args.seriesuids, annotations, baseline_predictions + experimental_predictions)
    wanted = set(seriesuids)
    annotations = [item for item in annotations if item.seriesuid in wanted]
    baseline_predictions = [item for item in baseline_predictions if item.seriesuid in wanted]
    experimental_predictions = [item for item in experimental_predictions if item.seriesuid in wanted]

    out_dir = Path(args.out_dir)
    existing_samples = None
    verified = False
    fingerprints["evaluation_set"] = evaluation_set_sha256(wanted)
    checkpoint = out_dir / "paired_bootstrap_gain_summary.json"
    if args.resume and checkpoint.exists():
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        if previous.get("seed") == args.seed and previous.get("evaluation_inputs") == fingerprints:
            existing_samples = previous.get("samples")
            if "checkpoint_sha256" in previous:
                if (not existing_samples or previous["checkpoint_sha256"] != checkpoint_digest(previous)
                        or any(len(v) != previous["n_boot_accepted"] for v in existing_samples.values())):
                    raise ValueError("Bootstrap checkpoint checksum or accepted count mismatch")
                verified = True

    summary = _paired_gain(
        annotations,
        baseline_predictions,
        experimental_predictions,
        seriesuids,
        n_boot=args.n_boot,
        seed=args.seed,
        existing_samples=existing_samples,
        verify_prefix=not verified,
    )
    if {**input_hashes(), "evaluation_set": evaluation_set_sha256(wanted)} != fingerprints:
        raise ValueError("Evaluation inputs changed during comparison")
    summary["evaluation_inputs"] = fingerprints
    summary["checkpoint_sha256"] = checkpoint_digest(summary)
    if args.registry:
        summary["registry"] = register_comparison(args.registry, summary, args.baseline_weights,
            args.candidate_weights, wanted, args.development_seriesuids)
    out_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=out_dir, delete=False) as temp:
        json.dump(summary, temp, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temp.name, checkpoint)
    write_gain_csv(out_dir / "paired_bootstrap_gain_ci95.csv", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
