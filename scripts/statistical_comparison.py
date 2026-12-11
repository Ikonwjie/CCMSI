import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range


DATASETS = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic")
BASELINES = ("calf", "timellm", "gpt4ts", "patchtst", "itransformer", "crossformer", "timesnet", "micn", "dlinear")


def compare(ccmsi_path, baseline_path, output, rank_input="full"):
    report = json.loads(Path(ccmsi_path).read_text())
    if report.get("status") != "aggregated_measured_runs" or set(report["seeds"]) != {42, 43, 44}:
        raise ValueError("Use a complete measured three-seed CCMSI summary, not reference or smoke data")
    values = {}
    for row in report["rows"]:
        if (row["task"] == "long_term" and row["seq_len"] == 96 and row["percent"] == 100
                and row["ablation"] == "none" and row["vocabulary"] == "native"
                and row["backbone"] == "gpt2" and row["backbone_initialization"] == "pretrained"
                and row["pred_len"] == "Avg(96,192,336,720)"):
            key = (row["dataset"], "CCMSI")
            if key in values:
                raise ValueError("Duplicate CCMSI dataset; provide only the main long-term experiment")
            values[key] = {metric.lower(): row["summary"][metric]["mean"] for metric in ("MSE", "MAE")}
    with Path(baseline_path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["profile"] == "public" and row["suite"] == "long_term" and int(row["seq_len"]) == 96
                    and int(row["percent"]) == 100 and row["model"] in BASELINES):
                if int(row["n_seeds"]) != 3:
                    raise ValueError("Baseline summaries require three seeds")
                key = (row["dataset"], row["model"])
                if key in values:
                    raise ValueError("Duplicate baseline dataset/model")
                values[key] = {metric: float(row[metric + "_mean"]) for metric in ("mse", "mae")}
    if rank_input == "table":
        values = {key: {metric: float(f"{mean:.3f}") for metric, mean in pair.items()}
                  for key, pair in values.items()}
    return rank_results(values, output, rank_input, "computed_from_supplied_three_seed_summaries",
                        [ccmsi_path, baseline_path])


def compare_reference(path, output, rank_input="table"):
    values = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Horizon"] != "Avg":
                continue
            model = row["Method"] if row["Method"] == "CCMSI" else row["Method"].lower().replace("-", "")
            key = (row["Dataset"], model)
            metric = row["Metric"].lower()
            pair = values.setdefault(key, {})
            if metric not in ("mse", "mae") or metric in pair:
                raise ValueError(f"Unexpected or duplicate metric {metric} for {key}")
            if rank_input == "table":
                pair[metric] = float(row["Summary_3Dec"].split("±")[0])
            else:
                pair[metric] = sum(float(row[f"Seed_{seed}"]) for seed in (42, 43, 44)) / 3
    return rank_results(values, output, rank_input, "computed_from_reference_csv", [path])


def rank_results(values, output, rank_input, status, inputs):
    models = ("CCMSI", *BASELINES)
    expected = {(dataset, model) for dataset in DATASETS for model in models}
    if set(values) != expected:
        raise ValueError(f"Require all seven datasets and ten methods: missing {expected - set(values)}, extra {set(values) - expected}")
    for key, pair in values.items():
        if set(pair) != {"mse", "mae"}:
            raise ValueError(f"Missing metric for {key}")
    critical_difference = float(studentized_range.ppf(0.95, len(models), np.inf) / np.sqrt(2)
                                * np.sqrt(len(models) * (len(models) + 1) / (6 * len(DATASETS))))
    metrics = {}
    for metric in ("mse", "mae"):
        errors = np.asarray([[values[dataset, model][metric] for model in models] for dataset in DATASETS])
        if not np.isfinite(errors).all():
            raise ValueError("Nonfinite errors")
        ranks = np.asarray([rankdata(row, method="average") for row in errors])
        average = ranks.mean(axis=0)
        statistic, probability = friedmanchisquare(*errors.T)
        metrics[metric] = {"errors": errors.tolist(), "dataset_ranks": ranks.tolist(),
            "average_ranks": dict(zip(models, average.tolist())), "friedman_chi2": float(statistic),
            "friedman_p": float(probability), "ccmsi_nemenyi_comparisons": {
                model: {"rank_difference": float(average[index] - average[0]),
                        "significant": bool(abs(average[index] - average[0]) > critical_difference)}
                for index, model in enumerate(models) if index}}
    rank_description = ("three-decimal four-horizon means as displayed in Table 1" if rank_input == "table"
                        else "unrounded three-seed means of paired four-horizon averages")
    result = {"status": status, "alpha": 0.05,
        "datasets": DATASETS, "models": models, "nemenyi_CD": critical_difference,
        "rank_input": rank_description,
        "inputs": [str(Path(path).resolve()) for path in inputs], "metrics": metrics}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Appendix E Friedman and Nemenyi statistics")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", help="published result/LongTerm.csv")
    source.add_argument("--ccmsi", help="long_term_four_horizon_mean.json from a rerun")
    parser.add_argument("--baselines", help="four_horizon_mean_std.csv from the baseline reruns")
    parser.add_argument("--rank-input", choices=("table", "full"), default="table",
                        help="rank three-decimal Table 1 means (default) or full-precision means")
    parser.add_argument("--output", default="results/statistical_comparison.json")
    args = parser.parse_args()
    if args.reference:
        if args.baselines:
            parser.error("--baselines is only used with --ccmsi")
        compare_reference(args.reference, args.output, args.rank_input)
    else:
        if not args.baselines:
            parser.error("--ccmsi requires --baselines")
        compare(args.ccmsi, args.baselines, args.output, args.rank_input)
