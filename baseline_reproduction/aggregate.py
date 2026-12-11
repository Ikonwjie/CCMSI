import argparse
from collections import defaultdict
import csv
import json
import statistics
from pathlib import Path


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(root):
    root = Path(root).resolve()
    rows = []
    protocols = defaultdict(set)
    for path in sorted(root.glob("*/results/**/result.json")):
        r = json.loads(path.read_text())
        if r.get("status") != "completed":
            continue
        protocols[(r.get("profile", "recorded"), r["model"])].add(r.get("protocol_version", "legacy_unspecified"))
        row = {k: r.get(k, "") for k in ("suite", "mode", "source_dataset", "model", "dataset", "seasonal_patterns", "seq_len", "pred_len", "percent", "seed", "case_id", "best_epoch", "epochs_completed")}
        row.update(r.get("metrics", {}))
        row["profile"] = r.get("profile", "recorded")
        row["test_noise_factor"] = r.get("test_noise_factor", 0.0)
        row["naive2_sha256"] = r.get("evaluation", {}).get("naive2_sha256", "")
        row["result_path"] = str(path)
        rows.append(row)
    if any(len(versions) != 1 for versions in protocols.values()):
        raise ValueError("Mixed baseline protocol versions; use a separate output directory for each protocol")
    root.mkdir(parents=True, exist_ok=True)
    prefix = ""
    write_csv(root / f"{prefix}summary.csv", rows)
    groups = defaultdict(list)
    for r in rows:
        if r["suite"] == "long_term":
            groups[(r["profile"], r["model"], r["dataset"], r["seed"])].append(r)
    means = []
    for (profile, model, dataset, seed), group in groups.items():
        if len(group) == 4 and {r["pred_len"] for r in group} == {96, 192, 336, 720}:
            means.append({"profile": profile, "model": model, "dataset": dataset, "seed": seed,
                          "mse": sum(r["mse"] for r in group) / 4,
                          "mae": sum(r["mae"] for r in group) / 4})
    write_csv(root / f"{prefix}long_term_four_horizon_mean.csv", means)
    write_csv(root / f"{prefix}m4_aggregate.csv", aggregate_m4(rows))
    repeated = defaultdict(list)
    for row in rows:
        key = tuple(row.get(k, "") for k in ("profile", "suite", "mode", "source_dataset", "model", "dataset", "seasonal_patterns", "seq_len", "pred_len", "percent", "test_noise_factor"))
        repeated[key].append(row)
    summaries = []
    for group in repeated.values():
        if len({row["seed"] for row in group}) != len(group):
            raise ValueError("Duplicate baseline result for a seed; use distinct output directories")
        row = {k: group[0].get(k, "") for k in ("profile", "suite", "mode", "source_dataset", "model", "dataset", "seasonal_patterns", "seq_len", "pred_len", "percent", "test_noise_factor")}
        row["n_seeds"] = len(group)
        if {record["seed"] for record in group} != {42, 43, 44}:
            raise ValueError("Publication summaries require complete seeds 42,43,44")
        for metric in ("mse", "mae", "smape", "mase", "owa"):
            if all(metric in x for x in group):
                values = [x[metric] for x in group]
                row[metric + "_mean"] = statistics.mean(values)
                row[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        summaries.append(row)
    write_csv(root / f"{prefix}summary_by_seed.csv", summaries)
    low_groups = defaultdict(list)
    for row in rows:
        if row["suite"] == "reduced_data":
            low_groups[(row["profile"], row["model"], row["dataset"], row["percent"], row["seed"])].append(row)
    low_means = []
    for (profile, model, dataset, percent, seed), group in low_groups.items():
        if len(group) == 4 and {r["pred_len"] for r in group} == {96,192,336,720}:
            low_means.append(dict(profile=profile,model=model,dataset=dataset,percent=percent,seed=seed,
                                  mse=statistics.mean(r["mse"] for r in group),
                                  mae=statistics.mean(r["mae"] for r in group)))
    write_csv(root / f"{prefix}reduced_data_four_horizon_mean.csv", low_means)
    write_csv(root / f"{prefix}four_horizon_mean_std.csv", paired_horizon_summary(rows))
    m4_groups = defaultdict(list)
    for row in aggregate_m4(rows):
        m4_groups[(row["profile"], row["model"], row["subset"])].append(row)
    m4_summaries = []
    for (profile, model, subset), group in m4_groups.items():
        if {row["seed"] for row in group} != {42,43,44}:
            raise ValueError("M4 summaries require complete seeds 42,43,44")
        summary = dict(profile=profile, model=model, subset=subset, n_seeds=len(group))
        for metric in ("smape", "mase", "owa"):
            values = [row[metric] for row in group]
            summary[metric + "_mean"] = statistics.mean(values)
            summary[metric + "_std"] = statistics.stdev(values) if len(values)>1 else None
        m4_summaries.append(summary)
    write_csv(root / f"{prefix}m4_mean_std.csv", m4_summaries)
    print(f"Summary: {len(rows)} completed cases, {len(means)} complete four-horizon groups; {root}")
    return rows


def paired_horizon_summary(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    fields = ("profile", "suite", "mode", "source_dataset", "model", "dataset", "seq_len", "percent")
    for row in rows:
        if row["suite"] not in {"long_term", "lookback", "reduced_data", "zero_shot_source"}:
            continue
        key = tuple(row.get(field, "") for field in fields)
        horizons = groups[key][row["seed"]]
        if row["pred_len"] in horizons:
            raise ValueError("Duplicate horizon in paired baseline summary")
        horizons[row["pred_len"]] = row
    output = []
    for key, seeds in groups.items():
        if any(set(horizons) != {96,192,336,720} for horizons in seeds.values()):
            continue
        if set(seeds) != {42,43,44}:
            raise ValueError("Four-horizon summaries require seeds 42,43,44")
        summary = dict(zip(fields, key))
        summary.update(pred_len="Avg(96,192,336,720)", n_seeds=len(seeds))
        for metric in ("mse", "mae"):
            values = [statistics.mean(row[metric] for row in horizons.values()) for horizons in seeds.values()]
            summary[metric + "_mean"] = statistics.mean(values)
            summary[metric + "_std"] = statistics.stdev(values) if len(values)>1 else None
            for seed, value in zip(seeds, values):
                summary[f"{metric}_seed_{seed}"] = value
        output.append(summary)
    return output


def aggregate_m4(rows):
    groups = defaultdict(dict)
    counts = dict(Yearly=23000, Quarterly=24000, Monthly=48000, Weekly=359, Daily=4227, Hourly=414)
    for row in rows:
        if row["dataset"] != "M4" or "owa" not in row:
            continue
        key = (row["profile"], row["model"], row["seed"])
        frequency = row["seasonal_patterns"]
        if frequency in groups[key]:
            raise ValueError(f"Duplicate M4 group: {key}, {frequency}")
        groups[key][frequency] = row
    output = []
    for (profile, model, seed), frequencies in groups.items():
        for name, members in {**{g: [g] for g in counts}, "Others": ["Weekly", "Daily", "Hourly"], "Average": list(counts)}.items():
            if not all(g in frequencies and frequencies[g]["n_series"] == counts[g] for g in members):
                continue
            if len({frequencies[g]["naive2_sha256"] for g in members}) != 1:
                raise ValueError("Cannot combine different M4 Naive2 references")
            total = sum(counts[g] for g in members)
            values = {k: sum(frequencies[g][k] * counts[g] for g in members) / total
                      for k in ("smape", "mase", "naive2_smape", "naive2_mase")}
            output.append(dict(profile=profile, model=model, seed=seed, subset=name, n_series=total,
                               **values, owa=0.5 * (values["smape"] / values["naive2_smape"] + values["mase"] / values["naive2_mase"])))
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = p.parse_args()
    aggregate(args.output_dir)
