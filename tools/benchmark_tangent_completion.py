#!/usr/bin/env python3
"""Compare matching Release builds using legacy line search only.

Keep baseline benchmark executables before rebuilding. Kyon harnesses must
both include the optional-timing switch; do not compare its old always-timed
wrapper against the updated wall-time harness. Run with no concurrent builds.
Raw reports, trajectories, iteration CSVs, and logs remain in --output.
No machine-dependent assertion is added to CTest.
"""
import argparse
from collections import defaultdict
import csv
import math
import statistics
import json
import os
from pathlib import Path
import platform
import subprocess
import time


def summarize(output):
    """Keep repeat-level uncertainty separate from correlated solve samples."""
    series = defaultdict(lambda: defaultdict(list))
    setups = defaultdict(lambda: defaultdict(list))
    rounds = defaultdict(dict)
    quality = defaultdict(float)

    def delta(a, b):
        return abs(a - b) / (1 + abs(a))

    def compare_csv(key, baseline, updated, columns=None):
        with baseline.open(newline="") as left, updated.open(newline="") as right:
            a, b = list(csv.reader(left)), list(csv.reader(right))
        if len(a) != len(b) or a[0] != b[0]:
            raise ValueError(f"trajectory/iteration layout changed: {baseline}")
        for x, y in zip(a[1:], b[1:]):
            if len(x) != len(y):
                raise ValueError(f"CSV row layout changed: {baseline}")
            for v, w in zip(x[:columns], y[:columns]):
                try:
                    av, bv = float(v), float(w)
                except ValueError:
                    if v != w:
                        raise ValueError(f"CSV label changed: {v!r} != {w!r}")
                    continue
                if not (math.isfinite(av) and math.isfinite(bv)):
                    raise ValueError(f"nonfinite CSV value: {baseline}")
                quality[key] = max(quality[key], delta(av, bv))

    def record(key, directory, baseline, updated, samples):
        for label, report in (("baseline", baseline), ("updated", updated)):
            values = samples(report)
            series[key][label].extend(values)
            setups[key][label].append(report["setup_ms"])
            rounds[key].setdefault(directory.name, {})[label] = statistics.median(values)

    for directory in sorted(output.glob("round*")):
        left = json.loads((directory / "baseline/spot.json").read_text())
        right = json.loads((directory / "updated/spot.json").read_text())
        if len(left["cases"]) != len(right["cases"]):
            raise ValueError("Spot configuration count changed")
        for a, b in zip(left["cases"], right["cases"]):
            fields = ("formulation", "nodes", "threads")
            if any(a[f] != b[f] for f in fields):
                raise ValueError("Spot configuration order changed")
            key = f"spot_{a['formulation']}_N{a['nodes']}_T{a['threads']}"
            record(key, directory, a, b, lambda r: r["solve_samples_ms"])
            for x, y in zip(a["quality_samples"], b["quality_samples"]):
                for field, value in x.items():
                    if isinstance(value, (int, float)):
                        quality[key] = max(quality[key], delta(value, y[field]))
            compare_csv(key, Path(a["trajectory_csv"]), Path(b["trajectory_csv"]))
        for path in sorted((directory / "baseline").glob("kyon*.json")):
            a = json.loads(path.read_text())
            b = json.loads((directory / "updated" / path.name).read_text())
            key = path.stem
            record(key, directory, a, b, lambda r: [s["solve_ms"] for s in r["samples"]])
            for x, y in zip(a["samples"], b["samples"]):
                for field in ("iterations", "target_error", "objective", "foot_drift",
                              "dynamics_gap", "min_sdf_clearance", "min_self_clearance"):
                    quality[key] = max(quality[key], delta(x[field], y[field]))
            compare_csv(key, directory / "baseline" / f"{key}.csv",
                        directory / "updated" / f"{key}.csv")
            for index in range(len(a["samples"])):
                name = f"{key}_iterations_{index}.csv"
                # Exclude elapsed/phase timings, preserving accepted-trial data.
                compare_csv(key, directory / "baseline" / name,
                            directory / "updated" / name, 9)

    result = []
    for key, pair in sorted(series.items()):
        row = dict(workload=key, quality_max_scaled_delta=quality[key], rounds=rounds[key])
        for label, values in pair.items():
            row[label] = dict(median_ms=statistics.median(values), min_ms=min(values),
                              max_ms=max(values), stdev_ms=statistics.pstdev(values),
                              samples=len(values), setup_median_ms=statistics.median(setups[key][label]))
        row["median_ratio"] = row["updated"]["median_ms"] / row["baseline"]["median_ms"]
        ratios = [math.log(v["updated"] / v["baseline"]) for v in rounds[key].values()]
        if len(ratios) == 3:
            # Student-t, two degrees of freedom; rounds are the replicates.
            center = statistics.mean(ratios)
            half = 4.3026527299 * statistics.stdev(ratios) / math.sqrt(3)
            row["paired_round_ratio_95pct_interval"] = [math.exp(center - half), math.exp(center + half)]
        result.append(row)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--updated", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("HORIZON_BENCH_INSTRUMENT", None)
    metadata = dict(platform=platform.platform(), cpu=platform.processor(),
                    rounds=args.rounds, samples=args.samples, warmups=1,
                    globalization="legacy", profiling=False,
                    collision_timing=False, runs=[])
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for round_index in range(args.rounds):
        # Alternate build order to make drift visible in retained raw samples.
        builds = [("baseline", args.baseline), ("updated", args.updated)]
        if round_index % 2:
            builds.reverse()
        for label, directory in builds:
            directory = directory.resolve()
            dest = output / f"round{round_index}" / label
            dest.mkdir(parents=True, exist_ok=True)
            workloads = [("spot", [str(directory / "profileSpotIlqr"),
                "--nodes", "16,32", "--threads", "0,2", "--samples", str(args.samples),
                "--warmup", "1", "--output", str(dest / "spot.json")])]
            for collision in (0, 1):
                for threads in (0, 2):
                    name = f"kyon_C{collision}_T{threads}"
                    workloads.append((name, [str(directory / "benchmarkKyonTrajectory"),
                        "--urdf", str(root / "horizon/cpp/tests/data/kyon_full_spheres.urdf"),
                        "--collision-policy", str(root / "horizon/cpp/tests/data/kyon_full_disabled_collisions.json"),
                        "--nodes", "30", "--collision", str(collision),
                        "--threads", str(threads), "--samples", str(args.samples),
                        "--warmup", "1", "--iterations", "40", "--output", str(dest / name)]))
            for name, command in workloads:
                print(f"round={round_index} build={label} workload={name}", flush=True)
                start = time.monotonic()
                with (dest / (name + ".log")).open("w") as log:
                    result = subprocess.run(command, cwd=root, env=env,
                                            stdout=log, stderr=subprocess.STDOUT)
                metadata["runs"].append(dict(round=round_index, build=label,
                    workload=name, command=command, exit_code=result.returncode,
                    elapsed_s=time.monotonic() - start))
                (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
                if result.returncode:
                    raise RuntimeError(f"{name} failed: see {dest / (name + '.log')}")
            for binary, pattern in [("testIlqrFunctions", "*DISABLED_Profile*"),
                                    ("testManagedIlqr", "*DISABLED_Profile*")]:
                if (directory / binary).is_file():
                    with (dest / (binary + "_kernels.log")).open("w") as log:
                        subprocess.run([str(directory / binary), "--gtest_also_run_disabled_tests",
                                        "--gtest_filter=" + pattern], cwd=root, env=env,
                                       stdout=log, stderr=subprocess.STDOUT, check=True)
    summarize(output)
    print(f"Raw results: {output}", flush=True)


if __name__ == "__main__":
    main()
