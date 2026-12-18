"""Rebuild paired FFT timing tables from the published CSVs or three raw runs."""
import argparse
import csv
import sys
from math import isfinite
from pathlib import Path
from statistics import median

RUNS = ("run1_ns", "run2_ns", "run3_ns")
API = [
    ("Current destination / v0.2.0 general", "into", "general"),
    ("Current destination / v0.2.0 specialized", "into", "power"),
    ("Status / throwing destination", "checked", "into"),
    ("Caller tables / GC plan", "tables", "into"),
    ("RC plan / GC plan", "rcPlan", "into"),
    ("Current one-off / v0.2.0 one-off", "oneOff", "oldOneOff"),
    ("One-off / prepared GC result", "oneOff", "gcResult"),
    ("Prepared GC result / reused destination", "gcResult", "into"),
    ("Prepared RC result / prepared GC result", "rcResult", "gcResult"),
]
COPY = [
    ("One-off forward", "forward", "oldForward"),
    ("Prepared forward", "prepared", "oldPrepared"),
    ("One-off inverse", "inverse", "oldInverse"),
]


def read_rows(path):
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = row["precision"], row.get("kind"), int(row["n"]), row["path"]
            if key in rows:
                raise ValueError(f"{path}: duplicate {key}")
            rows[key] = row
    return rows


def combine(paths):
    runs = [read_rows(path) for path in paths]
    if any(run.keys() != runs[0].keys() for run in runs):
        raise ValueError(f"Different cases in {paths}")
    for key, row in runs[0].items():
        group = [run[key] for run in runs]
        for field in ("reps", "checksum"):
            if len({r[field] for r in group}) != 1:
                raise ValueError(f"Inconsistent {field} for {key}")
        row.update(zip(RUNS, (r["median_ns"] for r in group)))
        row["gc_bytes"] = median(int(r["gc_bytes"]) for r in group)
        for field, reduce in (("median_ns", median), ("min_ns", min), ("max_ns", max)):
            row[field] = reduce(float(r[field]) for r in group)
    return runs[0]


def timings(rows, api):
    lengths = (8, 64, 256, 1000, 1009, 1024, 4096, 16384)
    if not api:
        lengths += (960, 1200)
    paths = {p for _, a, b in (API if api else COPY) for p in (a, b)}
    if not api:
        paths.add("v020Forward")
    expected = {(t, kind, n, p) for t in ("float", "double")
                for kind in (("real", "complex") if api else (None,))
                for n in lengths for p in paths if p != "power" or n & (n - 1) == 0}
    if rows.keys() != expected:
        raise ValueError(f"Unexpected or missing cases: {expected ^ rows.keys()}")
    cases = {}
    for (t, kind, n, path), row in rows.items():
        times = [float(row[field]) for field in RUNS]
        if not all(isfinite(x) and x > 0 for x in times) or median(times) != float(row["median_ns"]):
            raise ValueError(f"Invalid timings for {t} {kind} {n} {path}")
        cases.setdefault((t, kind, n), {})[path] = times
    return cases


def change(cases, a, b, group):
    # Pair within each process before pooling equally weighted cases.
    ratios = []
    for (t, _, n), paths in cases.items():
        if b not in paths or not group(t, n):
            continue
        ratios.append(median(x / y for x, y in zip(paths[a], paths[b])))
    value = 100 * (median(ratios) - 1)
    return "0.0" if abs(value) < 0.05 else f"{value:+.1f}".replace("-", "−")


def table(data, api):
    if api:
        print("| First path relative to second | 8 | 64 | 256 | 1000–16384 |")
    else:
        print("| Dynamic result | Windows 1000 | Ubuntu 1000 | Windows median | Ubuntu median |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for label, a, b in (API if api else COPY):
        if api:
            cells = [" / ".join(change(d, a, b, lambda t, n: lo <= n <= hi) for d in data)
                     for lo, hi in ((8, 8), (64, 64), (256, 256), (1000, 16384))]
        else:
            cells = [change(d, a, b, group) + "%"
                     for group in (lambda t, n: t == "double" and n == 1000, lambda t, n: True)
                     for d in data]
        print("|", label, "|", " | ".join(cells), "|")


def main():
    # Keep Markdown minus signs and ranges intact when redirecting on Windows.
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("api", "complex-copy"))
    parser.add_argument("--runs", type=Path, help="directory with three runs per platform")
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results",
                        help="read combined CSVs here, or write them here with --runs")
    args = parser.parse_args()
    api = args.study == "api"
    prefix = "" if api else "copy-"
    results = {}
    for platform in ("win", "linux"):
        path = args.results / f"{args.study}-{platform}.csv"
        if args.runs:
            results[path] = combine([args.runs / f"{prefix}{platform}-{i}.csv" for i in range(1, 4)])
        else:
            results[path] = read_rows(path)
    data = [timings(rows, api) for rows in results.values()]
    if args.runs:
        args.results.mkdir(parents=True, exist_ok=True)
        for path, rows in results.items():
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=next(iter(rows.values())).keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows.values())
    table(data, api)


if __name__ == "__main__":
    main()
