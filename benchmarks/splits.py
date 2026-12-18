"""Build and time DPosterior with five autocovariance workspaces. See splits.md."""
import argparse
import csv
import io
import os
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess

MODES = {"original": None, "single": "SingleSplits", "real": "RealSplits",
         "paired": "OrderedPairs", "unordered": "UnorderedPairs"}
HOST = "win" if os.name == "nt" else "linux"
BUILD = Path("build/splits") / HOST


def executable(mode):
    return BUILD / (mode + (".exe" if HOST == "win" else ""))


def build(compiler, source):
    print(subprocess.check_output([compiler, "--version"], text=True).splitlines()[0])
    BUILD.mkdir(parents=True, exist_ok=True)
    flags = ["-O3", "-release", "-enable-inlining", "-mcpu=native", "-boundscheck=on",
             "-preview=dip1000", "-Isource", "-d-version=SplitStudy",
             "benchmarks/downstream.d", source / "diagnostics.d"]
    for mode, version in MODES.items():
        files = ([f"-d-version={version}", "benchmarks/split_workspace.d", "source/dfft.d"]
                 if version else [source / "internal/spectrum.d"])
        subprocess.run([compiler, *flags, *files, f"-of={executable(mode)}"], check=True)


def measure():
    rows = []
    modes = list(MODES)
    for run in range(len(modes)):
        # Each implementation occupies each launch position once.
        for mode in modes[run:] + modes[:run]:
            output = subprocess.check_output([executable(mode)], text=True)
            batch = list(csv.DictReader(io.StringIO(output)))
            if len(batch) != 30 or any(r["backend"] != mode for r in batch):
                raise ValueError(f"Unexpected output from {mode}")
            rows.extend({"run": str(run + 1), **r} for r in batch)
    return rows


def summarize(rows):
    cases = {}
    for r in rows:
        key = r["n"], r["signal"], r["metric"], r["run"]
        case = cases.setdefault(key, {})
        if r["backend"] in case:
            raise ValueError(f"Duplicate row for {key}")
        elapsed = float(r["median_us"])
        if not (isfinite(elapsed) and elapsed > 0 and 0 <= float(r["relative_error"]) < 1e-11):
            raise ValueError(f"Invalid timing or diagnostic for {key}")
        case[r["backend"]] = elapsed
    expected = {(n, signal, metric, str(run)) for n in ("2049", "8192")
                for signal in ("noise", "ar99", "trend")
                for metric in ("bulk", "tail", "quantile", "mean", "mcse")
                for run in range(1, 6)}
    if cases.keys() != expected or any(set(c) != MODES.keys() for c in cases.values()):
        raise ValueError("Incomplete comparison")
    print("Maximum relative error", max(float(r["relative_error"]) for r in rows))
    print("Percent change in elapsed time (median of within-run ratios)")
    print("n signal single/original real/original paired/single unordered/paired unordered/original unordered/real")
    for n in ("2049", "8192"):
        for signal in ("noise", "ar99", "trend"):
            group = [v for k, v in cases.items() if k[:2] == (n, signal)]
            def change(a, b):
                return f"{100 * (median(c[a] / c[b] for c in group) - 1):+.1f}"
            print(n, signal, change("single", "original"), change("real", "original"),
                  change("paired", "single"), change("unordered", "paired"),
                  change("unordered", "original"), change("unordered", "real"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--compiler", type=Path)
    action.add_argument("--reuse", action="store_true", help="repeat timing with the existing binaries")
    action.add_argument("--read", type=Path, help="summarize an existing CSV instead of measuring")
    parser.add_argument("--source", type=Path, default=Path("../dposterior/source/posterior"))
    parser.add_argument("--output", type=Path, default=BUILD / "results.csv")
    args = parser.parse_args()
    if args.read:
        with args.read.open(newline="") as f:
            summarize(list(csv.DictReader(f)))
        return
    if args.compiler:
        if not args.compiler.is_absolute():
            parser.error("pass an absolute LDC executable path with --compiler")
        build(args.compiler, args.source)
    rows = measure()
    summarize(rows)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
