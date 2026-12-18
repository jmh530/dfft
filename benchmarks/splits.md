# DPosterior split-chain FFT comparison

[Windows](results/splits-win.csv) · [Ubuntu WSL](results/splits-linux.csv) · [Ubuntu repeat](results/splits-linux-repeat.csv) · [Driver](downstream.d) · [Workspaces](split_workspace.d) · [Runner](splits.py)

DPosterior keeps its existing estimators and decision to switch from direct sums at lag 64 when a split has at least 512 draws. Only the internal spectrum workspace changes between executables. No package dependency changes are needed for this experiment.

## What each comparison measures

Four chains give eight centered split traces. All paths zero-pad and accumulate spectral power before one inverse or equivalent final transform. The complex workspace stores the full spectrum. The real workspace stores only the nonnegative bins.

| Mode | Forward calls | Purpose |
| --- | ---: | --- |
| original | 8 | DPosterior's complex radix-two implementation |
| single | 8 | Natural-order dfft complex plan, one split per call, matching the original layout |
| real | 8 | dfft real plan with half-length packing inside each transform |
| paired | 4 | Natural-order dfft complex plan with two splits per call |
| unordered | 4 | Same pairs with matching unordered forward and inverse operations |

For a pair of real traces stored as the real and imaginary parts of one vector, the real part of its autocorrelation sums the two separate autocorrelations. Pointwise power accumulation also works when the forward permutation is undone by the inverse. Normalized dfft inverses leave only division by the total number of retained draws.

The original and dfft complex paths use 32N bytes of FFT array payload including tables. The real path uses 36N + 24 bytes for samples, bins, scratch, powers and tables. N is the next power of two at least as large as the iteration capacity. The two cases use N = 4096 and 8192. The odd case deliberately exercises the existing oversized workspace. These counts exclude object metadata, the dfft benchmark counter and DPosterior's common 24 bytes per draw.

## Workloads and checks

Each case uses four chains of 2,049 or 8,192 draws. The seeded noise control stays on the direct path. The AR(1) recurrence uses coefficient 0.99 with the same uniform innovations. The trend adds a linear ramp and chain offsets to noise and serves as a stress test. The five diagnostics are bulk, tail, 25th-percentile and mean ESS plus MCSE of the mean.

* Compare every lag on eight deterministic traces at half lengths 7, 512 and 1024 against direct products with absolute tolerance 1e−12. Compare each diagnostic against the same DPosterior estimator with FFT capacity disabled. This checks the substitution within DPosterior. It does not independently validate the statistical estimator.
* The dfft adapters count two spectrum calculations for tail ESS and one for each other diagnostic on both persistent signals. Noise uses zero. The original workspace has no counter and reports −1. Each timed diagnostic runs through an `@safe pure nothrow @nogc` wrapper and checks that thread-local D GC allocation is unchanged. Setup and direct reference calls are outside timing.
* Run five cycles, rotating launch order so every executable occupies each position once. Each row records the median and extremes of nine warm end-to-end calls in microseconds. Each summary cell uses the median of 25 ratios, pairing by cycle and diagnostic within a given workload. Separate processes allow scheduling, cache and GC differences outside the timed calls to influence results. Compare within a platform.

## Results

For an initial integration, use paired splits in natural order if the split layout is guaranteed. It uses the existing complex workspace payload, cuts the number of forward calls in half and avoids a dependency on the experimental unordered interface. The real plan is a useful alternative for independent traces. The data support FFT replacement on persistent signals, but do not reliably distinguish the fastest dfft variant.

Percentage change in full diagnostic time. Negative values are faster. The first three columns compare with the original workspace. The last two isolate pairing and the additional change from skipping reordering. Medians of ratios need not multiply to the median of their product.

| Host | Draws | Signal | Single | Real | Unordered | Paired vs single | Unordered vs paired |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Windows | 2049 | AR | −23.5 | −32.2 | −35.0 | −14.7 | −1.5 |
| Windows | 2049 | Trend | −25.4 | −30.7 | −33.5 | −13.6 | −2.7 |
| Windows | 8192 | AR | −13.7 | −22.0 | −24.1 | −8.7 | −2.7 |
| Windows | 8192 | Trend | −11.0 | −22.7 | −24.7 | −15.1 | −1.7 |
| Ubuntu | 2049 | AR | −29.6 | −40.9 | −43.3 | −15.8 | −2.1 |
| Ubuntu | 2049 | Trend | −34.9 | −43.5 | −42.2 | −14.0 | +2.1 |
| Ubuntu | 8192 | AR | +0.9 | −26.4 | −31.2 | −21.6 | +3.2 |
| Ubuntu | 8192 | Trend | −8.6 | −28.7 | −36.4 | −11.0 | −1.2 |
| Ubuntu repeat | 2049 | AR | −28.1 | −38.4 | −42.3 | −21.1 | +3.3 |
| Ubuntu repeat | 2049 | Trend | −32.0 | −36.9 | −40.0 | −16.5 | −0.7 |
| Ubuntu repeat | 8192 | AR | −19.6 | −34.3 | −33.1 | −17.4 | −3.0 |
| Ubuntu repeat | 8192 | Trend | −15.0 | −26.7 | −36.3 | −19.2 | +0.8 |

The median absolute difference from the original across the four adapters' noise controls was 4.5% on Windows, 11.5% on Ubuntu and 8.8% on the Ubuntu repeat with the same binaries. This variability limits interpretation of small differences. Pairing improved all twelve workload summaries relative to single complex transforms. Skipping reordering changed sign across runs. Unordered pairs had lower median times than the original for all 20 persistent diagnostic cases on each run set.

All 2,250 rows passed the direct diagnostic comparison with maximum relative error below 8e−16. All four substitutes also passed DPosterior's diagnostic module unittests on Windows, including its fixed bulk ESS reference and direct comparisons for standard deviation diagnostics. The study covers warm execution on synthetic chains. It does not measure startup or establish a package dependency policy.

## Reproduce

These measurements use dfft `2bb7753` and DPosterior `74f7aeb7a742aa1a96a5f187b037d24fb357ce65` in sibling directories. The runner compiles the sibling's `source/posterior/diagnostics.d` with its original `internal/spectrum.d` or a benchmark adapter. Use `--source` for another directory containing those two files. LDC 1.43.0 on both hosts used native CPU targeting, optimization level 3, inlining, release mode, bounds checks and DIP1000.

Run from the dfft root with L set to the absolute LDC path. By default results go to `build/splits/<platform>/results.csv`. To summarize saved data use `python benchmarks/splits.py --read benchmarks/results/splits-win.csv` or substitute either Ubuntu CSV.

```powershell
$process = [System.Diagnostics.Process]::GetCurrentProcess()
$before = $process.ProcessorAffinity
try {
    $process.ProcessorAffinity = 4
    python benchmarks/splits.py --compiler $L
} finally {
    $process.ProcessorAffinity = $before
}
```

```sh
taskset -c 2 python3 benchmarks/splits.py --compiler "$L"
taskset -c 2 python3 benchmarks/splits.py --reuse --output build/splits/linux/repeat.csv
```

To run the diagnostic unit tests with the substitute workspace, repeat the following Windows command for each of `RealSplits`, `SingleSplits`, `OrderedPairs` and `UnorderedPairs` after building.

```powershell
$mode = 'RealSplits'
& $L -unittest -main -preview=dip1000 -Isource "-d-version=$mode" ../dposterior/source/posterior/diagnostics.d benchmarks/split_workspace.d source/dfft.d "-of=build/splits/check-$mode.exe"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& "build/splits/check-$mode.exe"
```
