# DPosterior workspace comparison

[Windows runs](results/downstream-win.csv) · [Ubuntu runs](results/downstream-linux.csv) · [Driver](downstream.d) · [Paired workspace](paired_workspace.d)

The local DPosterior checkout now supports optional FFT acceleration. This experiment compiles its unchanged diagnostic estimators with either their existing FFT module or a local implementation of that module's workspace interface. It does not edit DPosterior or add a dependency to either package.

## What changes

DPosterior splits each chain, centers each half separately, and starts with direct lag sums. For halves of at least 512 samples that still need lag 64 it can switch to the FFT. The estimators own that choice, ranking, tail indicators, near-zero pair rechecks and truncation.

The original workspace transforms each real split individually. The experiment packs two splits into the real and imaginary parts of one complex buffer. Their squared magnitude has an inverse whose real part sums the two autocorrelations. The same unknown permutation can be used throughout the product. Four chains need four forward calls and one normalized inverse per autocovariance calculation, compared with eight forward transforms and one final transform in the original. This changes both kernel and packing, so the comparison cannot attribute gains to either alone.

Both use the same array payload in addition to DPosterior's 24 bytes per draw on x86-64. With n the next power of two at least as large as the workspace iteration capacity, the extra double arrays occupy 32n bytes including roots. At 8,192 iterations this is 256 KiB. The experiment adds a shared size_t counter during setup. Plan construction can throw, so the nothrow adapter leaves FFT capacity unavailable on an Exception. DPosterior then retains its direct path. Both timed builds verified successful workspace initialization.

## Results

Four chains of 8,192 iterations with an increasing trend. Times in ms are the midpoint of two process medians for the full diagnostic, original workspace → paired dfft.

| Diagnostic | Windows | Ubuntu |
|---|---:|---:|
| Bulk ESS | 3.631 → 3.007 | 4.851 → 4.079 |
| Tail ESS | 4.921 → 3.901 | 5.477 → 3.878 |
| Quantile ESS at 0.25 | 3.154 → 2.652 | 3.441 → 2.570 |
| Mean ESS | 1.770 → 1.238 | 1.990 → 1.221 |
| MCSE of the mean | 1.897 → 1.322 | 2.152 → 1.334 |

Both 2,049 and 8,192 iterations showed lower paired medians across all five trending workloads on both platforms. The shorter case exercises odd-length splitting and an overprovisioned FFT. The paired counter recorded two FFT calculations for tail ESS, one for each other diagnostic and zero for every noise case. The original workspace is uninstrumented, marked −1 in the CSV. Noise controls varied by up to 6% between the two process summaries. Individual calls can vary more. The trend is a stress test for long autocorrelation, unsuitable as evidence of convergence.

Every output was checked against the same estimator using direct lag sums. Maximum observed relative difference was below 4.45e−16. This isolates autocovariance substitution. See the [separate R replay](stages.md#posterior-replay-after-stage-fusion) for independent tail ESS fixtures. Both implementations executed through a checked-at-compile-time @safe pure nothrow @nogc function. No timed call allocated D GC memory. The counter and workspace allocations occur before timing.

## Reproduction

Use the [main study](README.md) host and matched LDC 1.43.0 paths. DPosterior was a modified checkout at `4b75367846218f83506e52221f97e6eaf1604822`. Reproduction needs the actual two local source files, identified by SHA-256 below. Neither file is distributed here.

- `posterior/diagnostics.d` — `971384320b18c11609c9d1f9ceba9473f11f3fe85ba694d30aea5742316bda2d`
- `posterior/internal/spectrum.d` — `fbdfea4109f4ec7ed700a13cb3245c13a1dbcd87a0f33ba5d2e4548dc181b14b`

Run in the dfft root. Use a new build directory. The driver reuses the workspace across signals and diagnostics, uses LCG seed 4729, checks one untimed call and records nine warm timings per case. CSV files concatenate processes in launch order with a one-based run column. Each row reports the median, minimum and maximum in µs.

```powershell
$b = 'build/downstream'
New-Item -ItemType Directory -Force $b | Out-Null
$p='../dposterior/source/posterior'
$flags='-O3','-release','-enable-inlining','-mcpu=native','-boundscheck=on','-Isource','benchmarks/downstream.d',"$p/diagnostics.d"
& $L @flags -d-version=Paired benchmarks/paired_workspace.d source/dfft.d "-of=$b/paired.exe"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $L @flags "$p/internal/spectrum.d" "-of=$b/original.exe"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$i=0
foreach($mode in 'original','paired','paired','original'){
 & "$b/$mode.exe" > "$b/win-$i.csv"
 if ($LASTEXITCODE) { exit $LASTEXITCODE }
 $i++
}
```

```bash
b=build/downstream
mkdir -p "$b"
p=../dposterior/source/posterior
flags=(-O3 -release -enable-inlining -mcpu=native -boundscheck=on -Isource benchmarks/downstream.d "$p/diagnostics.d")
"$L" "${flags[@]}" -d-version=Paired benchmarks/paired_workspace.d source/dfft.d -of=$b/paired
"$L" "${flags[@]}" "$p/internal/spectrum.d" -of=$b/original
i=0
for mode in original paired paired original; do
    taskset -c 2 "$b/$mode" > "$b/linux-$i.csv"
    i=$((i+1))
done
```

The adapter assumes the split-chain layout of this checkout. Keep that policy downstream. A permanent integration would need a separate decision about dependency policy and a supported extension point.
