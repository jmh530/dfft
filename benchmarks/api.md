# Forward transform API costs at a005a58

[Driver](api.d) · [Windows x64](results/api-win.csv) · [Ubuntu WSL x86-64](results/api-linux.csv)

Reuse a plan and supply output and scratch buffers when throughput matters. At the five tested lengths from 1,000 through 16,384, preparing a new plan for each GC result took about twice the time of reusing one. Returning a GC result from a prepared plan added another 23–25% relative to reusing the destination. The choice between throwing and status-based validation made little difference on successful calls.

## Paired changes in elapsed time

Positive percentages mean the first path took longer. Each cell gives Windows / Ubuntu. The last column pools lengths 1000 (mixed radix), 1009 (Bluestein), 1024, 4096 and 16384. The specialized power comparison includes only powers of two.

| First path relative to second | 8 | 64 | 256 | 1000–16384 |
| --- | ---: | ---: | ---: | ---: |
| Current destination / v0.2.0 general | +12.1 / +20.3 | +2.0 / +1.8 | −0.2 / +1.7 | +0.1 / +0.7 |
| Current destination / v0.2.0 specialized | +13.8 / +24.0 | +3.2 / +3.0 | +0.9 / +2.8 | 0.0 / +2.5 |
| Status / throwing destination | −1.3 / −1.1 | +0.4 / +1.2 | −0.6 / +0.9 | −0.1 / +0.2 |
| Caller tables / GC plan | +33.5 / +28.8 | +5.3 / +4.0 | +1.1 / +2.2 | +0.1 / −0.3 |
| RC plan / GC plan | +14.9 / +4.0 | +4.9 / +2.7 | −0.3 / +0.4 | +0.2 / −0.3 |
| Current one-off / v0.2.0 one-off | +6.5 / +13.6 | −8.7 / +3.2 | −7.3 / +2.9 | +0.2 / +1.3 |
| One-off / prepared GC result | +107.1 / +100.7 | +135.5 / +123.2 | +132.7 / +102.6 | +109.3 / +104.8 |
| Prepared GC result / reused destination | +117.2 / +155.2 | +54.3 / +67.6 | +39.2 / +70.5 | +22.9 / +24.8 |
| Prepared RC result / prepared GC result | +66.8 / +18.6 | +24.6 / −13.5 | −8.5 / −29.5 | −10.6 / −15.6 |

The 1,000-point double-complex one-off call was slower in all six runs. Its paired median increase was 8.0% on Windows and 12.2% on Ubuntu. Both versions allocated 49,152 D GC bytes per call. The old non-power-of-two path duplicates the input and transforms it in place. At a005a58 the library allocated an initialized result and then filled it through the destination API. The [follow-up](complex_copy.md) tests direct duplication.

At length eight, the Windows double-complex destination took 30.13 ns versus 26.10 ns for the old general plan. Shared dispatch and checksum costs matter at this scale. Treat small differences cautiously. Machine speed varied across runs and GC collections can affect allocating paths. RC timing includes release of the result and does not predict performance when many outputs stay live.

## Method

The same executable imports the tagged implementation under a different module name. Each path preserves the input. The old complex general plan requires a copy into the destination before its in-place transform. The driver checks every bin against the v0.2.0 one-off output before timing, with absolute error divided by length below 100 scalar epsilons. This is a compatibility check. The native regression suite supplies the independent DFT comparison.

* `general` and `power` use prepared v0.2.0 plans. `into` and `checked` use the current GC plan with throwing and status-based destination calls. `tables` uses a specification and caller tables. `rcPlan` uses RCArray coefficients. All six paths reuse output and scratch and enforce zero thread-local D GC allocation in every timed batch.
* `oneOff` and `oldOneOff` return GC arrays including plan setup. `gcResult` and `rcResult` reuse the current GC plan and allocate results and any required scratch. GC counters exclude C heap traffic.
* Each run rotates the order over ten rounds, discards the first and reports the median of nine batches in nanoseconds per forward call. Each call contributes a rotating bin to a checksum. For each precision, input kind and length, divide paired run medians, take the median of three ratios, then take the median across cases with equal weight. The CSV stores each run median, their median, the extremes across measured batches and the median GC bytes per call. Ratios of the aggregate medians can differ from the paired calculation.

## Reproduction

Run `python benchmarks/aggregate.py api` from the repository root to print the Markdown table from the saved CSVs. To combine fresh runs from both platforms, place the six files named below in `build` and run `python benchmarks/aggregate.py api --runs build --results build/results`. This writes both combined CSVs under `build/results` and prints the table. The driver now fills the destination with NaNs before checking each path and checks input preservation outside the timed region. The saved measurements predate these extra checks.

The commands below use the working tree's `source` directory. To reproduce this baseline with a newer checkout, extract `git show a005a58:source/dfft.d` into a separate directory as `dfft.d` and put its import path before `-Isource`.

Use LDC 1.43.0 on each system with mir-algorithm 3.22.5 and mir-core 1.7.4. From the repository root create `build` and place the v0.2.0 source there as `v020.d`, changing only the module name. In Bash set L to the compiler's absolute path and A and C to the two Mir source directories.

```sh
mkdir -p build
git show v0.2.0:source/dfft.d | sed 's/^module dfft;/module v020;/' > build/v020.d
"$L" -O3 -enable-inlining -release -boundscheck=on -mcpu=native -preview=dip1000 -i -Isource -Ibuild "-I$A" "-I$C" -of=build/api-linux benchmarks/api.d
for i in 1 2 3; do taskset -c 2 build/api-linux > "build/linux-$i.csv" || exit 1; done
```

In PowerShell 7 set the corresponding variables and run the following.

```powershell
New-Item -ItemType Directory -Force build | Out-Null
git show v0.2.0:source/dfft.d | ForEach-Object { $_ -replace '^module dfft;', 'module v020;' } | Set-Content -Encoding utf8NoBOM build/v020.d
$opts = '-O3 -enable-inlining -release -boundscheck=on -mcpu=native -preview=dip1000 -i -Isource -Ibuild -of=build/api-win.exe'.Split(' ')
& $L @opts "-I$A" "-I$C" benchmarks/api.d
if ($LASTEXITCODE) { throw 'Build failed' }
$proc = [System.Diagnostics.Process]::GetCurrentProcess()
$before = $proc.ProcessorAffinity
try {
    $proc.ProcessorAffinity = 4
    foreach ($i in 1..3) {
        & build/api-win.exe > "build/win-$i.csv"
        if ($LASTEXITCODE) { throw 'Benchmark failed' }
    }
} finally {
    $proc.ProcessorAffinity = $before
}
```
