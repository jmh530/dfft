# Dynamic complex FFT results

[Driver](complex_copy.d) · [Windows](results/complex-copy-win.csv) · [Ubuntu WSL](results/complex-copy-linux.csv) · [Original comparison](api.md)

At a005a58, a dynamic complex result was initialized by `new` and then overwritten with a copy of the input. Duplicating the input directly lets the destination transform work in place on the copy. Both approaches preserve the caller's data. Real transforms still allocate their differently shaped output separately.

## Elapsed time relative to a005a58

Negative percentages mean less time. The first two columns cover the 1,000-point double-complex case that prompted the investigation. The last two give equal weight to each of the 20 combinations of length and precision.

| Dynamic result | Windows 1000 | Ubuntu 1000 | Windows median | Ubuntu median |
| --- | ---: | ---: | ---: | ---: |
| One-off forward | −6.4% | −7.7% | −6.7% | −8.0% |
| Prepared forward | −9.8% | −7.1% | −11.5% | −10.4% |
| One-off inverse | −4.4% | −4.1% | −6.5% | −8.1% |

In this experiment the new 1,000-point double-complex forward call took 1.5% less time than v0.2.0 on Windows and 1.1% more on Ubuntu. The Ubuntu comparison changed sign across runs. Both a005a58 and the new version used 49,152 thread-local D GC bytes per one-off call and 32,768 per prepared call. Direct duplication saves initialization work without reducing the storage required. The benchmark includes the destination checks and the transform, so it cannot assign the entire difference to memory writes alone.

## Method

The driver checks each output against a005a58 element by element, verifies that it has separate storage and checks that the input is unchanged. It compares both precisions at lengths 8, 64, 256, 960, 1000, 1009, 1024, 1200, 4096 and 16384. Each process rotates seven paths over fourteen rounds and discards the first round. The CSV records the three process medians in nanoseconds per call, their median, the fastest and slowest measured batches per call, the median of the final batch GC byte counts per call and a checksum. Divide each run's median by the corresponding baseline median before taking the median of the three ratios. The `old` prefix refers to a005a58. Only `v020Forward` uses the tagged implementation.

## Reproduction

Run `python benchmarks/aggregate.py complex-copy` from the repository root to print the Markdown table from the saved CSVs. To combine fresh runs from both platforms, place the six files named below in `build` and run `python benchmarks/aggregate.py complex-copy --runs build --results build/results`. This writes both combined CSVs under `build/results` and prints the table.

Use the same LDC 1.43.0 release, optimization flags and CPU affinity as the [API comparison](api.md). Prepare `build/v020.d` as described there. Rename the module and qualified references in a005a58 so all three versions can run in one process. Mir is unnecessary for this driver.

```sh
git show a005a58:source/dfft.d | sed 's/\bdfft\b/beforedup/g' > build/beforedup.d
"$L" -O3 -enable-inlining -release -boundscheck=on -mcpu=native -preview=dip1000 -i -Isource -Ibuild -of=build/copy-linux benchmarks/complex_copy.d
for i in 1 2 3; do taskset -c 2 build/copy-linux > "build/copy-linux-$i.csv" || exit 1; done
```

In PowerShell 7 use the following build commands, then use the Windows affinity loop in the API comparison with `build/copy-win.exe` and `build/copy-win-$i.csv`.

```powershell
git show a005a58:source/dfft.d | ForEach-Object { $_ -replace '\bdfft\b','beforedup' } | Set-Content -Encoding utf8NoBOM build/beforedup.d
$opts = '-O3 -enable-inlining -release -boundscheck=on -mcpu=native -preview=dip1000 -i -Isource -Ibuild -of=build/copy-win.exe'.Split(' ')
& $L @opts benchmarks/complex_copy.d
```
