# Shorter Bluestein convolutions · 2026-12-13

[Driver](padding.d) · [Windows](results/padding-win.csv) · [Ubuntu](results/padding-linux.csv)

The previous revision (`a360468`) always rounded 2n−1 up to a power of two. The new implementation shares one endpoint and rounds 2n−2 up to a power of two or three times a power of two. [Derivation and storage](../notes/design.md#general-lengths-after-010). Input length, output order and normalization are unchanged.

## Measured effects

Double precision, warmed complex forward including input reset, median µs. The paired times show previous → current. Scratch counts are in complex elements.

| Samples | Scratch | Windows | Ubuntu |
|---:|---:|---:|---:|
| 97 | 256 → 192 | 2.79 → 1.89 | 2.15 → 1.57 |
| 4,093 | 8,192 → 8,192 | 103.73 → 104.28 | 127.76 → 130.00 |
| 10,007 | 32,768 → 24,576 | 722.50 → 497.93 | 765.73 → 456.00 |
| 65,537 | 262,144 → 131,072 | 8,496.20 → 3,795.45 | 13,649.20 → 3,824.10 |

Both precisions had lower forward medians at all 15 sizes with reduced padding on both platforms. Two controls (1,009 and 4,093) kept the same size. Some ranges overlap, and the host was not isolated. These are single-process batch measurements. The largest speedup should not be projected onto all primes.

At 65,537 the scratch payload dropped from 4 MiB to 2 MiB for double and the plan's table payload dropped by 3 MiB. Median setup fell from 6.38 to 3.40 ms on Windows and from 8.31 to 4.64 ms on Ubuntu. Setup did not always improve. The Windows double median for 49 rose from 2.19 to 2.58 µs and Ubuntu float for 12,289 rose from 715 to 811 µs. Each pair had overlapping ranges. The outer radix-three stage uses a separate table allocation. Every warm execution batch recorded zero D GC allocation.

## Checks and methodology

The driver compiles both implementations together under different module names. One warmup and nine measured batches alternate which implementation runs first. Warm batches use max(2, min(4096, floor(32768/n))) calls, with a rotating result component contributing to the checksum. New-plan batches follow, with max(1, min(64, floor(4096/n))) constructions each, including allocations in a running process. CSV min, median and max are nanoseconds per call. GC bytes are the maximum batch average and include allocator rounding.

For each precision and length the input uses LCG seed 4729 and a periodic imaginary part. Relative L2 compares all forward bins to the preceding revision, with maximum differences of 3.13e−7 for float and 6.08e−16 for double (rounded up). The driver also checks inversion. [Tests](../tests/main.d) independently check both ends of the input against direct Fourier sums on and around padding thresholds, exact-size scratch, larger-slice sentinels and both real and complex paths.

An [independent Ubuntu comparison](results/padding-pocket.csv) using the [general driver and external reference commands](general.md#reproduce) on this revision checked all complex bins at 12 lengths through 65,537 against double PocketFFT. The maximum relative L2 errors were 2.95e−7 for float and 1.08e−15 for double (rounded up). The DUB and DIP1000 tests passed with LDC 1.43.0 and DMD 2.114.0 on Windows and Ubuntu. Optimized LDC tests passed on both platforms and Ubuntu AddressSanitizer passed with leak detection disabled.

## Reproduce

Use the verified LDC 1.43.0 paths, x86-64 host and OS details from [the main study](README.md). Run in the repository root. The baseline module is generated under ignored build storage. Both implementations use the same optimization and bounds flags.

```powershell
New-Item -ItemType Directory -Force build | Out-Null
(git show a360468:source/dfft.d) -replace '^module dfft;', 'module previous;' | Set-Content -Encoding utf8 build/previous.d
& $L -O3 -release -enable-inlining -mcpu=native -boundscheck=on -Isource -Ibuild '-of=build/padding.exe' benchmarks/padding.d source/dfft.d build/previous.d
./build/padding.exe
```

```bash
mkdir -p build
git show a360468:source/dfft.d | sed 's/^module dfft;/module previous;/' >build/previous.d
"$L" -O3 -release -enable-inlining -mcpu=native -boundscheck=on -Isource -Ibuild \
    -of=build/padding benchmarks/padding.d source/dfft.d build/previous.d
taskset -c 2 build/padding
```
