# Caller-owned FFT tables

[Windows](results/storage-win.csv) · [Ubuntu](results/storage-linux.csv) · [Driver](storage.d)

For each length, the allocating plan and the caller-owned layout use the same kernels. The layout stores sizes and reconstructs a temporary view of the initialized tables at each call. The benchmark compares GeneralPlan and GeneralRealPlan with their respective layouts. All inputs, outputs and scratch are preallocated. The complex forward includes restoring the input. Setup compares fresh GC-backed construction against initialization of an existing table slice. Allocating the caller's slice and querying the layout are outside the timer.

## Results

Double real transforms in µs, median plan → layout. Each case alternates the order of the two implementations.

| Samples | Windows setup | Ubuntu setup | Windows forward | Ubuntu forward |
|---:|---:|---:|---:|---:|
| 97 | 2.51 → 1.96 | 3.64 → 2.60 | 1.29 → 1.32 | 1.68 → 1.68 |
| 1,024 | 6.03 → 5.06 | 5.44 → 3.94 | 2.87 → 3.00 | 3.22 → 3.22 |
| 16,384 | 71.60 → 58.80 | 86.10 → 68.20 | 55.93 → 56.40 | 83.35 → 83.29 |
| 65,537 | 3640 → 2642 | 5856 → 3331 | 2804 → 2798 | 3666 → 3739 |

Across nine lengths, two precisions and both transform types, the median layout/plan time ratio for setup was 0.823 on Windows and 0.743 on Ubuntu. Warm forward ratios were 1.003 and 1.001. All compared outputs matched exactly. No warm transform or caller-owned initialization allocated D GC memory. The plan construction column includes allocator rounding. At 65,537 the double real layout needs 262,145 persistent complex elements (4,194,320 bytes) and 196,609 scratch elements. The owning plan recorded 4,198,400 GC bytes at setup.

The largest Ubuntu forward difference was float real at 4,093. The plan took 170 µs (131–440) and the layout 222 µs (132–359). Three additional processes with the same command gave 171 → 169, 151 → 150 and 146 → 146 µs. The slowdown did not repeat. The cost for very short transforms was more consistent. At eight complex double samples, Ubuntu took 23.7 → 30.0 ns and the three repeats added 8.0, 8.5 and 8.1 ns. Reuse an owning plan when that cost matters and GC setup is acceptable. These measurements are from one machine.

## Validation

The tests exercise exact and oversized tables, scratch and endpoint sizes, repeated calls, unchanged tables, overflow and contract failures. They compare both directions with the existing APIs and their direct Fourier tests. The optimized accuracy reports matched the previous results on each system. Windows and Ubuntu passed DUB and DIP1000 tests with DMD 2.114.0 and LDC 1.43.0. Ubuntu LDC AddressSanitizer and the separate KissFFT compatibility test passed.

[Stack example](../examples/storage.d) is @safe pure nothrow @nogc throughout. The [allocator example](../examples/allocators.d) covers InSituRegion, Mallocator and C malloc/free. Manual allocation and release stay in @system code. The FFT helper is @safe pure nothrow @nogc. The allocator example checks allocation failures, including cases with zero storage. A valid layout does not guarantee allocator capacity.

## Reproduction

Use the [main study's compiler paths and platform details](README.md). The driver uses LCG seed 4729, a periodic imaginary component and one warmup followed by nine timed batches. Warm calls use max(2, min(8192, floor(131072/n))) repetitions, setup uses max(1, min(128, floor(8192/n))). A rotating component contributes to the checksum. Setup results are checked after each timed batch. CSV times are nanoseconds per call. GC bytes are the maximum batch average from the current thread.

```powershell
$b = 'build/storage-study'
New-Item -ItemType Directory -Force $b | Out-Null
& $L -O3 -release -enable-inlining -mcpu=native -boundscheck=on -Isource "-of=$b/storage.exe" benchmarks/storage.d source/dfft.d
& "$b/storage.exe"
& $D -preview=dip1000 -i -Isource -run examples/allocators.d
& $D -preview=dip1000 -i -Isource -run examples/storage.d
```

```bash
b=build/storage-study
mkdir -p "$b"
"$L" -O3 -release -enable-inlining -mcpu=native -boundscheck=on -Isource -of=$b/storage benchmarks/storage.d source/dfft.d
taskset -c 2 "$b/storage"
"$L" -preview=dip1000 -i -Isource -run examples/allocators.d
"$L" -preview=dip1000 -i -Isource -run examples/storage.d
```

## Compile cost

The existing packed real example compiled on Windows with LDC 1.43.0 in a median 2.25 s at `c599d5e` and 2.18 s with the layout implementation. The five-run ranges overlapped (1.95–2.62 and 1.80–2.50 s). Object size grew from 355,336 to 368,988 bytes, about 3.8%. This includes compiler metadata and imported code. It does not measure the final linked binary.

For each version use a separate import directory containing its source/dfft.d as dfft.d. Run one untimed pair and five timed pairs, alternating which version runs first. Time this command with PowerShell Measure-Command and record the output length after each call.

```powershell
& $L -c -i -O3 -release -enable-inlining -boundscheck=on -mcpu=native "-I$dir" "-of=$b/client.obj" examples/packed.d
```
