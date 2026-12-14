# Strided transforms and Mir views

Investigation against dfft v0.2.0 on 2026-12-14. [Runnable consumer](mir_views.d) · [Benchmark](stride.d) · [Windows data](results/stride-win.csv) · [Ubuntu data](results/stride-linux.csv)

The experiments leave the public API, package dependencies and native archive unchanged. Mir integration remains open. The simplest useful split is to let the caller select a vector and let dfft transform that vector. This avoids making a one-dimensional plan responsible for axes, batch shape, matrix ownership or a particular container.

## What works today

For a dense row-major matrix of doubles, use a contiguous row directly. A column can use a single reusable array shared across sequential calls. Both transforms below have the same length because the example matrix is square.

```d
import dfft;
import mir.ndslice.slice : sliced;

void main() @safe
{
    enum n = 7;
    double[n*n] data;
    data[] = 0;
    auto matrix = data[].sliced(n, n);
    matrix[2, 4] = 1;
    auto plan = GeneralRealPlan!double(n);
    auto bins = new Sample[plan.bins];
    auto work = new Sample[plan.scratchLength];
    plan.forward(matrix[2].field, bins, work);

    double[n] staging;
    auto column = matrix[0 .. $, 4];
    foreach (i, ref v; staging) v = column[i];
    plan.forward(staging[], bins, work);
    plan.inverse(bins, staging[], work);
    foreach (i, v; staging) column[i] = v;
}
```

For a rectangular matrix, size a row plan by the column count and a column plan by the row count. A contiguous pointer-backed row exposes its D slice through `.field`. A universal view can have unit runtime stride and still lack that property. Indexing in logical order also handles subviews and negative strides. Never treat the backing pointer and logical length alone as a contiguous column.

The [consumer](mir_views.d) tries private `forwardView` and `inverseView` helpers with caller buffers. They accept a one-dimensional Mir slice with matching scalar precision. The example checks read-only, reversed, transposed, subsampled and computed inputs, rejects a matrix and unwritable outputs at compile time, and rejects incorrect lengths before writing. The stack example runs three columns entirely under `@safe pure nothrow @nogc` using a layout. The helper with an owning plan allocates only during caller setup.

For a complex forward with a contiguous destination, gather straight into the destination and call `GeneralPlan.forward` in place. This costs no additional column buffer. If a series of operations can stay contiguous, gather once and scatter only the final result. The complex timings below require the intermediate spectrum to be visible in the column.

## Options for discussion

| Option | Caller experience | Extra storage beyond the ordinary FFT buffers | Tradeoff |
| --- | --- | --- | --- |
| Explicit copy | Select a view, loop over indices, call the existing plan | n real values for a real column, reusable in either direction | Works now with any allocator and indexable source |
| Optional Mir helper | `forwardView(plan, column, staging, bins, work)` | Same staging as an explicit copy | Can check rank, precision and shapes in one place. A separate consumer module can own Mir dependencies and version tests |
| Indexed real input or output in dfft | A possible `plan.forwardFrom(column, bins, work)` or `plan.inverseInto(bins, column, work)` | Zero extra real values | Requires an API for indexing, aliasing and mutability. A template could accept a Mir view without importing Mir |
| Strided complex butterflies | Run in place on a writable view | Saves n complex values when the result must stay in the column | Loses locality at larger strides. Only radix two was prototyped |

The last two rows describe experiments. No such methods have been added. A general indexed overload would have to preserve `scope`, exact element types, checked lengths and the existing execution attributes. Arbitrary user-defined indexing can allocate, throw, have side effects or hide overlap. An initial contract could limit reads to pure, nonthrowing, allocation-free indexing and writes to distinct mutable elements. A flat alternative would take a backing slice, first index, signed step and plan length. That permits explicit range checks but needs overflow-safe handling of negative steps, final indices, empty input and zero stride. It also excludes computed views without an adapter.

Lifetime and aliasing matter in either design. Keep the owner alive through the call. The caller must provide disjoint staging, spectrum, work and tables and prevent overlap with the view. A lazy view can hide a reference to any of them. The helpers cannot validate that relationship. The existing contiguous overlap contracts still apply to the slices handed to dfft. Each simultaneous call needs independent writable buffers. The experiments do not establish an interface for broadcasting, resampling, multiple axes, device storage or arbitrary complex representations.

## Measurements

Median microseconds per operation for double, stride 8. Each cell gives Windows / Ubuntu. For real rows, direct access fuses the column load or store into packing, promotion or unpacking. For complex pairs, direct access runs the butterflies and permutation on the Mir view itself.

| Operation | n | Flat copy | Mir copy | Direct Mir |
| --- | ---: | ---: | ---: | ---: |
| Real forward | 1,024 | 3.25 / 3.98 | 3.29 / 3.88 | 2.54 / 3.47 |
| Real inverse | 1,024 | 3.29 / 4.15 | 3.20 / 4.11 | 3.02 / 3.91 |
| Real forward | 4,093 | 143.74 / 119.71 | 142.20 / 117.02 | 138.51 / 114.66 |
| Real forward | 16,384 | 74.58 / 97.45 | 75.56 / 97.74 | 71.75 / 92.84 |
| Complex pair | 16 | 0.103 / 0.137 | 0.092 / 0.116 | 0.075 / 0.096 |
| Complex pair | 1,024 | 12.83 / 17.46 | 12.73 / 17.61 | 14.89 / 19.51 |
| Complex pair | 16,384 | 293.63 / 402.05 | 292.70 / 409.20 | 504.28 / 693.93 |

Across the 96 real cases per platform excluding n = 1 and unit stride, the median Mir copy time divided by flat copy time was 0.984 on both systems. For fused access, the corresponding Mir to flat ratio was 0.999 on Windows and 0.996 on Ubuntu. Small differences are within the variation of many runs. The main distinction is how many times the data moves.

Relative to Mir copying, the median fused real forward time fell by 3.4% on Windows and 3.0% on Ubuntu. Fusion was faster in 43 and 40 of 48 cases respectively. For inverse the reductions were 4.5% and 5.1%, with 43 and 42 wins. A 1,024-sample double column saves 8 KiB of staging either way. These ratios weight each length, precision and stride equally.

At n = 16,384 and stride 64, direct double complex pairs saved 256 KiB but took 3.51 times the Mir copy time on Windows and 3.28 times on Ubuntu. There is no consistent crossover across platforms. For float at n = 1,024 and stride 8, direct complex pairs took 0.88 times the Mir copy time on Windows and 3.21 times on Ubuntu. Repeating Ubuntu with native code and then `-mcpu=x86-64` gave 3.28 and 3.27 times. The cause remains unresolved. No general speed claim follows from these runs.

## Method and limits

- Same Intel Core Ultra 7 258V host, Windows and Ubuntu under WSL2, logical CPU 2 on each. LDC 1.43.0, mir-algorithm 3.22.5, mir-core 1.7.4. The public consumer also ran with DMD 2.114.0 and mir-algorithm 3.22.4 on both platforms. LDC reports a deprecation in mir-core for `LLVM_version`.
- The driver imports the native D source as text to access private packing code. For complex direct execution it instantiates the same radix-two permutation and butterfly source with a view parameter. These experiments depend on the source structure at v0.2.0. The separate consumer imports only public modules.
- Real lengths 1, 16, 63, 240, 1,024, 4,093 and 16,384 cover singleton, packed, mixed-radix and Bluestein execution. Complex lengths are 16, 256, 1,024 and 16,384. Both precisions use strides 1, 2, 8, −8 and 64 in elements. The flat baseline uses a signed index into a D slice. Mir uses a selected matrix column. Unit stride also includes a contiguous real baseline.
- Views, plans and allocations precede timing. A warm batch precedes nine measured batches in rotating order. Each row records median, minimum and maximum nanoseconds, repetitions and additional staging bytes. The checksum combines all methods for a case. Thread-local GC bytes must remain unchanged for every batch. This counter excludes C allocation. Reusing one column measures warm calls, excluding view construction and whole-matrix traversal.
- Real bins and reconstructed values must match contiguous execution exactly for each path. Complex forward bins must match exactly. Round trips must be within 100 scalar epsilons on the bounded test signal. Check neighboring cells for stray writes. This tests indexing against the existing FFT. Independent direct DFT coverage of the native kernels lives in [the sweep](../tests/sweep.d).

## Reproduce

From the checkout root set `L` to the LDC executable, `a` and `c` to the source directories of mir-algorithm and mir-core, and create `build/mir-study`. Substitute DMD for LDC in the consumer command to check DMD. Both commands use only locally installed sources.

```powershell
& $L -preview=dip1000 -i -Isource "-I$a" "-I$c" '-ofbuild/mir-study/views.exe' -run benchmarks/mir_views.d
& $L -O3 -release -enable-inlining -mcpu=native -boundscheck=on -preview=dip1000 -i -Jsource "-I$a" "-I$c" '-of=build/mir-study/stride.exe' benchmarks/stride.d
$process = [Diagnostics.Process]::GetCurrentProcess()
$previous = $process.ProcessorAffinity
try {
    $process.ProcessorAffinity = 4
    & build/mir-study/stride.exe > build/mir-study/win.csv
} finally { $process.ProcessorAffinity = $previous }
```

```bash
"$L" -preview=dip1000 -i -Isource -I"$a" -I"$c" -run benchmarks/mir_views.d
"$L" -O3 -release -enable-inlining -mcpu=native -boundscheck=on -preview=dip1000 -i -Jsource -I"$a" -I"$c" -of=build/mir-study/stride benchmarks/stride.d
taskset -c 2 build/mir-study/stride > build/mir-study/linux.csv
```
