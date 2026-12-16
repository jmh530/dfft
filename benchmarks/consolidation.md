# Two public FFT plans

[Comparison driver](consolidation.d) / [Windows results](results/consolidation-win.csv) / [Ubuntu WSL2 results](results/consolidation-linux.csv)

This is a pre-consolidation study. Use the [v0.2.0 source setup](README.md) to reproduce it. The [current API](../README.md) implements the two native plan types.

## Recommendation

Expose `FftComplexPlan!T` and `FftRealPlan!T` for all supported lengths. Let the library select radix two internally. Keep the two pointer-free specs for callers who provide tables. Use the current general plans' cached table views as the starting point for the default GC implementation. The existing compact prototype is useful for owners that can move their inline storage, where a pointer cached at construction could become invalid.

The two public names describe what the caller is transforming. The representation and the algorithm can vary. No production types have been renamed in this experiment.

## What we can consolidate

- The current GeneralPlan uses the same Radix2 kernel as ComplexPlan for powers of two. Both require N / 2 complex coefficients and zero scratch. The specialized out-of-place kernel copies input to output before transforming. The general version can do that copy in the checked Into operation and skip it for exact in-place use.
- Both real plans pack even-length signals into a half-length complex transform. At powers of two, both need 2 * floor(N / 4) complex coefficients, no forward scratch and floor(N / 2) inverse scratch. At N = 1 all these counts are zero. RealPlan requests separate roots and packing arrays, while GeneralRealPlan stores both in one block.
- All three tested representations run allocation-free with caller scratch. The [native plan checks](native_plan_check.d) also exercise lengths outside the radix-two case, both float and double, and both real and complex calls on a single GeneralPlan.

### Keep these distinctions

1. **An omitted workspace and an empty workspace have different meanings.** The specialized type can promise zero scratch at compile time. A plan whose length is set at runtime cannot make that promise for every call. In [Option C](plan_ops.md), omit scratch to permit GC allocation. Pass an explicit empty slice or null to require zero scratch. The latter is callable under `@nogc` and returns false before writing if the length requires scratch.
2. **Unordered spectra have a real use.** Preserve a checked capability on the complex plan for a matched unordered forward/inverse pair, restricted to supported kernels. The [paired diagnostics benchmark](paired_workspace.d) performs bin-wise power accumulation between them. It does not need the bins in natural order. Keep the ordering contract explicit.
3. **Custom backends have separate constraints.** The [Kiss comparison](kiss_check.d) uses an out-of-place backend without native storage queries. Keep backend selection in an experimental adapter. Generic native Into calls cannot assume an arbitrary backend permits in-place execution, caller-owned tables or allocation-free execution.
4. **A full complex plan can serve a real signal.** Preserve this reuse option for applications already holding a complex plan. Use N complex bins for a complex result and floor(N / 2) + 1 for a real result. The full plan needs `realScratchLength` for its real operations. Prefer the packed real plan for real-only workloads. The current compact complex wrapper lacks this extra operation, so simply substituting that wrapper would lose functionality.
5. **Power-of-two validation becomes a caller choice.** A caller relying on specialized construction to reject length seven must explicitly check for a positive power of two. A general plan accepts seven and uses a different algorithm.

### A zero-scratch call with a runtime plan

This works today with the prototype. The same function accepts both lengths. The second call fails without allocating or modifying its destination.

```d
import dfft : GeneralPlan, Sample;
import plan_ops : fftInto;

bool transform(ref const GeneralPlan!double plan, Sample[] data)
    @safe pure nothrow @nogc
{
    return plan.fftInto(data, data, null);
}

int main() @safe
{
    auto eight = GeneralPlan!double(8);
    auto seven = GeneralPlan!double(7);
    Sample[8] x;
    x[] = Sample(1, 0);
    if (!transform(eight, x[])) return 1;
    assert(x[0] == Sample(8, 0));
    const saved = x;
    if (transform(seven, x[0 .. 7])) return 1;
    assert(x == saved);
    return 0;
}
```

## Storage

Observed handle sizes on both 64-bit targets, excluding coefficient storage, results and scratch.

| Plan | Specialized | General, cached | Compact GC prototype |
| --- | ---: | ---: | ---: |
| Complex | 24 B | 72 B | 32 B |
| Real | 48 B | 96 B | 40 B |

Caching costs 48 extra bytes per plan relative to the specialized types. Coefficient payload is identical. At length 1,024 with real doubles each representation uses 8,192 coefficient bytes. The measured thread-local GC increase during construction is 16,384 bytes for the specialized plan and 12,288 for both single-block plans on these runtimes. The counter includes allocator rounding. It does not measure peak memory or count C allocations.

## Warm round trips

Times below are medians in nanoseconds per forward plus inverse pair, Windows / Ubuntu WSL2, double precision, direct calls. Each row uses the same input and output rules. Complex calls preserve input and invert in place. Real calls preserve the input and spectrum. The unordered column includes both transforms and the same initial copy as the other complex cases.

| Transform | N | Specialized | General, cached | Compact | Unordered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complex | 4 | 18.4 / 18.3 | 20.7 / 19.9 | 25.4 / 28.0 | 14.1 / 14.7 |
| Complex | 64 | 299.7 / 301.4 | 302.4 / 307.3 | 306.7 / 313.8 | 242.6 / 251.0 |
| Complex | 1,024 | 7,491 / 7,757 | 7,608 / 7,684 | 7,564 / 7,811 | 6,827 / 7,073 |
| Complex | 16,384 | 188,788 / 192,625 | 188,969 / 200,606 | 189,750 / 194,663 | 169,788 / 169,575 |
| Real | 4 | 32.6 / 33.5 | 33.7 / 33.3 | 47.6 / 40.9 | n/a |
| Real | 64 | 228.6 / 230.7 | 228.1 / 225.7 | 235.3 / 238.3 | n/a |
| Real | 1,024 | 4,793 / 5,090 | 4,787 / 5,150 | 4,765 / 5,192 | n/a |
| Real | 16,384 | 106,713 / 111,513 | 105,700 / 108,794 | 106,100 / 108,313 | n/a |

For each of the 20 combinations per platform of precision, transform and tested length from 64 through 16,384, divide the general median by its specialized counterpart and subtract one. A positive difference means the general plan took longer.

| Comparison | Windows median (range) | Ubuntu median (range) |
| --- | ---: | ---: |
| Direct general vs specialized | +0.32% (-1.43% to +1.59%) | +0.25% (-2.44% to +7.13%) |
| General Into vs specialized Into | -0.19% (-5.10% to +2.15%) | +1.33% (-3.55% to +5.60%) |

The largest differences occur in some short transforms. The compact real implementation rebuilds coefficient views on each call. At N = 4 it took 15.0 ns more than specialized on Windows and 7.4 ns more on Ubuntu. This is a reason to keep the cached implementation available. The benchmark cannot isolate the cost of reconstructing views from other generated-code differences.

For complex lengths 4 through 16,384 across both precisions, the unordered pair took less time in every tested case. The median reduction relative to specialized ordered execution was 9.48% on Windows and 11.59% on Ubuntu. These are paired-transform timings. The benefit to a whole statistics workload depends on the other operations it performs.

## Reproduce

Windows and Ubuntu WSL2 on the same Core Ultra 7 258V, logical CPU 2 on each OS, LDC 1.43.0. The driver rotates paths, warms each once and takes 11 timed batches. It checks all natural-order forward bins against the specialized result, verifies round trips within 100 scalar epsilons, checks finite checksums and rejects any thread-local GC byte increase during timed execution. Setup is outside the timers. Timings include dispatch, copying where needed and checksum sampling. The CSV ranges show noise, particularly in WSL. These measurements are from one machine.

From the checkout root on Windows, with L set to the LDC executable and a build directory present:

```powershell
& $L -O3 -enable-inlining -release -boundscheck=on -mcpu=native -preview=dip1000 -i -Isource -Ibenchmarks '-of=build/consolidation.exe' benchmarks/consolidation.d
$process = [System.Diagnostics.Process]::GetCurrentProcess()
$before = $process.ProcessorAffinity
try {
    $process.ProcessorAffinity = 4
    & build/consolidation.exe > build/consolidation-win.csv
} finally {
    $process.ProcessorAffinity = $before
}
```

From Ubuntu with L set to the Linux LDC executable:

```sh
"$L" -O3 -enable-inlining -release -boundscheck=on -mcpu=native -preview=dip1000 -i -Isource -Ibenchmarks -of=build/consolidation-linux benchmarks/consolidation.d
taskset -c 2 build/consolidation-linux > build/consolidation-linux.csv
```
