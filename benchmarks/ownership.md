# FFT specifications and table ownership

[Runnable prototype](ownership.d) · [Windows measurements](results/ownership-win.csv) · [Ubuntu measurements](results/ownership-linux.csv)

This experiment uses the v0.2.0 public API. All proposed names are private to the driver. The core package still needs only Phobos. The experiment keeps the current `forward` and `inverse` verbs so that the comparison changes only preparation and ownership.

## Two questions a caller can answer independently

1. **Who keeps the coefficients alive between calls?** A prepared plan can own them through the GC or reference counting. The caller can instead keep them in a stack buffer, arena or another allocation.
2. **Who provides the result and scratch for this call?** Both the prepared and caller-managed paths below write into supplied buffers. One-shot `rfft` currently allocates the result and prepares the transform too.

This is the distinction behind the mir-stat analogy. `mtimesInto` names result placement. The FFT equivalent of an additional `Into` operation during preparation is `spec.initialize(tables)`. It writes the coefficients into a caller buffer. `spec` itself describes the transform before any coefficient is computed. Workspace contents can change on every call. Initialized tables must stay unchanged.

## A. Direct constructor or separate specification

For a single repeated real transform, the simplest prepared path needs one constructor. This example computes three spectra and reconstructs the input from each. In the prototype `FftRealPlan` aliases today's `GeneralRealPlan`.

```d
auto plan = FftRealPlan!double(22);
auto bins = new Sample[plan.bins];
auto work = new Sample[plan.scratchLength];
double[22] x;
foreach (j; 0 .. 3)
{
    x[] = 0;
    x[j] = 1;
    plan.forward(x[], bins, work);
    plan.inverse(bins, x[], work);
    assert(abs(x[j] - 1) < 1e-12);
}
```

For a fixed memory budget, use the same transform with caller-owned tables. This version also works in an `@safe pure nothrow @nogc` function. An unsupported size gives a zero-length spec. Check it before allocating or executing.

```d
enum spec = FftRealSpec!double(22);
static assert(spec.length == 22);
Sample[spec.tableLength] tables;
Sample[spec.bins] bins;
Sample[spec.scratchLength] work;
double[spec.length] x;
spec.initialize(tables[]);
foreach (j; 0 .. 3)
{
    x[] = 0;
    x[j] = 1;
    spec.forward(tables[], x[], bins[], work[]);
    spec.inverse(tables[], bins[], x[], work[]);
    assert(abs(x[j] - 1) < 1e-12);
}
```

The spec delegates to `GeneralRealPlan!double.requirements(22)`. It stores the real length 22, inner complex length 11 and convolution length 24. From those it derives 52 complex table elements, 12 bins, 24 forward scratch elements and 35 scratch elements for either direction. Tables occupy 832 bytes and scratch for either direction occupies 560 bytes. Changing the allocator changes none of those counts.

## B. Use the specification to choose a table owner

The same descriptor can be passed to an ordinary factory. Only the preparation line changes for GC or RC ownership. In this example the result and scratch are on the stack in both cases.

```d
enum spec = FftRealSpec!double(22);
auto plan = fftPlan(spec); // Or rcFftPlan(spec) with MirRC enabled.
Sample[spec.bins] bins;
Sample[spec.scratchLength] work;
double[spec.length] x;
x[] = 0;
x[3] = 1;
plan.forward(x[], bins[], work[]);
plan.inverse(bins[], x[], work[]);
assert(abs(x[3] - 1) < 1e-12);
```

The custom allocator case has two additional obligations. Check for failure and return the memory to the original allocator. This example is the body of an `@system @nogc` function returning a success flag.

```d
enum spec = FftRealSpec!double(22);
InSituRegion!(spec.tableLength * Sample.sizeof, Sample.alignof) arena;
auto plan = makeFftPlan(arena, spec);
if (!plan.length) return false;
scope(exit) disposeFftPlan(arena, plan);
Sample[spec.bins] bins;
Sample[spec.scratchLength] work;
double[spec.length] x;
x[] = 0;
x[3] = 1;
plan.forward(x[], bins[], work[]);
plan.inverse(bins[], x[], work[]);
return abs(x[3] - 1) < 1e-12;
```

The factory experiment stores one spec and a table owner. Each call borrows the owner's slice and delegates to the spec. It keeps no second set of pointers. Copying the GC or RC plan retains the coefficients. The RC implementation uses an optional Mir `RCArray` and can prepare and execute under `@nogc`. The real and complex tests replace the original plan after copying it and execute the copy. Another test returns an RC copy from its creating function. No RC result array is implied.

The manual prototype disables ordinary copying. This does not prove correct allocator lifetime or prevent the caller from resetting an arena early, overwriting a live handle, or forgetting cleanup. A failed allocation yields an invalid plan. A valid plan can require zero table elements, so only checking for a null pointer would be wrong. The tests exercise `Mallocator`, region exhaustion, reuse after disposal and zero-sized tables. For a public API, the explicit caller-buffer path in A avoids making an allocator-managed handle another type to maintain. The same path accepts an RC owner's slice while that owner is alive.

## What changed in the representation?

Sizes in bytes for 64-bit DMD 2.114.0 and LDC 1.43.0. Object sizes exclude coefficients, RC control data, allocator overhead, scratch and results.

| Transform | Spec | A, direct GC | B, GC | B, RC | B, manual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complex | 16 | 72 | 32 | 24 | 32 |
| Real | 24 | 96 | 40 | 32 | 40 |

The difference comes from caching the coefficient sub-slices in A and reconstructing them in B. Factory syntax does not require a different representation. In particular, a future `fftPlan(spec)` could return the ordinary GC plan. The prototype intentionally uses two representations to measure the tradeoff. The general complex plan also has real operations that the complex layout does not expose. B is not a drop-in replacement for that broader API.

## Warm double real forward times

Median nanoseconds on Windows / Ubuntu (WSL2), same Core Ultra 7 258V, logical CPU 2, LDC 1.43.0. Excludes setup, copying the owner and disposal. Each case rotates four paths through one warm batch and nine timed batches. The driver checks every batch against `rfft` and rejects any increase in thread-local GC bytes. This does not count C heap allocations.

| n | Direct | GC factory | RC factory | Manual factory |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 15.6 / 14.4 | 23.2 / 19.5 | 23.1 / 19.5 | 23.2 / 19.5 |
| 22 | 129.8 / 116.6 | 136.8 / 124.3 | 136.9 / 121.6 | 137.1 / 124.0 |
| 1,024 | 2,283 / 2,351 | 2,300 / 2,385 | 2,263 / 2,341 | 2,276 / 2,369 |
| 16,384 | 51,413 / 53,050 | 52,269 / 53,081 | 50,988 / 53,025 | 51,500 / 53,031 |

The compact wrapper costs several nanoseconds at short lengths. Larger cases have overlapping ranges, including outliers on Windows. These measurements give little reason to replace the existing cached plan for ordinary GC callers. They also give no clear warm execution advantage to one table owner over another.

## Reproduce

Run from the checkout root. For the optional paths, use the source directories of mir-algorithm 3.22.5 and mir-core 1.7.4 in `a` and `c`. The LDC builds emit a deprecation in mir-core for `LLVM_version`. DMD uses `-version=MirRC` instead of `-d-version=MirRC`. Run the checks with and without `-preview=dip1000`. Keep assertions enabled for the ownership tests.

```sh
ldc2 -preview=dip1000 -i -Isource -run benchmarks/ownership.d
ldc2 -preview=dip1000 -i -Isource -I"$a" -I"$c" -d-version=MirRC -run benchmarks/ownership.d
ldc2 -preview=dip1000 -i -Isource -I"$a" -I"$c" -d-version=MirRC -d-version=Measure -O3 -enable-inlining -release -boundscheck=on -mcpu=native -of=build/measure benchmarks/ownership.d
taskset -c 2 build/measure
```

On Windows use the same LDC flags, an explicit `.exe` output path in `build/` and the processor affinity procedure from [the stride study](stride.md#reproduce).
