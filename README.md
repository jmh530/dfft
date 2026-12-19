# dfft

dfft computes one-dimensional Fourier transforms in D. The native implementation uses only Phobos and works with `float`, `double` and `real` at any positive length that fits in memory. It never pads or crops your signal.

This checkout contains the unreleased v0.3.0 API. [Upgrading from v0.2.0?](CHANGELOG.md#migrating-from-v020)

## Try it

From the checkout root, run `dmd -i -Isource -run examples/basic.d` to try the [complete example](examples/basic.d). To use a sibling checkout in your own application, add `"dfft": {"path": "../dfft"}` to the `dependencies` object in `dub.json`.

For a real signal, `rfft` returns the nonnegative frequencies. Pass the original sample count to `irfft` to recover the signal. You need that count because both eight and nine samples produce five frequency bins.

```d
import dfft;
import std.math : isClose;
import std.stdio : writeln;

void main() @safe
{
    double[4] x = [1, 2, 3, 4];
    auto bins = rfft(x[]);
    writeln(bins); // [10+0i, -2+2i, -2+0i]
    auto restored = irfft(bins, x.length);
    foreach (i, value; restored)
        assert(isClose(value, x[i], 1e-12, 1e-12));
}
```

The first bin is the sum of the samples (the DC component). The remaining bins represent increasing frequencies. A round trip can introduce small rounding errors, so the example compares values with a tolerance.

| Input | Forward transform | Inverse transform | Number of bins |
| --- | --- | --- | --- |
| Real samples | `rfft(x)` | `irfft(bins, n)` | `n / 2 + 1` with integer division |
| Complex samples | `fft(x)` | `ifft(bins)` | `n` |

All four calls preserve the input. `Sample` is shorthand for `std.complex.Complex!double`. Use `Complex!float` for single-precision complex samples. If you also import `std.numeric`, qualify calls such as `dfft.fft(x)`.

## Where to go next

Start with the [usage guide and comparison tables](docs/usage.md) to choose a transform, compare storage options or look up a function by name.

- [Reuse a plan and buffers](#reuse-storage-at-arbitrary-lengths) for repeated transforms.
- [Choose a precision](docs/usage.md#choose-a-precision) and check whether D's `real` gives you more precision than `double` on your target.
- [Choose a result type](#choose-the-result-and-workspace) for fixed arrays, slices or custom allocators.
- [Handle errors](docs/errors.md) with exceptions or status codes.
- [Supply your own storage](docs/storage.md) for coefficient tables and temporary buffers.
- [Use Mir slices and reference-counted arrays](docs/mir.md) with the optional Mir adapter.
- [Select an external FFT implementation](#external-backends) for a prepared plan.
- [Run the tests](#run-the-regression-suite) or try the [signal processing examples](#signal-and-statistics-examples).

## Reuse storage at arbitrary lengths

If you process many signals of the same length, create a plan once. It stores the coefficients used by the FFT. Allocate the output and a temporary buffer (scratch) once too. The loop below transforms three signals without allocating again.

Use `FftRealPlan!double` for real samples or `FftComplexPlan!double` for complex samples. Substitute `float` or `real` to match your sample type. The plan chooses an algorithm for the length you give it.

```d
import dfft;
import std.math : abs;

int main() @safe
{
    enum n = 22;
    auto plan = FftRealPlan!double(n);
    auto bins = new Sample[plan.bins];
    auto scratch = new Sample[plan.scratchLength];
    double[n] x;
    foreach (j; 0 .. 3)
    {
        x[] = 0;
        x[j] = 1;
        plan.rfftInto(x, bins, scratch);
        plan.irfftInto(bins, x, scratch);
        assert(abs(x[j] - 1) < 1e-12);
    }
    return 0;
}
```

### How much scratch do I need?

Count workspace in `Complex!T` elements. For example, a double-precision plan with `scratchLength == 4` needs four `Sample` values. A workspace for a one-off call includes tables and scratch. A plan already holds the tables. If you reuse one buffer for the forward and inverse calls, size it for the inverse. Pass `null` when the required count is zero. Omitting the workspace argument lets dfft allocate temporary storage.

| Transform | One-off workspace | Real plan scratch | Complex plan scratch |
| --- | --- | --- | --- |
| `fftInto`, `ifftInto` | `fftWorkspaceLength!T(n)` | Unsupported | `plan.scratchLength` |
| `rfftInto` | `rfftWorkspaceLength!T(n)` | `plan.forwardScratchLength` | `plan.realScratchLength` |
| `irfftInto` | `irfftWorkspaceLength!T(n)` | `plan.scratchLength` | `plan.realScratchLength` |

One-off workspace queries return `size_t.max` for invalid or overflowing lengths. A singleton needs zero. For repeated real transforms, [the real plan](examples/packed.d) packs even inputs into a half-length complex transform and handles odd inputs at full length.

### Use a complex plan for real data

A [complex plan](examples/general.d) can also reuse its full-length coefficients for real data. Use `plan.realBins` and `plan.realScratchLength` for both real operations on this plan. Its `plan.bins` always equals the full complex length.

For eight real samples, a real plan needs zero scratch elements for the forward transform and four for the inverse. A complex plan needs eight for either real transform, even though its complex transforms need zero.

```d
import dfft;
import std.math : abs;

int main() @safe
{
    auto plan = FftComplexPlan!double(8);
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    auto bins = new Sample[plan.realBins];
    auto work = new Sample[plan.realScratchLength];
    plan.rfftInto(x, bins, work);
    double[8] back;
    plan.irfftInto(bins, back, work);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);
    return 0;
}
```

### How dfft chooses an algorithm

The native plans and one-off functions choose the same algorithm for a given transform. For even real signals, the native real plan and one-off functions first pack pairs of samples into a complex signal of half the length.

| Complex transform length | Algorithm |
| --- | --- |
| Power of two | Radix 2 |
| Other lengths with prime factors drawn from 2, 3, 5 and 7 | Mixed radix |
| All other lengths | Bluestein's algorithm |

## Choose the result and workspace

| Operation | One-off | With a plan |
| --- | --- | --- |
| Fixed result for `double[8] x` | `rfft(x)` | `plan.rfft(x)` |
| New GC result for a slice | `rfft(x[])` | `plan.rfft(x[])` |
| Phobos allocator | `makeRfft(allocator, x)` | `plan.makeRfft(allocator, x)` |
| Optional Mir `RCArray` result | `rcRfft(x)` | `plan.rcRfft(x)` |
| Existing destination | `rfftInto(x, bins)` | `plan.rfftInto(x, bins)` |
| All temporary storage supplied | `rfftInto(x, bins, work)` | `plan.rfftInto(x, bins, scratch)` |

The same forms exist for `fft`, `ifft` and `irfft`. For an allocating real inverse, use `irfft(bins, n)` or `plan.irfft(bins)`. The plan knows the original length. For `irfftInto`, the output length specifies the sample count.

With `double[8] x`, both `rfft(x)` and `plan.rfft(x)` return `Sample[5]`. A dynamic array or a slice of a fixed array produces `Sample[]`. If `x` is already dynamic, just pass `x`. The complex transforms `fft` and `ifft` follow the same rule and keep the input length.

For five fixed bins, `irfft!8(bins)` and `plan.irfft!8(bins)` return `double[8]`. Omit the template argument on a plan to get a dynamic result, even with fixed bins. The plan checks the requested length at runtime and throws on a mismatch, including when two lengths have the same bin count.

Fixed results use local storage for up to 32 KiB of temporary workspace and the GC above that limit. One-off calls count tables and scratch together. Prepared calls count only scratch. The limit excludes input and result arrays. Native `try` transforms with explicit workspace guarantee `nothrow @nogc` execution.

The [fixed array and Mallocator example](examples/results.d) shows both round trips. `makeFft`, `makeIfft`, `makeRfft` and `makeIrfft` request the result first, then one temporary buffer if needed. A plan already owns its tables, so it only needs temporary storage for scratch. Each call releases temporary storage before returning. Dispose the result with the same allocator. Invalid dimensions or short allocations throw `FftException`.

### Check for errors

Ordinary native calls throw `FftException` on invalid input. Use `tryRfft(x)` to get a status and a result, or `plan.tryRfftInto(x, bins, scratch)` to get a status and write into an existing array. Compare the status with `FftStatus.success`. A validation failure leaves the destination unchanged.

See [error handling and result ownership](docs/errors.md) for complete examples, including custom allocators.

### Plan memory without allocating

Call `FftRealPlan!T.requirements(n)` or `FftComplexPlan!T.requirements(n)` to get a specification. Check `spec.length != 0` before using the counts. You can [supply the tables yourself](docs/storage.md) or [choose a table owner](docs/errors.md#choose-who-owns-the-coefficient-tables).

### Mir buffers

Add `mir-algorithm` to your application and import both `dfft` and `dfft_mir`. Use `rfft` on a contiguous Mir vector for a native array or `rcRfft` for a reference-counted result. See [using dfft with Mir](docs/mir.md) for examples.

## Powers of two and unordered transforms

```d
import dfft;

int main() @safe
{
    auto plan = FftComplexPlan!double(1024);
    Sample[1024] a, b;
    a[] = Sample(1, 0);
    plan.fftInto(a, b, null); // preserves a
    plan.ifftInto(b, b, null); // in place
    assert(a == b);
    return 0;
}
```

Copies of GC plans share read-only coefficients. Custom plans follow the table owner's copy and move semantics. Use separate mutable buffers per concurrent call and share an [immutable plan](examples/shared.d). No call retains sample storage.

The forward sum uses exp(−2πijk/n) with DC first. Inversion uses the opposite sign and divides by n. A real spectrum has `floor(n/2)+1` bins. Negative frequencies follow by conjugation. The real inverse ignores the imaginary part of the first bin. It also ignores the imaginary part of the last bin for even lengths only. For powers of two, complex transforms and packed real forward transforms need zero scratch. A packed real inverse needs `floor(n/2)` complex elements.

Use `FftComplexPlan!T.supports(n)` or `FftRealPlan!T.supports(n)` to check a runtime length before constructing a plan. See [how to check for errors](docs/errors.md#check-for-errors) for each allocation policy. There is no implicit padding, cropping or range conversion.

### Experimental unordered transforms

If `plan.hasUnordered` is true, use `plan.fftUnordered(buffer)` and `plan.ifftUnordered(buffer)` as a matched pair for convolution or power computations that never index by frequency. Both return false without writing for unsupported lengths or a wrong buffer size. Never serialize that bin order or mix it with ordinary bins.

## External backends

Both plan types support external FFT implementations that return bins in natural frequency order. Your application supplies the kernel and links any libraries it uses. The optional unordered operations remain experimental.

Select a complex kernel with the second template argument of either plan. The [runnable example](examples/backend.d) implements a small direct DFT and compares it with the native FFT. With its `Direct` kernel, `FftComplexPlan!(double, Direct)(8)` and `FftRealPlan!(double, Direct)(8)` support the same prepared calls as native plans. Multiple kernel types can coexist. One-off transforms and plans without a backend argument always use the native algorithms.

Use `Plan.supports(n)` before construction or check `Plan.tryCreate(n).status`. Check `Plan.inPlace` on complex plans before reusing the same input and output. An out-of-place kernel rejects identical buffers with `FftStatus.overlap`. Partial overlap is always invalid. The checks run in release builds.

| Prepared transform | Caller scratch in complex elements |
| --- | --- |
| External complex FFT or inverse | Zero. The kernel manages its own internal storage. |
| Real FFT or inverse through either external plan | N for an in-place kernel, otherwise 2 × N |

The real adapter uses a full-length complex transform and returns the same half spectrum as the native real plan. Query `scratchLength` on a real plan or `realScratchLength` on a complex plan. External backends manage their own coefficients. Only native plans expose `requirements` and `spec` or let you supply tables through `prepareFft`.

### Implement a kernel

Choose a kernel that supports the plan's scalar type. For `real`, verify that the external library's precision, storage size and alignment match the D type before passing buffers across a language boundary.

Provide a type with the following members for `Z = Complex!T`.

- `static bool supports(size_t n) @safe pure nothrow @nogc` and a constructor taking a supported positive length.
- `enum inPlace` indicating whether the kernel accepts identical input and output.
- `void execute(bool inverse)(scope const(Z)[] input, scope Z[] output) const`. Compute unscaled sums in natural order with a negative exponent for forward and a positive exponent for inverse. Preserve disjoint input. The adapter applies inverse scaling once.
- Optionally, `void unordered(bool inverse)(scope Z[] buffer) const` for a matched pair of unscaled transforms in a private bin order.

#### Error handling

The kernel borrows both length-N slices only for the duration of the call. Returning normally means the transform succeeded. Check foreign status codes inside the kernel and throw on failure. dfft rejects non-void execution methods at compile time. A `try` call reports dfft validation failures before execution. Backend exceptions propagate and a failing kernel may already have written to its destination.

#### Storage and ownership

The constructor receives only the length. To set a thread count or another planning option at compile time, make it a template argument of your kernel. Internal workspace belongs to the kernel, which may allocate during execution. Caller scratch for the real adapter holds complex samples and bins. Only share a plan across threads if the kernel supports concurrent execution.

Plan construction and `tryCreate` initialize the kernel directly. A kernel owning a unique handle can disable copying and assignment. On success, `result.orThrow()` transfers a move-only plan and resets the status. It copies a copyable plan, so a kernel with an `@system` copy operation makes that call `@system` too. Use `result.value` directly after checking the status to avoid a copy.

The kernel must release its resources across supported copies and moves and clean up partial allocations if setup throws. Execution attributes such as `@safe`, `pure`, `nothrow` and `@nogc` depend on the kernel.

The lower-level `dfft_backend.BackendPlan` adapter remains independently usable with its `forward` and `inverse` interface. Its buffer preconditions use D contracts. Use the two-plan API for validation in release builds.

## Signal and statistics examples

- [One-sided periodogram](examples/periodogram.d) reuses a forward-only workspace and checks the power in the last bin for both odd and even sample counts.
- [Histogram smoothing](examples/smoothing.d) uses zero padding to keep both tails of a linear convolution. It converts probability mass to density and checks the integral.

Run either example from the package root with DMD, for example `dmd -i -Isource -run examples/periodogram.d`.

## Run the regression suite

Run `dub build` and `dub test` for a quick check of the native package.

From the repository root, pass one or more compiler names or quoted executable paths to the [test runner](tests/run.d). For example, with both compilers on PATH run

```sh
dmd -run tests/run.d dmd ldc2
```

Run the optional Mir suite separately with the two source directories followed by one or more compilers. It checks contiguous buffers, reference-counted results and the Mir Ddoc example with DIP1000.

```sh
dmd -run tests/run.d --mir ../mir-algorithm/source ../mir-core/source dmd ldc2
```

The suite repeats the buffer tests twice. The DIP1008 run exercises throwing calls in `@nogc` code. The optimized run enables inlining and keeps assertions on to check that a successful transform still reports success after a length error is caught.

The native suite runs the unit tests with default settings and with `-preview=dip1000`. It keeps DIP1000 enabled for [allocation and ownership tests](tests/allocation.d), [release-mode buffer checks](tests/checked.d), [fixed-result stack checks](tests/fixed_stack.d), the optimized [direct DFT comparison](tests/sweep.d) and every D program in `examples/`. Both suites stop at the first failure with a nonzero exit status.

The comparison checks every real and complex forward bin and the normalized round trip for lengths 1 through 513 with `float`, `double` and `real`. It reports the largest forward error divided by length and the largest absolute round-trip error. Both must stay below 100 times the scalar type's epsilon for these signals.

The unit tests check that initializing caller-owned tables and reusing plans and specifications leave the current thread's GC allocation count unchanged. This counter excludes C heap allocations. The [allocator example](examples/allocators.d) also exhausts a small region during setup and verifies that a subsequent transform can reuse the space.

## Local investigations

Keep investigation files outside the dfft repository. Use a sibling folder such as `../dfft-investigations/` for research notes, exploratory scripts, benchmark results and third-party comparisons.

When an investigation uncovers a bug, add a focused regression test in `tests/` alongside the fix. Document any change in how people use the library. The build and tests must work without the investigations folder.

## Status and provenance

Codex generated the standalone implementation under the direction of [John Michael Hall](https://github.com/jmh530). Contributors license their original dfft contributions under [BSD-3-Clause](LICENSE) to the extent they hold copyright in them. The extracted FFT kernel retains the CmdStanD contributors’ copyright notice.

The original CmdStanD bulk ESS commits used Phobos. The double-precision kernel came from the uncommitted `feature/tail-ess` worktree based on `77c4041`. The standalone extraction added natural ordering and inverse scaling.

The source archive includes the library, guides, tests and examples. Local benchmark studies and third-party FFT adapters are outside this distribution.
