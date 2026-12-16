# dfft

One-dimensional Fourier transforms for D. The core uses Phobos only. The library accepts **any positive transform length** that fits the required storage and preserves `float` or `double` precision.

This checkout contains the [unreleased two-plan API](CHANGELOG.md). Use `FftComplexPlan!T` for full complex transforms and `FftRealPlan!T` for real signals. Both choose the algorithm from the length. Their pointer-free specifications are `FftComplexSpec!T` and `FftRealSpec!T`. The external backend adapter and unordered operations are experimental.

## Try it

```d
import dfft;
import std.stdio : writeln;

void main() @safe
{
    double[4] x = [1, 2, 3, 4];
    auto bins = rfft(x[]);
    writeln(bins); // [10+0i, -2+2i, -2+0i]
    assert(irfft(bins, x.length) == x[]);
}
```

Use `fft` and `ifft` on slices of `std.complex.Complex!T` for full spectra. All four functions preserve their inputs. Qualify names with `dfft.` if you also import `std.numeric`.

Run `dub build` and `dub test` from this directory. See the [complete example](examples/basic.d). To use this checkout from a sibling package, add `"dependencies": {"dfft": {"path": "../dfft"}}` to its dub.json.

## Choose the result and workspace

| Operation | One-off | Reuse initialized coefficients |
| --- | --- | --- |
| Fixed result for `double[8] x` | `rfft(x)` | `plan.rfft(x)` |
| New GC result for a slice | `rfft(x[])` | `plan.rfft(x[])` |
| Phobos allocator | `makeRfft(allocator, x)` | `plan.makeRfft(allocator, x)` |
| Optional Mir `RCArray` result | `rcRfft(x)` | `plan.rcRfft(x)` |
| Existing destination | `rfftInto(x, bins)` | `plan.rfftInto(x, bins)` |
| All temporary storage supplied | `rfftInto(x, bins, work)` | `plan.rfftInto(x, bins, scratch)` |

The same forms exist for `fft`, `ifft` and `irfft`. For an allocating real inverse, use `irfft(bins, n)` or `plan.irfft(bins)`. The plan knows the original length. For `irfftInto`, the output length specifies the sample count. Both eight and nine samples produce five nonnegative bins.

With `double[8] x`, both `rfft(x)` and `plan.rfft(x)` return `Sample[5]`. A dynamic array or a slice of a fixed array produces `Sample[]`. If `x` is already dynamic, just pass `x`. The complex transforms `fft` and `ifft` follow the same rule and keep the input length.

For five fixed bins, `irfft!8(bins)` and `plan.irfft!8(bins)` return `double[8]`. Omit the template argument on a plan to get a dynamic result, even with fixed bins. The plan checks the requested length at runtime and throws on a mismatch, including when two lengths have the same bin count.

Fixed results use local storage for up to 32 KiB of temporary workspace and the GC above that limit. One-off calls count tables and scratch together. Prepared calls count only scratch. The limit excludes input and result arrays. Use explicit-workspace `Into` calls for guaranteed `@nogc` execution.

The [fixed array and Mallocator example](examples/results.d) shows both round trips. `makeFft`, `makeIfft`, `makeRfft` and `makeIrfft` request the result first, then one temporary buffer if needed. With a plan only scratch is temporary. Each call releases temporary storage before returning. Dispose the result with the same allocator. Invalid dimensions or short allocations return null, and allocator exceptions propagate.

For a custom table owner, pass a storage type or factory to `prepareFft!Owner(FftRealPlan!double.requirements(n))`. Check the returned plan's `length` for zero before use. The factory receives a complex element count. The plan borrows a fresh slice on each call so inline storage can move safely. See the [inline and move-only C heap owners](tests/allocation.d). For existing buffers, use the specification directly as shown below.

The `Into` calls return false on invalid dimensions, insufficient workspace or prohibited overlap, leaving the destination unchanged. Check the return value before using the result. Keep all buffers disjoint except that complex transforms allow identical input and output for in-place execution. Omit workspace to permit GC allocation. Pass an explicit buffer or `null` for allocation-free execution. Explicit `null` means zero available elements.

### Mir buffers

Add `mir-algorithm` to the calling project and import both `dfft` and `dfft_mir`. Pass an `RCArray` or a contiguous one-dimensional Mir slice directly to the one-off and prepared transforms. The adapter borrows the underlying array for the call. Strided views and higher-dimensional slices are unsupported.

The operation determines who owns the result. For Mir inputs, `rfft` returns a native GC array, `makeRfft` returns a native array owned by the supplied allocator, and `rcRfft` returns reference-counted storage. With `rfftInto`, mix native and Mir buffers for input, destination and workspace. The other three transforms follow the same rules.

```d
import dfft;
import dfft_mir;
import mir.ndslice.allocation : rcslice;
import mir.rc.array : RCArray;
import std.exception : enforce;
import std.math : abs;

void main() @safe
{
    auto x = rcslice!double(7);
    foreach (i; 0 .. x.length) x[i] = i + 1;
    auto bins = rfft(x);
    static assert(is(typeof(bins) == Sample[]));
    auto back = irfft(bins, x.length);

    auto plan = FftRealPlan!double(x.length);
    auto half = RCArray!Sample(plan.bins);
    auto scratch = rcslice!Sample(plan.scratchLength);
    double[7] restored;
    enforce(plan.rfftInto(x, half, scratch));
    enforce(plan.irfftInto(half, restored, scratch));
    foreach (i, v; restored)
    {
        assert(abs(v - x[i]) < 1e-12);
        assert(abs(back[i] - x[i]) < 1e-12);
    }
}
```

### Reference-counted results

**All four RC transforms return an `RCArray`**, whether you pass a native array, an `RCArray`, a Mir slice or an RC slice. This also applies to prepared calls. Add `mir-algorithm` to the calling project and import `dfft` and `dfft_mir`.

| One-off | Prepared | Result for precision `T` and signal length `n` |
| --- | --- | --- |
| `rcFft(x)` | `plan.rcFft(x)` | `RCArray!(Complex!T)` of `n` complex bins |
| `rcIfft(bins)` | `plan.rcIfft(bins)` | `RCArray!(Complex!T)` of `n` complex samples |
| `rcRfft(x)` | `plan.rcRfft(x)` | `RCArray!(Complex!T)` of `n / 2 + 1` complex bins |
| `rcIrfft(bins, n)` | `plan.rcIrfft(bins)` | `RCArray!T` of `n` real samples |

Invalid lengths return an empty owner. Check `length` before indexing or slicing. Each call uses reference counting for the result and any temporary storage. The examples use `@nogc` and still allocate reference-counted memory. For repeated calls with no allocations, reuse buffers with the explicit-workspace `Into` operations above.

#### Round trip from a Mir slice

Pass the result directly to the inverse. For one-off real transforms, keep the original length because seven and six samples both produce four bins.

```d
import dfft;
import dfft_mir;
import mir.ndslice.allocation : rcslice;
import mir.rc.array : RCArray;
import std.math : abs;

void main() @safe @nogc
{
    auto x = rcslice!double(7);
    foreach (i; 0 .. x.length) x[i] = i + 1;
    auto bins = rcRfft(x);
    static assert(is(typeof(bins) == RCArray!Sample));
    assert(bins.length == 4);
    auto back = rcIrfft(bins, x.length);
    static assert(is(typeof(back) == RCArray!double));
    assert(back.length == x.length);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);
}
```

#### Keep an owner or borrow its data

| Expression | What you get | Lifetime |
| --- | --- | --- |
| `bins` | The RCArray | A copy shares ownership |
| `bins.asSlice` | A Mir RC slice | Retains the allocation |
| `bins.asSlice[1 .. $]` | A Mir RC slice excluding DC | Retains the entire allocation |
| `bins[]` | A native D slice | Borrows the data while an owner is alive |

All four forms share the same elements. **Never return `bins[]` if the last owner goes out of scope on return.** The compiler can accept this even in `@safe` code. Return `bins` or `bins.asSlice` to keep the data alive.

If you previously relied on a Mir input producing a slice, change `rcRfft(x)[1 .. $]` to `rcRfft(x).asSlice[1 .. $]` for valid inputs. The following function checks the length first.

```d
import dfft;
import dfft_mir;
import std.math : abs;

auto withoutDC(scope const(double)[] x) @safe @nogc
{
    auto bins = rcRfft(x);
    auto view = bins.asSlice;
    if (!view.length) return view;
    return view[1 .. $]; // Keeps the allocation alive after bins goes out of scope.
}

void main() @safe @nogc
{
    double[4] x = [1, 0, 0, 0];
    auto positive = withoutDC(x);
    assert(positive.length == 2);
    foreach (v; positive) assert(abs(v.re - 1) < 1e-12);
}
```

#### Reuse a plan and borrow a native array

Choose the plan's coefficient storage separately with `prepareFft`. Here the plan remembers the real signal length, and `back` owns the data during the loop over `back[]`.

```d
import dfft;
import dfft_mir;
import mir.rc.array : RCArray;
import std.math : abs;

void main() @safe @nogc
{
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    auto spec = FftRealPlan!double.requirements(x.length);
    auto plan = prepareFft!RCArray(spec);
    assert(plan.length == 8);
    auto bins = plan.rcRfft(x);
    assert(bins.length == 5);
    auto back = plan.rcIrfft(bins);
    assert(back.length == x.length);
    foreach (i, v; back[]) assert(abs(v - x[i]) < 1e-12);
}
```

#### Complex transforms with an RC slice of coefficients

Even when the plan stores its coefficients in an RC slice, both results are RCArrays. Use `.asSlice` to pass the spectrum to code that expects a Mir vector.

```d
import dfft;
import dfft_mir;
import mir.ndslice.allocation : rcslice;
import mir.rc.array : RCArray;
import std.complex : Complex, abs;

void main() @safe @nogc
{
    alias Z = Complex!float;
    Z[3] x = [Z(1, 2), Z(0, -1), Z(3, 0)];
    auto plan = prepareFft!rcslice(FftComplexPlan!float.requirements(x.length));
    assert(plan.length == x.length);
    auto bins = plan.rcFft(x);
    static assert(is(typeof(bins) == RCArray!Z));
    auto back = plan.rcIfft(bins.asSlice);
    assert(back.length == x.length);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-5);
}
```

See the optional tests for [Mir buffers and custom allocators](tests/mir_buffers.d) and [reference-counted tables and results](tests/mir_results.d).

## Reuse storage at arbitrary lengths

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
        if (!plan.rfftInto(x, bins, scratch)) return 1;
        if (!plan.irfftInto(bins, x, scratch)) return 1;
        assert(abs(x[j] - 1) < 1e-12);
    }
    return 0;
}
```

All counts below are in `Complex!T` elements. A workspace for a one-off call includes tables and scratch. A plan already holds the tables. Use the inverse requirement for a buffer shared by sequential forward and inverse calls.

| Transform | One-off workspace | Real plan scratch | Complex plan scratch |
| --- | --- | --- | --- |
| `fftInto`, `ifftInto` | `fftWorkspaceLength!T(n)` | Unsupported | `plan.scratchLength` |
| `rfftInto` | `rfftWorkspaceLength!T(n)` | `plan.forwardScratchLength` | `plan.realScratchLength` |
| `irfftInto` | `irfftWorkspaceLength!T(n)` | `plan.scratchLength` | `plan.realScratchLength` |

One-off workspace queries return `size_t.max` for invalid or overflowing lengths. A singleton needs zero. For repeated real transforms, [the real plan](examples/packed.d) packs even inputs into a half-length complex transform and handles odd inputs at full length.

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
    if (!plan.rfftInto(x, bins, work)) return 1;
    double[8] back;
    if (!plan.irfftInto(bins, back, work)) return 1;
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);
    return 0;
}
```

Changing the table owner preserves these queries and operations. Use `plan.spec` to retrieve the pointer-free requirements from an existing plan. For example, `prepareFft!RCArray(plan.spec)` builds a new plan with separately initialized RC tables. A complex plan also supports the same unordered pair whenever `plan.hasUnordered` is true.

The native implementation uses radix two for powers of two, mixed radix for other lengths with prime factors drawn from 2, 3, 5 and 7, and Bluestein convolution otherwise. The one-off functions select the same algorithms and automatically use the packed real path for every even length.

## Plan memory without allocating

Both native plan types provide `requirements(n)`. Use it to budget memory before constructing a plan or to supply every buffer yourself. It works at compile time and at runtime. Check `layout.length != 0` for a supported size. A valid transform can have zero table or scratch elements.

```d
import dfft;

void main() @safe pure nothrow @nogc
{
    enum layout = FftRealPlan!double.requirements(22);
    static assert(layout.length == 22);
    Sample[layout.tableLength] tables;
    Sample[layout.scratchLength] work;
    Sample[layout.bins] bins;
    double[layout.length] x;
    x[] = 0;
    x[1] = 1;

    layout.initialize(tables[]);
    layout.forward(tables[], x[], bins[], work[]);
    layout.inverse(tables[], bins[], x[], work[]);
    assert(x[1] > 0.999999999999);
}
```

The layout holds sizes only. Initialize the tables once, then pass them unchanged to each transform. Each call borrows disjoint slices. The caller owns their memory and can release it after the last use. A copied layout keeps no pointers into those buffers. Count `tableLength`, `bins`, `forwardScratchLength` and `scratchLength` in `Complex!T` elements. The last count is sufficient for both directions. At n = 22 the example needs 52 table elements, 12 bins and 35 scratch elements, or 24 scratch elements for forward only.

For complex data use `FftComplexPlan!T.requirements(n)`, then `layout.forward(tables, buffer, work)` and `layout.inverse(tables, buffer, work)` in place. `FftComplexSpec.bins` counts all n complex bins. On the owning `FftComplexPlan`, use `plan.bins` for complex transforms and `plan.realBins` for the half spectrum. For example, at n = 8 the complex buffer holds 8 values and the real transform produces 5 bins.

### Choose how to allocate

For repeated transforms at one length, start with a GC-managed plan and allocate the buffers once. If you need control over table storage too, use a layout. Each example calls the FFT from an `@nogc` function.

| Storage choice | Runnable example |
| --- | --- |
| GC-managed plan and buffers | [Reuse one real plan across frames](examples/packed.d) or [allocate only forward scratch](examples/periodogram.d) |
| Small fixed-size stack arrays | [Compute counts at compile time and keep setup and execution `@nogc`](examples/storage.d) |
| Phobos `std.experimental.allocator` | [Pass either `Mallocator.instance` or an `InSituRegion` to the same complex FFT helper](examples/allocators.d) |
| C `malloc` and `free` | [Allocate real and complex arrays separately](examples/malloc.d) or [split one allocation for a complex FFT](examples/allocators.d) |
| Existing buffers shared across lengths | [Size each buffer once and rebuild tables when the length changes](examples/workspace.d) |

For several lengths, take the maximum of **each** count across the layouts. A shorter transform can need more scratch than a longer power of two.

Run any example from the repository root with DMD or LDC.

```sh
dmd -i -Isource -run examples/malloc.d
ldc2 -i -Isource -run examples/allocators.d
```

## Powers of two and unordered transforms

```d
import dfft;

int main() @safe
{
    auto plan = FftComplexPlan!double(1024);
    Sample[1024] a, b;
    a[] = Sample(1, 0);
    if (!plan.fftInto(a, b, null)) return 1; // preserves a
    if (!plan.ifftInto(b, b, null)) return 1; // in place
    assert(a == b);
    return 0;
}
```

`Sample` aliases `Complex!double`. Use `FftComplexPlan!float` or `FftRealPlan!float` for single precision. Plan copies share read-only coefficients. Use separate mutable buffers per concurrent call and share an [immutable plan](examples/shared.d). No call retains sample storage.

The forward sum uses exp(−2πijk/n) with DC first. Inversion uses the opposite sign and divides by n. A real spectrum has `floor(n/2)+1` bins. Negative frequencies follow by conjugation. Imaginary DC and Nyquist components are ignored on inverse. For powers of two, complex transforms and packed real forward transforms need zero scratch. A packed real inverse needs `floor(n/2)` complex elements.

Check `FftComplexPlan!T.supports(n)` or `FftRealPlan!T.supports(n)` before constructing a plan for a runtime length. Unsupported lengths and invalid shapes in allocating calls throw `Exception`. The low-level specification operations have preconditions which may be unchecked in release builds. There is no implicit padding, cropping or range conversion.

If `plan.hasUnordered` is true, use `plan.fftUnordered(buffer)` and `plan.ifftUnordered(buffer)` as a matched pair for convolution or power computations that never index by frequency. Both return false without writing for unsupported lengths or a wrong buffer size. Never serialize that bin order or mix it with ordinary bins. The optional `dfft_backend.BackendPlan!(T, Backend)` adapter handles custom kernels under their own constraints.

## Signal and statistics examples

- [One-sided periodogram](examples/periodogram.d) reuses a forward-only workspace and checks the power in the last bin for both odd and even sample counts.
- [Histogram smoothing](examples/smoothing.d) uses zero padding to keep both tails of a linear convolution. It converts probability mass to density and checks the integral.

Run either example from the package root with DMD, for example `dmd -i -Isource -run examples/periodogram.d`.

## Run the regression suite

From the repository root, pass one or more compiler names or quoted executable paths to the [test runner](tests/run.d). For example, with both compilers on PATH run

```sh
dmd -run tests/run.d dmd ldc2
```

For each compiler the runner executes the unit tests with default settings and with `-preview=dip1000`. It keeps DIP1000 enabled for the [release-mode buffer checks](tests/checked.d), the optimized [direct DFT comparison](tests/sweep.d) and every D program in `examples/`. The first failed build or check stops the run with a nonzero exit status.

The comparison checks every real and complex forward bin and the normalized round trip for lengths 1 through 513 in both precisions. It reports the largest forward error divided by length and the largest absolute round-trip error. Both must stay below 100 times the scalar type's epsilon for these signals.

The unit tests check that initializing caller-owned tables and reusing plans and layouts leave the current thread's GC allocation count unchanged. This counter excludes C heap allocations. The [allocator example](examples/allocators.d) also exhausts a small region during setup and verifies that a subsequent transform can reuse the space.

## Status and provenance

Codex generated the standalone implementation under the direction of [John Michael Hall](https://github.com/jmh530). Contributors license their original dfft contributions under [BSD-3-Clause](LICENSE) to the extent they hold copyright in them. The extracted FFT kernel retains the CmdStanD contributors’ copyright notice.

The original CmdStanD bulk ESS commits used Phobos. The double-precision kernel came from the uncommitted `feature/tail-ess` worktree based on `77c4041`. The standalone extraction added natural ordering and inverse scaling.

The native source archive includes the library, tests and examples. In a full repository checkout, `notes/decisions.md` links to the design history, benchmark studies and external experiments.
