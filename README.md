# dfft

One-dimensional Fourier transforms for D. The core uses Phobos only. The library accepts **any positive transform length** that fits the required storage and preserves `float` or `double` precision.

This checkout contains the unreleased two-plan API. See [Migrating from v0.2.0](CHANGELOG.md#migrating-from-v020). Use `FftComplexPlan!T` for full complex transforms and `FftRealPlan!T` for real signals. Both choose the algorithm from the length. Their pointer-free specifications are `FftComplexSpec!T` and `FftRealSpec!T`. Both plans support [external backends](#external-backends). Unordered operations remain experimental.

## Try it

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

Floating-point round trips can introduce small rounding errors. This example uses relative and absolute tolerances of `1e-12` for these double-precision samples.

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

Fixed results use local storage for up to 32 KiB of temporary workspace and the GC above that limit. One-off calls count tables and scratch together. Prepared calls count only scratch. The limit excludes input and result arrays. Native `try` transforms with explicit workspace guarantee `nothrow @nogc` execution.

The [fixed array and Mallocator example](examples/results.d) shows both round trips. `makeFft`, `makeIfft`, `makeRfft` and `makeIrfft` request the result first, then one temporary buffer if needed. With a plan only scratch is temporary. Each call releases temporary storage before returning. Dispose the result with the same allocator. Invalid dimensions or short allocations throw `FftException`.

### Create or prepare a plan

Start with a sample count for GC-owned tables. Use `FftRealPlan!double(n)` or `FftComplexPlan!double(n)` to throw on invalid input. Use the same type's `tryCreate(n)` to check the status in `nothrow` code.

```d
import dfft;
import std.math : abs;

int main() @safe nothrow
{
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    auto created = FftRealPlan!double.tryCreate(x.length);
    if (created.status != FftStatus.success) return 1;
    auto bins = created.value.tryRfft(x);
    if (bins.status != FftStatus.success) return 1;
    auto back = created.value.tryIrfft!8(bins.value);
    if (back.status != FftStatus.success) return 1;
    foreach (i, v; back.value)
        if (!(abs(v - x[i]) < 1e-12)) return 1;
    return 0;
}
```

Start with a specification when you already queried the storage requirements or want to choose a table owner. `prepareFft(spec)` and `tryPrepareFft(spec)` use GC-owned tables by default. Pass a storage type or factory as in `tryPrepareFft!RCArray(spec)` to change the owner. The factory receives a complex element count. Both calls propagate exceptions from the owner. The `try` variant can be `nothrow @nogc` when the owner permits it.

An unsupported sample count gives `unsupportedLength` from `tryCreate`. A zero-length specification gives `invalidPlan` from `tryPrepareFft` before the factory runs. An owner with too few elements gives `insufficientTables`. A plan for one sample is valid even when it needs no tables.

The plan borrows a fresh slice on each call so inline storage can move safely. For a move-only owner, use `result.value` directly after checking the status. Calling `result.orThrow()` on a successful move-only result transfers the plan and resets the status to `uninitialized`. See the [inline and C heap owners](tests/allocation.d). For buffers you already own, use the specification directly as shown below.

### Check a returned array

The allocating `try` calls return `FftResult!R`, where `R` is the ordinary result type. The compiler rejects an ignored result. Use `result.status` to handle failures directly or `result.orThrow()` to return the value and throw `FftException` on failure. Calling `orThrow()` on a custom allocation leaves disposal with the caller.

Use `tryFft`, `tryIfft`, `tryRfft` or `tryIrfft` to handle validation errors in `nothrow` code. Check `result.status` before reading `result.value`. The value has the same type and storage policy as the ordinary call. On failure it is `null` for dynamic arrays or the default-initialized array for fixed results. The wrapper requires no separate allocation.

```d
import dfft;

int main() @safe
{
    auto plan = FftRealPlan!double(8);
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];

    auto fixed = plan.tryRfft(x);
    if (fixed.status != FftStatus.success) return 1;
    static assert(is(typeof(fixed.value) == Sample[5]));

    auto back = plan.tryIrfft!8(fixed.value);
    if (back.status != FftStatus.success) return 1;
    static assert(is(typeof(back.value) == double[8]));

    auto bins = tryRfft(x[]);
    if (bins.status != FftStatus.success) return 1;
    auto samples = tryIrfft(bins.value, x.length);
    if (samples.status != FftStatus.success) return 1;
    static assert(is(typeof(samples.value) == double[]));
    return 0;
}
```

The original sample count matters even when the bin count matches. In this example, `plan.tryIrfft!9(fixed.value)` returns `FftStatus.lengthMismatch` in its status field. The ordinary `plan.irfft!9(fixed.value)` throws `FftException` with the same status. For a one-off fixed result, incompatible sizes are rejected at compile time. Neither family converts GC exhaustion into a status.

### Check a custom allocation

Use `tryMakeFft`, `tryMakeIfft`, `tryMakeRfft` or `tryMakeIrfft` with a Phobos allocator. Dispose each successful result exactly once with its allocator, including when a later transform fails. The wrapper does not dispose native arrays.

```d
import dfft;
import std.experimental.allocator : dispose;
import std.experimental.allocator.mallocator : Mallocator;
import std.math : abs;

int main() nothrow @nogc
{
    alias allocator = Mallocator.instance;
    double[4] x = [1, 2, 3, 4];
    auto bins = tryMakeRfft(allocator, x);
    if (bins.status != FftStatus.success) return 1;
    scope(exit) allocator.dispose(bins.value);

    auto back = tryMakeIrfft(allocator, bins.value, x.length);
    if (back.status != FftStatus.success) return 1;
    scope(exit) allocator.dispose(back.value);
    foreach (i, v; back.value)
        if (abs(v - x[i]) > 1e-12) return 1;
    return 0;
}
```

A short allocation returns `insufficientStorage` for the output or `insufficientWorkspace` for the temporary buffer. In either case the result value is null. The `tryMake` calls infer `nothrow` and `@nogc` when the allocator permits them. Both variants propagate exceptions from the allocator itself. With `-preview=dip1008`, the ordinary `make` and `rc` calls can also be used in `@nogc` code with a compatible allocator.

### Choose how to handle destination errors

Use `fftInto`, `ifftInto`, `rfftInto` or `irfftInto` when a failed transform should throw. Each returns `void`. The matching `tryFftInto`, `tryIfftInto`, `tryRfftInto` and `tryIrfftInto` return an `FftStatus` instead. Both paths use the same checks and leave the destination unchanged on validation failure.

Keep all buffers disjoint except that complex transforms allow identical input and output for in-place execution. For one-off and prepared calls, omit workspace to permit GC allocation or pass `null` for zero available elements. Specification calls always take an explicit scratch argument.

```d
import dfft;
import std.math : abs;

void main() @safe
{
    auto plan = FftRealPlan!double(8);
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    Sample[5] bins;
    plan.rfftInto(x, bins, null); // Forward needs no scratch at this length.

    double[8] back;
    try
    {
        plan.irfftInto(bins, back, null);
        assert(0);
    }
    catch (FftException e)
    {
        if (e.status != FftStatus.insufficientWorkspace) throw e;
        auto scratch = new Sample[plan.scratchLength];
        plan.irfftInto(bins, back, scratch);
    }
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);
}
```

For a nonthrowing caller, compare the result explicitly with `FftStatus.success`. The compiler rejects boolean checks such as `if (status)` and `if (!status)` because a status distinguishes several kinds of failure.

```d
import dfft;

FftStatus roundTrip(ref const FftRealPlan!double plan, scope double[] x,
    scope Sample[] bins, scope Sample[] scratch) @safe pure nothrow @nogc
{
    auto status = plan.tryRfftInto(x, bins, scratch);
    if (status != FftStatus.success) return status;
    return plan.tryIrfftInto(bins, x, scratch);
}

int main() @safe
{
    auto plan = FftRealPlan!double(8);
    double[8] x = [1, 0, 0, 0, 0, 0, 0, 0];
    Sample[5] bins;
    Sample[4] scratch;
    if (roundTrip(plan, x, bins, scratch) != FftStatus.success) return 1;
    return x[0] == 1 ? 0 : 1;
}
```

With explicit workspace the `try` calls are `nothrow @nogc`. With `-preview=dip1008`, the throwing variants can also run in `@nogc` code. They can still throw. DIP1008 does not eliminate the GC workspace used when scratch is omitted.

| `FftStatus` | Meaning |
| --- | --- |
| `success` | The transform completed successfully. |
| `invalidPlan` | The plan or specification has zero length. |
| `unsupportedLength` | A requested transform or plan length is zero or its storage size cannot be represented. |
| `lengthMismatch` | The input or output length does not match the required shape. |
| `insufficientTables` | The coefficient buffer is too short. |
| `insufficientStorage` | The allocator supplied too little storage for the result. |
| `insufficientWorkspace` | The workspace or scratch buffer is too short. |
| `overlap` | Buffers overlap where separate storage is required. |
| `uninitialized` | Default status, also set after `orThrow()` transfers a move-only plan. |

### Check for errors

| Call | How to detect a failure |
| --- | --- |
| `FftRealPlan!T.supports(n)`, `FftComplexPlan!T.supports(n)` | `false` for zero or an unrepresentable length |
| `requirements(n)` | `spec.length == 0` for an unsupported length |
| `fftWorkspaceLength`, `rfftWorkspaceLength`, `irfftWorkspaceLength` | `size_t.max` for invalid lengths or an overflowing combined workspace |
| `FftRealPlan!T(n)`, `FftComplexPlan!T(n)` | Throw `FftException` for unsupported lengths. `Plan.tryCreate(n)` returns `unsupportedLength` in the result status. |
| `prepareFft(spec)`, `prepareFft!Owner(spec)` | Throw `FftException` for invalid specifications or short storage. `tryPrepareFft` reports `invalidPlan` or `insufficientTables`. |
| `fft`, `ifft`, `rfft`, `irfft` | Throw `FftException` for an invalid plan, runtime length mismatch or unsupported length |
| `tryFft`, `tryIfft`, `tryRfft`, `tryIrfft` | Check `result.status == FftStatus.success` before using `result.value` |
| `rcFft`, `rcIfft`, `rcRfft`, `rcIrfft` | Throw `FftException` for invalid plans or lengths. The `tryRc` variants return a failure status and an empty owner. |
| `makeFft`, `makeIfft`, `makeRfft`, `makeIrfft` | Throw `FftException` for invalid plans, lengths or short allocations. The `tryMake` variants return a failure status and null. |
| Destination transforms | `FftException` for the ordinary call or a failure status for the `try` variant |
| `fftUnordered`, `ifftUnordered` | `false` for an unsupported plan or wrong buffer length |
| `spec.initialize(tables)` | `false` for an invalid specification or short table buffer, without writing |
| `spec.*Into(tables, input, output, scratch)` | Same checks as the corresponding plan, plus table length and overlap checks |

The transform rows apply to both one-off and prepared calls where available. After `requirements(n)`, check `spec.length` because a valid transform can need zero workspace or tables. After `tryCreate` or `tryPrepareFft`, check `result.status == FftStatus.success` before using `result.value`. Size queries do not check available memory. Errors thrown by allocators and table owners propagate to the caller.

### Mir buffers

Add `mir-algorithm` to the calling project and import both `dfft` and `dfft_mir`. Pass an `RCArray` or a contiguous one-dimensional Mir slice directly to the one-off and prepared transforms. The adapter borrows the underlying array for the call. Strided views and higher-dimensional slices are unsupported.

The operation determines who owns the result. For Mir inputs, `rfft` returns a native GC array, `makeRfft` returns a native array owned by the supplied allocator, and `rcRfft` returns reference-counted storage. With `rfftInto`, mix native and Mir buffers for input, destination and workspace. The other three transforms follow the same rules.

```d
import dfft;
import dfft_mir;
import mir.ndslice.allocation : rcslice;
import mir.rc.array : RCArray;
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
    plan.rfftInto(x, half, scratch);
    plan.irfftInto(half, restored, scratch);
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

Use `tryRcFft`, `tryRcIfft`, `tryRcRfft` or `tryRcIrfft` for `nothrow @nogc` code. Each returns an `FftResult` containing a status and an `RCArray`. Check the status before using the owner. Mir allocation errors still propagate. Both families use reference counting for the result and temporary storage. For repeated calls without allocation, reuse buffers with the explicit-workspace `try` operations above.

#### Round trip from a Mir slice

Pass the result directly to the inverse. For one-off real transforms, keep the original length because seven and six samples both produce four bins.

```d
import dfft;
import dfft_mir;
import mir.ndslice.allocation : rcslice;
import mir.rc.array : RCArray;
import std.math : abs;

void main() @safe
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

Pass the owner directly to transforms, for example `rcIrfft(bins, n)`. Avoid saving `rcRfft(x)[]` or `tryRcRfft(x).value[]` in a variable. The temporary owner can be destroyed at the end of that statement. If you need a native slice, keep a named owner alive and unchanged for the entire borrow. Use `scope` for the local slice and check the status before borrowing from a `try` result.

For reusable coefficients, `tryPrepareFft!RCArray(spec)` retains the owner in the plan. When managing the tables yourself, keep the owner alive through initialization and every transform that uses those tables.

If you previously relied on a Mir input producing a slice, change `rcRfft(x)[1 .. $]` to `rcRfft(x).asSlice[1 .. $]` for valid inputs. The following function returns an empty view on failure.

```d
import dfft;
import dfft_mir;
import std.math : abs;

auto withoutDC(scope const(double)[] x) @safe @nogc
{
    auto result = tryRcRfft(x);
    if (result.status != FftStatus.success) return typeof(result.value.asSlice).init;
    auto view = result.value.asSlice;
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

Choose the plan's coefficient storage separately with `tryPrepareFft`. Here the plan remembers the real signal length, and `back` owns the data during the loop over `back[]`.

```d
import dfft;
import dfft_mir;
import mir.rc.array : RCArray;
import std.math : abs;

int main() @safe nothrow @nogc
{
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    auto spec = FftRealPlan!double.requirements(x.length);
    auto prepared = tryPrepareFft!RCArray(spec);
    if (prepared.status != FftStatus.success) return 1;
    auto plan = prepared.value;
    assert(plan.length == 8);
    auto binsResult = plan.tryRcRfft(x);
    if (binsResult.status != FftStatus.success) return 1;
    auto bins = binsResult.value;
    assert(bins.length == 5);
    auto backResult = plan.tryRcIrfft(bins);
    if (backResult.status != FftStatus.success) return 1;
    auto back = backResult.value;
    assert(back.length == x.length);
    foreach (i, v; back[]) assert(abs(v - x[i]) < 1e-12);
    return 0;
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

int main() @safe nothrow @nogc
{
    alias Z = Complex!float;
    Z[3] x = [Z(1, 2), Z(0, -1), Z(3, 0)];
    auto prepared = tryPrepareFft!rcslice(FftComplexPlan!float.requirements(x.length));
    if (prepared.status != FftStatus.success) return 1;
    auto plan = prepared.value;
    assert(plan.length == x.length);
    auto binsResult = plan.tryRcFft(x);
    if (binsResult.status != FftStatus.success) return 1;
    auto bins = binsResult.value;
    static assert(is(typeof(bins) == RCArray!Z));
    auto backResult = plan.tryRcIfft(bins.asSlice);
    if (backResult.status != FftStatus.success) return 1;
    auto back = backResult.value;
    assert(back.length == x.length);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-5);
    return 0;
}
```

See the optional tests for [Mir buffers and custom allocators](tests/mir_buffers.d) and [reference-counted tables and results](tests/mir_results.d). To include the Mir Ddoc example in a unittest build with Mir available, enable version `dfft_mir_test` (`-version=dfft_mir_test` on DMD or `--d-version=dfft_mir_test` on LDC).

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
        plan.rfftInto(x, bins, scratch);
        plan.irfftInto(bins, x, scratch);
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
    plan.rfftInto(x, bins, work);
    double[8] back;
    plan.irfftInto(bins, back, work);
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

int main() @safe pure nothrow @nogc
{
    enum layout = FftRealPlan!double.requirements(22);
    static assert(layout.length == 22);
    Sample[layout.tableLength] tables;
    Sample[layout.scratchLength] work;
    Sample[layout.bins] bins;
    double[layout.length] x;
    x[] = 0;
    x[1] = 1;

    if (!layout.initialize(tables)) return 1;
    if (layout.tryRfftInto(tables, x, bins, work) != FftStatus.success) return 1;
    if (layout.tryIrfftInto(tables, bins, x, work) != FftStatus.success) return 1;
    assert(x[1] > 0.999999999999);
    return 0;
}
```

The layout holds sizes only. Initialize the tables once, then pass them unchanged to each transform. Each call borrows disjoint slices. The caller owns their memory and can release it after the last use. A copied layout keeps no pointers into those buffers. Count `tableLength`, `bins`, `forwardScratchLength` and `scratchLength` in `Complex!T` elements. The last count is sufficient for both directions. At n = 22 the example needs 52 table elements, 12 bins and 35 scratch elements, or 24 scratch elements for forward only.

Specification calls take native slices and require an explicit scratch argument. Pass `null` when no scratch is needed. The checks run in release builds and cannot tell whether the coefficients were initialized correctly. Keep the tables separate from every other buffer and reinitialize them whenever the specification changes.

For complex data, use distinct input and output buffers to preserve the input, or pass the same buffer twice for in-place execution. Here the forward transform preserves `x` and the inverse overwrites `bins`.

```d
import dfft;
import std.complex : abs;

int main() @safe pure nothrow @nogc
{
    enum spec = FftComplexPlan!double.requirements(7);
    Sample[spec.tableLength] tables;
    Sample[spec.scratchLength] work;
    Sample[spec.length] x, bins;
    foreach (i, ref v; x) v = Sample(i, 1);
    if (!spec.initialize(tables)) return 1;
    if (spec.tryFftInto(tables, x, bins, work) != FftStatus.success) return 1;
    if (spec.tryIfftInto(tables, bins, bins, work) != FftStatus.success) return 1;
    foreach (i, v; bins) assert(abs(v - x[i]) < 1e-12);
    return 0;
}
```

To reuse these complex tables for real signals, use `spec.rfftInto` and `spec.irfftInto` with `spec.realBins` bins and `spec.realScratchLength` scratch elements. The complex spectrum still has `spec.bins == spec.length` elements.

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
    plan.fftInto(a, b, null); // preserves a
    plan.ifftInto(b, b, null); // in place
    assert(a == b);
    return 0;
}
```

`Sample` aliases `Complex!double`. Use `FftComplexPlan!float` or `FftRealPlan!float` for single precision. Copies of GC plans share read-only coefficients. Custom plans follow the table owner's copy and move semantics. Use separate mutable buffers per concurrent call and share an [immutable plan](examples/shared.d). No call retains sample storage.

The forward sum uses exp(−2πijk/n) with DC first. Inversion uses the opposite sign and divides by n. A real spectrum has `floor(n/2)+1` bins. Negative frequencies follow by conjugation. Imaginary DC and Nyquist components are ignored on inverse. For powers of two, complex transforms and packed real forward transforms need zero scratch. A packed real inverse needs `floor(n/2)` complex elements.

Use `FftComplexPlan!T.supports(n)` or `FftRealPlan!T.supports(n)` to check a runtime length before constructing a plan. See [how to check for errors](#check-for-errors) for each allocation policy. There is no implicit padding, cropping or range conversion.

If `plan.hasUnordered` is true, use `plan.fftUnordered(buffer)` and `plan.ifftUnordered(buffer)` as a matched pair for convolution or power computations that never index by frequency. Both return false without writing for unsupported lengths or a wrong buffer size. Never serialize that bin order or mix it with ordinary bins.

## External backends

The supported interface covers compile-time kernel selection, the required complex kernel methods below and prepared transforms in natural order, including the real adapter. The optional unordered pair and the KissFFT and PocketFFT examples in the repository's benchmark directory remain experimental. Those examples and their third-party dependencies are separate from the native package.

Select a complex kernel with the second template argument of either plan. The [runnable example](examples/backend.d) implements a small direct DFT and compares it with the native FFT. With its `Direct` kernel, `FftComplexPlan!(double, Direct)(8)` and `FftRealPlan!(double, Direct)(8)` support the same prepared calls as native plans. Multiple kernel types can coexist. One-off transforms and plans without a backend argument always use the native algorithms.

Use `Plan.supports(n)` before construction or check `Plan.tryCreate(n).status`. Check `Plan.inPlace` on complex plans before reusing the same input and output. An out-of-place kernel rejects identical buffers with `FftStatus.overlap`. Partial overlap is always invalid. The checks run in release builds.

| Prepared transform | Caller scratch in complex elements |
| --- | --- |
| External complex FFT or inverse | Zero. The kernel manages its own internal storage. |
| Real FFT or inverse through either external plan | N for an in-place kernel, otherwise 2 × N |

The real adapter uses a full-length complex transform and returns the same half spectrum as the native real plan. Query `scratchLength` on a real plan or `realScratchLength` on a complex plan. External backends manage their own coefficients. The native `requirements`, `spec`, caller-owned table operations and `prepareFft` remain native-only.

### Implement a kernel

Provide a type with the following members for `Z = Complex!T`.

- `static bool supports(size_t n) @safe pure nothrow @nogc` and a constructor taking a supported positive length.
- `enum inPlace` indicating whether the kernel accepts identical input and output.
- `void execute(bool inverse)(scope const(Z)[] input, scope Z[] output) const`. Compute unscaled sums in natural order with a negative exponent for forward and a positive exponent for inverse. Preserve disjoint input. The adapter applies inverse scaling once.
- Optionally, `void unordered(bool inverse)(scope Z[] buffer) const` for a matched pair of unscaled transforms in a private bin order.

The kernel borrows both length-N slices only for the duration of the call. Returning normally means the transform succeeded. Check foreign status codes inside the kernel and throw on failure. dfft rejects non-void execution methods at compile time. A `try` call reports dfft validation failures before execution. Backend exceptions propagate and a failing kernel may already have written to its destination.

Select planning policies through the kernel type, for example by instantiating a wrapper with a compile-time thread count. The constructor receives only the length. Internal workspace belongs to the kernel, which may allocate during execution. Caller scratch for the real adapter holds complex samples and bins. Only share a plan across threads if the kernel supports concurrent execution.

Plan construction and `tryCreate` initialize the kernel directly. A kernel owning a unique handle can disable copying and assignment. On success, `result.orThrow()` transfers a move-only plan and resets the status. It copies a copyable plan, so a kernel with an `@system` copy operation makes that call `@system` too. Use `result.value` directly after checking the status to avoid a copy.

The kernel must release its resources across supported copies and moves and clean up partial allocations if setup throws. Execution attributes such as `@safe`, `pure`, `nothrow` and `@nogc` depend on the kernel. Link any external libraries in the consuming application. The lower-level `dfft_backend.BackendPlan` adapter remains independently usable with its `forward` and `inverse` interface. Its buffer preconditions use D contracts. Use the two-plan API for validation in release builds.

## Signal and statistics examples

- [One-sided periodogram](examples/periodogram.d) reuses a forward-only workspace and checks the power in the last bin for both odd and even sample counts.
- [Histogram smoothing](examples/smoothing.d) uses zero padding to keep both tails of a linear convolution. It converts probability mass to density and checks the integral.

Run either example from the package root with DMD, for example `dmd -i -Isource -run examples/periodogram.d`.

## Run the regression suite

From the repository root, pass one or more compiler names or quoted executable paths to the [test runner](tests/run.d). For example, with both compilers on PATH run

```sh
dmd -run tests/run.d dmd ldc2
```

Run the optional Mir suite separately with the two source directories followed by one or more compilers. This checks contiguous buffers, reference-counted results and the Mir Ddoc example with DIP1000. It repeats the buffer tests with DIP1008 to exercise throwing calls in `@nogc` code.

```sh
dmd -run tests/run.d --mir ../mir-algorithm/source ../mir-core/source dmd ldc2
```

The native suite runs the unit tests with default settings and with `-preview=dip1000`. It keeps DIP1000 enabled for [allocation and ownership tests](tests/allocation.d), [release-mode buffer checks](tests/checked.d), [fixed-result stack checks](tests/fixed_stack.d), the optimized [direct DFT comparison](tests/sweep.d) and every D program in `examples/`. Both suites stop at the first failure with a nonzero exit status.

The comparison checks every real and complex forward bin and the normalized round trip for lengths 1 through 513 in both precisions. It reports the largest forward error divided by length and the largest absolute round-trip error. Both must stay below 100 times the scalar type's epsilon for these signals.

The unit tests check that initializing caller-owned tables and reusing plans and layouts leave the current thread's GC allocation count unchanged. This counter excludes C heap allocations. The [allocator example](examples/allocators.d) also exhausts a small region during setup and verifies that a subsequent transform can reuse the space.

## Status and provenance

Codex generated the standalone implementation under the direction of [John Michael Hall](https://github.com/jmh530). Contributors license their original dfft contributions under [BSD-3-Clause](LICENSE) to the extent they hold copyright in them. The extracted FFT kernel retains the CmdStanD contributors’ copyright notice.

The original CmdStanD bulk ESS commits used Phobos. The double-precision kernel came from the uncommitted `feature/tail-ess` worktree based on `77c4041`. The standalone extraction added natural ordering and inverse scaling.

The native source archive includes the library, tests and examples. In a full repository checkout, `notes/decisions.md` links to the design history, benchmark studies and external experiments.
