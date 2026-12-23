# Handling errors and managing results

[Back to dfft](../README.md)

For native transforms, choose the call that fits your error handling.

| What you need | Example | On validation failure |
| --- | --- | --- |
| A new array | `rfft(x)` | Throws `FftException` |
| A new array and a status | `tryRfft(x)` | Check `result.status` before using `result.value` |
| An existing destination | `plan.rfftInto(x, bins, scratch)` | Throws `FftException` |
| An existing destination and a status | `plan.tryRfftInto(x, bins, scratch)` | Returns an `FftStatus` |

Both `FftStatus` and `FftResult` are marked `@mustuse`. The compiler rejects a call that discards either result unless you explicitly cast it to `void`.

When dfft rejects a buffer or length, it leaves the destination unchanged. For example, if `plan.tryRfftInto` returns `FftStatus.insufficientWorkspace`, you can supply more scratch and retry.

Both ordinary and `try` calls propagate external kernel exceptions. For complex transforms, the kernel may have partially overwritten the destination, including the original samples for an in-place transform. The real adapter runs the kernel in scratch and copies the result to the destination only after the kernel succeeds.

Exceptions from allocators and table owners also propagate. See the [full list of checks](#check-for-errors) for setup and workspace queries.

## Create a plan

Use `FftRealPlan!double(n)` or `FftComplexPlan!double(n)` if an invalid length should throw. In `nothrow` code, use `tryCreate(n)` and check the status before reading the plan.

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

## Choose who owns the coefficient tables

Start with a specification when you already queried the storage requirements or want to choose a table owner. `prepareFft(spec)` and `tryPrepareFft(spec)` use GC-owned tables by default. Pass a storage type or factory as in `tryPrepareFft!RCArray(spec)` to change the owner. The factory receives a complex element count. Both calls propagate exceptions from the owner. The `try` variant can be `nothrow @nogc` when the owner permits it.

An unsupported sample count gives `unsupportedLength` from `tryCreate`. A zero-length specification gives `invalidPlan` from `tryPrepareFft` before the factory runs. An owner with too few elements gives `insufficientTables`. A plan for one sample is valid even when it needs no tables.

The plan borrows a fresh slice on each call so inline storage can move safely. For a move-only owner, use `result.value` directly after checking the status. Calling `result.orThrow()` on a successful move-only result transfers the plan and resets the status to `uninitialized`. See the [inline and C heap owners](../tests/allocation.d). If you already own the buffers, [use the specification directly](storage.md).

## Check a returned array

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

## Check a custom allocation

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

## Write into an existing buffer

Use `fftInto`, `ifftInto`, `rfftInto` or `irfftInto` when a failed transform should throw. Each returns `void`. The matching `tryFftInto`, `tryIfftInto`, `tryRfftInto` and `tryIrfftInto` return an `FftStatus` instead. Both paths use the same checks and leave the destination unchanged on validation failure.

Keep all buffers disjoint except that native complex transforms allow identical input and output for in-place execution. For one-off and prepared calls, omit workspace to permit GC allocation or pass `null` for zero available elements. Specification calls always take an explicit scratch argument.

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

With explicit workspace the native `try` calls are `nothrow @nogc`. With `-preview=dip1008`, the throwing variants can also run in `@nogc` code. They can still throw. DIP1008 does not eliminate the GC workspace used when scratch is omitted.

| `FftStatus` | Meaning |
| --- | --- |
| `success` | The transform completed successfully. |
| `invalidPlan` | The plan or specification has zero length. |
| `unsupportedLength` | The length is zero, the storage size would overflow, or the selected kernel rejects the length. |
| `lengthMismatch` | The input or output length does not match the required shape. |
| `insufficientTables` | The coefficient buffer is too short. |
| `insufficientStorage` | The allocator supplied too little storage for the result. |
| `insufficientWorkspace` | The workspace or scratch buffer is too short. |
| `overlap` | Buffers overlap where separate storage is required. |
| `uninitialized` | Default status, also set after `orThrow()` transfers a move-only plan. |

## Check for errors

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
