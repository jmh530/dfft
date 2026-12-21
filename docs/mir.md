# Using dfft with Mir

[Back to dfft](../README.md)

## Pass a Mir buffer

Use the same scalar type throughout a transform. For example, a vector of `real` samples needs `Complex!real` bins and scratch. The [precision guide](usage.md#choose-a-precision) explains when `real` provides additional precision.

Add `mir-algorithm` to the calling project and import both `dfft` and `dfft.mir`. Pass an `RCArray` or a contiguous one-dimensional Mir slice directly to the one-off and prepared transforms. The adapter borrows the underlying array for the call. Strided views and higher-dimensional slices are unsupported.

The operation determines who owns the result. For Mir inputs, `rfft` returns a native GC array, `makeRfft` returns a native array owned by the supplied allocator, and `rcRfft` returns reference-counted storage. With `rfftInto`, mix native and Mir buffers for input, destination and workspace. The other three transforms follow the same rules.

```d
import dfft;
import dfft.mir;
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

## Reference-counted results

Use the `rc` functions when the result should own its storage through reference counting. They return an `RCArray` for both native and Mir inputs.

| One-off | Prepared | Result for precision `T` and signal length `n` |
| --- | --- | --- |
| `rcFft(x)` | `plan.rcFft(x)` | `RCArray!(Complex!T)` of `n` complex bins |
| `rcIfft(bins)` | `plan.rcIfft(bins)` | `RCArray!(Complex!T)` of `n` complex samples |
| `rcRfft(x)` | `plan.rcRfft(x)` | `RCArray!(Complex!T)` of `n / 2 + 1` complex bins |
| `rcIrfft(bins, n)` | `plan.rcIrfft(bins)` | `RCArray!T` of `n` real samples |

Use `tryRcFft`, `tryRcIfft`, `tryRcRfft` or `tryRcIrfft` to check validation failures explicitly. Each returns an `FftResult` containing a status and an `RCArray`. Check the status before using the owner.

The native one-off `tryRc` calls are `nothrow @nogc`. They still allocate reference-counted storage for the result and any temporary buffers. Mir allocation errors can still propagate. To avoid allocations in a loop, reuse a native plan and provide both buffers, as in `plan.tryRfftInto(x, bins, scratch)`.

For prepared calls, the plan and its kernel determine the execution attributes. An [external kernel](backends.md) may allocate internally or throw even when you use a `try` call. A complex transform can leave the destination partially written. For real transforms, the adapter runs the kernel in scratch and copies the result to the destination only after success.

### Round trip from a Mir slice

Pass the result directly to the inverse. For one-off real transforms, keep the original length because seven and six samples both produce four bins.

```d
import dfft;
import dfft.mir;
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

### Keep an owner or borrow its data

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
import dfft.mir;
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

### Reuse a plan and borrow a native array

Choose the plan's coefficient storage separately with `tryPrepareFft`. Here the plan remembers the real signal length, and `back` owns the data during the loop over `back[]`.

```d
import dfft;
import dfft.mir;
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

### Complex transforms with an RC slice of coefficients

Even when the plan stores its coefficients in an RC slice, both results are RCArrays. Use `.asSlice` to pass the spectrum to code that expects a Mir vector.

```d
import dfft;
import dfft.mir;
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

See the optional tests for [Mir buffers and custom allocators](../tests/mir_buffers.d) and [reference-counted tables and results](../tests/mir_results.d). To include the Mir Ddoc example in a unittest build with Mir available, enable version `dfft_mir_test` (`-version=dfft_mir_test` on DMD or `--d-version=dfft_mir_test` on LDC).
