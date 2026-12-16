# One-off real FFTs with explicit storage policies

These [native overloads](real_storage.d) and the [optional RC module](real_rc.d) are consumer prototypes. The released dfft API is unchanged. A real signal of length N needs N / 2 + 1 complex bins. For inversion, supply N or let the destination length specify it.

| Call | Result for a native input | Temporary storage |
| --- | --- | --- |
| `rfft(signal)` from dfft | GC array | Library managed |
| `rfft(signal)` from [static_fft](static_fft.md) with a static input | Static array | Inline or GC |
| `rcRfft(signal)` | RCArray | RCArray |
| `makeRfft(allocator, signal)` | Native array from allocator | Same allocator |
| `rfftInto(signal, bins)` | Caller destination | GC |
| `rfftInto(signal, bins, work)` | Caller destination | Caller workspace |

The inverse names are `irfft`, `rcIrfft`, `makeIrfft` and `irfftInto`. The input is preserved. Keep input, output and workspace disjoint. Only the RC module requires Mir.

## Caller-provided results

Both forms write to the destination. With two arguments, each call can allocate temporary storage. Adding the workspace argument gives an allocation-free call. Check the boolean return before reading the result. A shape or capacity error leaves the destination unchanged.

```d
import dfft : Sample;
import real_storage;
import std.math : abs;

int main() @safe
{
    double[8] signal = [1, 2, 3, 4, 5, 6, 7, 8];
    Sample[5] bins;
    double[8] back;
    if (!rfftInto(signal, bins)) return 1;
    if (!irfftInto(bins, back)) return 1;
    foreach (i, v; back) assert(abs(v - signal[i]) < 1e-12);
    return 0;
}
```

The inverse workspace is sufficient for both directions. The forward-only query is `rfftWorkspaceLength!double(n)`. Both queries take the original signal length and count complex elements. Check for `size_t.max` before allocating for a runtime length. A singleton requires zero temporary elements.

```d
import dfft : Sample;
import real_storage;
import std.math : abs;

int main() @safe pure nothrow @nogc
{
    enum n = 22;
    enum count = irfftWorkspaceLength!double(n);
    static assert(count == 87);
    double[n] signal;
    signal[] = 0;
    signal[3] = 1;
    Sample[n / 2 + 1] bins;
    Sample[count] work;
    if (!rfftInto(signal, bins, work)) return 1;
    if (!irfftInto(bins, signal, work)) return 1;
    assert(abs(signal[3] - 1) < 1e-12);
    return 0;
}
```

At length 22 the workspace holds 52 table elements and 24 forward or 35 inverse scratch elements. Each one-off call initializes tables again. For repeated calls at the same length, [prepare the tables once](prepare.md) and provide only scratch during execution.

## Custom allocator

The returned native slice points into the supplied allocator's storage. Use the same allocator to dispose it. The function requests the result first, then a single temporary block for tables and scratch, which it releases before returning. A failed temporary request also releases the result. Invalid shapes and short allocations return null. Allocator exceptions propagate.

```d
import real_storage;
import std.experimental.allocator : dispose;
import std.experimental.allocator.building_blocks.region : InSituRegion;
import std.experimental.allocator.mallocator : Mallocator;
import std.math : abs;

bool roundTrip(A)(ref A allocator) @system @nogc
{
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    auto bins = makeRfft(allocator, x);
    if (!bins.length) return false;
    scope(exit) allocator.dispose(bins);

    auto back = makeIrfft(allocator, bins, x.length);
    if (!back.length) return false;
    scope(exit) allocator.dispose(back);

    foreach (i, v; back) if (abs(v - x[i]) > 1e-12) return false;
    return true;
}

int main() @system @nogc
{
    InSituRegion!1024 arena;
    if (!roundTrip(arena)) return 1;
    if (!roundTrip(Mallocator.instance)) return 1;
    return 0;
}
```

The native allocator path accepts a flat borrowed slice. For an RCArray use `array[]`, and for a contiguous Mir RC vector use `vector.lightScope.field`. Retain the original returned native slice for disposal if you wrap it as a Mir view. Existing C buffers can go directly to the three-argument Into calls. See the [malloc example](../examples/malloc.d) for allocation and cleanup.

## Reference counting

Native arrays and RCArrays produce RCArrays. Passing a contiguous Mir vector produces a contiguous RC slice sharing the result allocation. Each nontrivial call allocates one RC result and one RC workspace. The workspace is released on return. Invalid shapes produce empty owners and Mir allocation errors propagate.

```d
import dfft : Sample;
import real_rc;
import mir.rc.array : RCArray;
import mir.ndslice.allocation : rcslice;
import std.math : abs;

void main() @safe @nogc
{
    double[7] x = [1, 2, 3, 4, 5, 6, 7];
    auto bins = rcRfft(x);
    static assert(is(typeof(bins) == RCArray!Sample));
    auto back = rcIrfft(bins, x.length);

    auto view = rcslice!double(x.length);
    foreach (i, v; x) view[i] = v;
    auto spectrum = rcRfft(view);
    auto restored = rcIrfft(spectrum, x.length);
    static assert(is(typeof(restored) == typeof(view)));
    foreach (i, v; x)
    {
        assert(abs(back[i] - v) < 1e-12);
        assert(abs(restored[i] - v) < 1e-12);
    }
}
```

## Reproduce

Run the [consumer checks](real_storage_check.d) with assertions enabled. For the optional RC tests set a and c to the Mir Algorithm and Mir Core source directories. DMD uses `-version=MirRC`.

```sh
ldc2 -preview=dip1000 -i -Isource -Ibenchmarks -run benchmarks/real_storage_check.d
ldc2 -preview=dip1000 -i -Isource -Ibenchmarks -I"$a" -I"$c" -d-version=MirRC -run benchmarks/real_storage_check.d
```
