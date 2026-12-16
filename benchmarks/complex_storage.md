# One-off complex transforms

The [native prototype](complex_storage.d) and [optional Mir module](complex_rc.d) use the same allocation conventions as the [real transforms](real_storage.md). A complex transform preserves length in both directions. The forward spectrum has DC first. The inverse normalizes by the sample count.

| Forward | Inverse | Storage |
| --- | --- | --- |
| `fft(x)` | `ifft(bins)` | Default storage, including [static results](static_fft.md) |
| `rcFft(x)` | `rcIfft(bins)` | RC result and RC workspace |
| `makeFft(a, x)` | `makeIfft(a, bins)` | Result and workspace from allocator a |
| `fftInto(x, bins)` | `ifftInto(bins, x)` | Caller result, GC workspace |
| `fftInto(x, bins, work)` | `ifftInto(bins, x, work)` | Caller result and workspace |

The experimental `static_fft` module provides `ifft` as an alias of its `inverseFft` overloads. The released library still spells this operation `inverseFft`.

## Default results and caller destinations

```d
import dfft : Sample;
import static_fft : fft, ifft;
import complex_storage : fftInto, ifftInto;
import std.complex : abs;

int main() @safe
{
    Sample[8] x;
    x[] = Sample(0, 0);
    x[1] = Sample(1, -1);
    auto bins = fft(x);
    auto back = ifft(bins);
    static assert(is(typeof(back) == Sample[8]));

    auto dynamicBins = fft(x[]);
    auto dynamicBack = ifft(dynamicBins);
    static assert(is(typeof(dynamicBack) == Sample[]));

    Sample[8] destination, restored;
    if (!fftInto(x, destination)) return 1;
    if (!ifftInto(destination, restored)) return 1;
    foreach (i, v; x)
    {
        assert(abs(back[i] - v) < 1e-12);
        assert(abs(dynamicBack[i] - v) < 1e-12);
        assert(abs(restored[i] - v) < 1e-12);
    }
    return 0;
}
```

## One workspace for both directions

Use the same array for input and output to transform in place. Separate destinations preserve the input. Both Into functions return false before writing on invalid lengths, partial overlap, or short or overlapping workspace.

```d
import dfft : Sample;
import complex_storage;
import std.complex : abs;

int main() @safe pure nothrow @nogc
{
    enum n = 7;
    enum count = fftWorkspaceLength!double(n);
    static assert(count == 14);
    Sample[n] x, bins;
    Sample[count] work;
    x[] = Sample(0, 0);
    x[1] = Sample(1, -1);

    if (!fftInto(x, bins, work)) return 1;
    if (!ifftInto(bins, bins, work)) return 1;
    foreach (i, v; x) assert(abs(bins[i] - v) < 1e-12);
    return 0;
}
```

The workspace count includes both tables and scratch, in complex elements. Check for `size_t.max` at runtime before allocating. A singleton needs zero workspace. For repeated calls, [prepare the tables once](prepare.md) to avoid reinitializing them on every call.

## Custom allocation

For seven complex doubles, each result occupies 112 bytes and the temporary block occupies 224 bytes. Keeping both results alive needs 448 bytes at peak in the aligned region below. The [shared allocator implementation](fft_allocation.d) releases each temporary block before returning. Dispose results through the same allocator in reverse order. Invalid lengths and short allocations return null. Allocator exceptions propagate.

```d
import dfft : Sample;
import complex_storage;
import std.complex : abs;
import std.experimental.allocator : dispose;
import std.experimental.allocator.building_blocks.region : InSituRegion;
import std.experimental.allocator.mallocator : Mallocator;

bool roundTrip(A)(ref A allocator) @system @nogc
{
    Sample[7] x;
    x[] = Sample(0, 0);
    x[1] = Sample(1, -1);
    auto bins = makeFft(allocator, x);
    if (!bins.length) return false;
    scope(exit) allocator.dispose(bins);
    auto back = makeIfft(allocator, bins);
    if (!back.length) return false;
    scope(exit) allocator.dispose(back);
    foreach (i, v; x) if (abs(v - back[i]) > 1e-12) return false;
    return true;
}

int main() @system @nogc
{
    InSituRegion!(448, Sample.alignof) arena;
    if (!roundTrip(arena)) return 1;
    if (!roundTrip(Mallocator.instance)) return 1;
    return 0;
}
```

## Optional reference counting

Native arrays and RCArrays produce RCArrays. Contiguous Mir vectors produce RC slices. The slice shares the result allocation. Invalid lengths yield an empty owner and Mir allocation errors propagate.

```d
import dfft : Sample;
import complex_rc;
import mir.ndslice.allocation : rcslice;
import mir.rc.array : RCArray;
import std.complex : abs;

void main() @safe @nogc
{
    Sample[7] x;
    x[] = Sample(0, 0);
    x[1] = Sample(1, -1);
    auto bins = rcFft(x);
    auto back = rcIfft(bins);
    static assert(is(typeof(back) == RCArray!Sample));

    auto signal = rcslice!Sample(x.length);
    foreach (i, v; x) signal[i] = v;
    auto spectrum = rcFft(signal);
    auto restored = rcIfft(spectrum);
    static assert(is(typeof(restored) == typeof(signal)));
    foreach (i, v; x)
    {
        assert(abs(v - back[i]) < 1e-12);
        assert(abs(v - restored[i]) < 1e-12);
    }
}
```

## Reproduce

Run the [consumer tests](complex_storage_check.d) from the repository root with assertions enabled. Set a and c to the Mir Algorithm and Mir Core source directories for the second command. DMD uses `-version=MirRC`.

```sh
ldc2 -preview=dip1000 -i -Isource -Ibenchmarks -run benchmarks/complex_storage_check.d
ldc2 -preview=dip1000 -i -Isource -Ibenchmarks -I"$a" -I"$c" -d-version=MirRC -run benchmarks/complex_storage_check.d
```
