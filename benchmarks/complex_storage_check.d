module complex_storage_check;

import complex_storage;
import static_fft : fft, ifft;
import dfft : Sample;
import std.complex : Complex, abs;
import std.experimental.allocator : dispose;
import std.experimental.allocator.building_blocks.region : InSituRegion;
import std.experimental.allocator.mallocator : Mallocator;

private void checkInto(T, size_t n)() @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    enum count = fftWorkspaceLength!T(n);
    Z[n] x, bins, back;
    Z[count + 1] work;
    x[] = Z(0, 0);
    x[n-1] = Z(1, -1);
    const original = x;
    bins[] = Z(3, 4);
    work[count] = Z(5, 6);
    assert(!fftInto(x, bins[1 .. $], work));
    static if (count)
    {
        assert(!fftInto(x, bins, work[0 .. count-1]));
        assert(!ifftInto(x, bins, work[0 .. count-1]));
    }
    foreach (v; bins) assert(v == Z(3, 4));
    assert(fftInto(x, bins, work));
    assert(x == original);
    assert(abs(bins[0] - Z(1, -1)) < 100 * T.epsilon);
    const spectrum = bins;
    assert(ifftInto(bins, back, work));
    assert(bins == spectrum);
    assert(fftInto(x, x, work[0 .. count]));
    assert(x == bins);
    assert(ifftInto(x, x, work[0 .. count]));
    assert(x == back);
    foreach (i, v; back) assert(abs(v - original[i]) < 100 * T.epsilon);
    assert(work[count] == Z(5, 6));
}

private void checkOverlap() @safe pure nothrow @nogc
{
    Sample[9] data;
    foreach (i, ref v; data) v = Sample(i, 1);
    const original = data;
    Sample[4] work;
    assert(!fftInto(data[0 .. 8], data[1 .. 9], work));
    assert(!ifftInto(data[1 .. 9], data[0 .. 8], work));
    assert(!fftInto(data[0 .. 8], data[0 .. 8], data[4 .. 8]));
    assert(!ifftInto(data[0 .. 8], data[0 .. 8], data[0 .. 4]));
    assert(data == original);
    assert(fftInto(data[0 .. 4], data[4 .. 8], work));
}

private void checkDefault() @safe
{
    Sample[8] x, bins, output;
    foreach (i, ref z; x) z = Sample(i, -double(i));
    auto fixedBins = fft(x);
    auto fixedBack = ifft(fixedBins);
    static assert(is(typeof(fixedBack) == Sample[8]));
    auto dynamicBins = fft(x[]);
    auto dynamicBack = ifft(dynamicBins);
    static assert(is(typeof(dynamicBack) == Sample[]));
    assert(fftInto(x, bins));
    assert(ifftInto(bins, output));
    foreach (i, v; output)
    {
        assert(abs(bins[i] - dynamicBins[i]) < 1e-12);
        assert(abs(v - x[i]) < 1e-12);
        assert(abs(v - fixedBack[i]) < 1e-12);
        assert(abs(v - dynamicBack[i]) < 1e-12);
    }
}

private void checkAllocator(A)(ref A allocator) @system @nogc
{
    Sample[7] x;
    x[] = Sample(0, 0);
    x[1] = Sample(1, -1);
    auto bins = makeFft(allocator, x);
    static assert(is(typeof(bins) == Sample[]));
    assert(bins.length == x.length);
    scope(exit) allocator.dispose(bins);
    auto back = makeIfft(allocator, bins);
    assert(back.length == x.length);
    scope(exit) allocator.dispose(back);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);
}

private void checkFailures() @system @nogc
{
    static assert(fftWorkspaceLength!double(0) == size_t.max);
    static assert(fftWorkspaceLength!float(size_t.max) == size_t.max);
    static assert(fftWorkspaceLength!double(1) == 0);
    Sample[7] x;
    x[] = Sample(1, 2);
    InSituRegion!(x.sizeof, Sample.alignof) arena;
    assert(makeFft(arena, x) is null);
    assert(makeIfft(arena, x) is null);
    auto full = arena.allocate(x.sizeof);
    assert(full.length == x.sizeof);
    assert(makeFft(arena, x) is null);
    arena.deallocate(full);
    auto one = makeFft(arena, x[0 .. 1]);
    assert(one.length == 1 && one[0] == x[0]);
    arena.dispose(one);
}

version (MirRC)
private void checkRC(T)() @safe @nogc
{
    import complex_rc;
    import mir.rc.array : RCArray;
    import mir.ndslice.allocation : rcslice;
    alias Z = Complex!T;
    Z[7] x;
    x[] = Z(0, 0);
    x[1] = Z(1, -1);
    const bins = rcFft(x);
    static assert(is(typeof(bins) == const(RCArray!Z)));
    auto back = rcIfft(bins);
    auto again = rcFft(back);
    assert(again.length == x.length);
    auto signal = rcslice!Z(x.length);
    foreach (i, v; x) signal[i] = v;
    const spectrum = rcFft(signal);
    auto restored = rcIfft(spectrum);
    static assert(is(typeof(restored) == typeof(signal)));
    foreach (i, v; x)
    {
        assert(abs(restored[i] - v) < 100 * T.epsilon);
        assert(abs(back[i] - v) < 100 * T.epsilon);
    }
    assert(rcFft(x[0 .. 0]).length == 0);
    assert(rcIfft(x[1 .. 2])[0] == x[1]);
}

void main()
{
    static foreach (n; [1, 2, 7, 8, 9, 22, 97, 511])
    {
        checkInto!(float, n)();
        checkInto!(double, n)();
    }
    checkDefault();
    checkOverlap();
    checkFailures();
    checkAllocator(Mallocator.instance);
    InSituRegion!448 arena;
    checkAllocator(arena);
    checkAllocator(arena);
    version (MirRC)
    {
        checkRC!float();
        checkRC!double();
    }
}
