module real_storage_check;

import real_storage;
import dfft : Sample;
import std.complex : Complex;
import std.math : abs;
import std.experimental.allocator : dispose;
import std.experimental.allocator.building_blocks.region : InSituRegion;
import std.experimental.allocator.mallocator : Mallocator;

private void checkInto(T, size_t n)() @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    enum count = irfftWorkspaceLength!T(n);
    enum forward = rfftWorkspaceLength!T(n);
    static assert(forward <= count);
    T[n] input, output;
    Z[n / 2 + 1] bins;
    Z[count + 1] work;
    input[] = 0;
    input[n - 1] = 1;
    bins[] = Z(7, 0);
    output[] = 3;
    work[count] = Z(9, 0);
    static if (forward)
    {
        assert(!rfftInto(input, bins, work[0 .. forward - 1]));
        assert(bins[0] == Z(7, 0));
    }
    assert(!rfftInto(input, bins[1 .. $], work));
    assert(rfftInto(input, bins, work[0 .. forward]));
    assert(abs(bins[0].re - 1) < 100 * T.epsilon);
    static if (count)
    {
        assert(!irfftInto(bins, output, work[0 .. count - 1]));
        assert(output[0] == 3);
    }
    assert(irfftInto(bins, output, work));
    assert(work[count] == Z(9, 0));
    foreach (i, v; output) assert(abs(v - T(i == n - 1)) < 100 * T.epsilon);
}

private void checkAllocator(A)(ref A allocator) @system @nogc
{
    double[22] x;
    x[] = 0;
    x[1] = 1;
    auto bins = makeRfft(allocator, x);
    assert(bins.length == 12);
    scope(exit) allocator.dispose(bins);
    auto back = makeIrfft(allocator, bins, x.length);
    assert(back.length == x.length);
    scope(exit) allocator.dispose(back);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);
}

private void checkFailures() @system @nogc
{
    static assert(rfftWorkspaceLength!double(0) == size_t.max);
    static assert(irfftWorkspaceLength!float(size_t.max) == size_t.max);
    static assert(irfftWorkspaceLength!double(1) == 0);
    double[22] x;
    Sample[12] bins;
    x[] = 1;
    bins[] = Sample(1, 0);
    // Enough for either result, but never enough for the workspace.
    InSituRegion!(bins.sizeof, Sample.alignof) small;
    assert(makeRfft(small, x) is null);
    assert(makeIrfft(small, bins, x.length) is null);
    assert(makeIrfft(small, bins, 7) is null);
    auto reclaimed = small.allocate(bins.sizeof);
    assert(reclaimed.length == bins.sizeof);
    assert(makeRfft(small, x) is null);
    small.deallocate(reclaimed);

    // Exactly one result fits and a singleton has no workspace.
    InSituRegion!(Sample.sizeof, Sample.alignof) single;
    auto dc = makeRfft(single, x[0 .. 1]);
    assert(dc.length == 1 && dc[0] == Sample(1, 0));
    single.dispose(dc);
}

private struct TrackingAllocator
{
    enum alignment = Mallocator.alignment;
    size_t requests, releases;
    bool failWorkspace;

    void[] allocate(size_t bytes)
    {
        ++requests;
        if (failWorkspace && requests == 2) throw new Exception("workspace");
        return Mallocator.instance.allocate(bytes);
    }

    bool deallocate(void[] memory)
    {
        ++releases;
        return Mallocator.instance.deallocate(memory);
    }
}

private void checkCleanup()
{
    TrackingAllocator allocator;
    float[8] x;
    x[] = 1;
    auto bins = makeRfft(allocator, x);
    static assert(is(typeof(bins) == Complex!float[]));
    assert(bins.length == 5 && allocator.requests == 2 && allocator.releases == 1);
    auto back = makeIrfft(allocator, bins, x.length);
    static assert(is(typeof(back) == float[]));
    assert(back == x[] && allocator.requests == 4 && allocator.releases == 2);
    allocator.dispose(back);
    allocator.dispose(bins);
    assert(allocator.releases == 4);

    TrackingAllocator failing;
    failing.failWorkspace = true;
    try
    {
        makeRfft(failing, x);
        assert(0);
    }
    catch (Exception e)
    {
        assert(e.msg == "workspace" && failing.releases == 1);
    }
}

private void checkGC() @safe
{
    double[9] signal, back;
    signal[] = 0;
    signal[8] = 1;
    Sample[5] bins;
    assert(rfftInto(signal, bins));
    assert(irfftInto(bins, back));
    foreach (i, v; back) assert(abs(v - signal[i]) < 1e-12);
    assert(!rfftInto(signal[0 .. 0], bins));
    assert(!irfftInto(bins[0 .. 4], back));
}

version (MirRC)
private void checkRC() @safe @nogc
{
    import real_rc;
    import mir.ndslice.allocation : rcslice;
    import mir.rc.array : RCArray;
    double[7] x;
    x[] = 0;
    x[1] = 1;
    auto bins = rcRfft(x);
    static assert(is(typeof(bins) == RCArray!Sample));
    auto back = rcIrfft(bins, x.length);
    assert(back.length == x.length);
    foreach (i, v; back[]) assert(abs(v - x[i]) < 1e-12);
    auto again = rcRfft(back);
    assert(again.length == bins.length);
    auto signal = rcslice!double(x.length);
    foreach (i, v; x) signal[i] = v;
    const view = signal;
    auto spectrum = rcRfft(view);
    static assert(is(typeof(spectrum) == typeof(rcslice!Sample(4))));
    auto y = rcIrfft(spectrum, x.length);
    static assert(is(typeof(y) == typeof(signal)));
    foreach (i, v; x) assert(abs(y[i] - v) < 1e-12);
    assert(rcRfft(x[0 .. 0]).length == 0);
    assert(rcIrfft(bins[], 2).length == 0);
    auto dc = rcRfft(x[1 .. 2]);
    assert(dc[0] == Sample(1, 0));
    auto restored = rcIrfft(dc, 1);
    assert(restored[0] == 1);
}

void main()
{
    static foreach (n; [1, 2, 7, 8, 9, 22, 97, 511])
    {
        checkInto!(float, n)();
        checkInto!(double, n)();
    }
    checkGC();
    checkCleanup();
    checkFailures();
    checkAllocator(Mallocator.instance);
    InSituRegion!4096 region;
    checkAllocator(region);
    version (MirRC) checkRC();
}
