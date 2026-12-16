module mir_buffers;

import dfft;
import dfft_mir;
import mir.ndslice.allocation : rcslice, slice;
import mir.ndslice.dynamic : strided;
import mir.rc.array : RCArray;
import std.complex : Complex, abs;
import std.math : abs;

private void check(T, size_t n)() @safe
{
    alias Z = Complex!T;
    auto realPlan = FftRealPlan!T(n);
    auto plan = FftComplexPlan!T(n);
    auto x = slice!T(n);
    x.lightScope.field[] = 0;
    x[n - 1] = 1;
    const bins = rfft(x);
    static assert(is(typeof(bins) == const(Z[])));
    assert(realPlan.rfft(x) == bins);
    auto half = rcRfft(x);
    static assert(is(typeof(half) == RCArray!Z));
    auto back = irfft(half, n);
    auto restored = realPlan.irfft(half);
    foreach (i; 0 .. n)
    {
        assert(abs(x[i] - back[i]) < 100 * T.epsilon);
        assert(abs(x[i] - restored[i]) < 100 * T.epsilon);
    }

    auto data = RCArray!Z(n);
    foreach (ref v; data[]) v = Z(0, 0);
    data[n - 1] = Z(1, -1);
    auto full = fft(data);
    static assert(is(typeof(full) == Z[]));
    assert(full == plan.fft(data));
    const spectrum = rcFft(data);
    auto samples = ifft(spectrum);
    assert(samples == plan.ifft(spectrum));
    foreach (i; 0 .. n) assert(abs(samples[i] - data[i]) < 100 * T.epsilon);
    assert(realPlan.rfftInto(x, half));
    assert(irfftInto(half, x));
    T[n] native;
    native[] = 0;
    static assert(is(typeof(rfft(native)) == Z[n / 2 + 1]));
    static assert(is(typeof(plan.rfft(native[])) == Z[]));
    static assert(is(typeof(plan.irfft!n(rfft(native))) == T[n]));
    static assert(!__traits(compiles, rfft(slice!T(2, 2))));
    auto spaced = x.strided(2);
    static assert(!__traits(compiles, rfft(spaced)));
    static assert(!__traits(compiles, realPlan.rfftInto(spaced, half)));
    const readOnly = x;
    assert(rfft(readOnly) == bins);
    assert(rfft(x[0 .. n]) == bins);
}

private void buffers() @safe @nogc
{
    enum n = 7;
    auto plan = prepareFft!RCArray(FftComplexPlan!double.requirements(n));
    auto x = rcslice!double(n);
    x.lightScope.field[] = 1;
    auto half = RCArray!Sample(4);
    auto work = rcslice!Sample(irfftWorkspaceLength!double(n));
    assert(rfftInto(x, half, work));
    assert(abs(half[0].re - n) < 1e-12);
    double[n] back;
    assert(plan.irfftInto(half, back, work));
    foreach (v; back) assert(abs(v - 1) < 1e-12);
    assert(plan.rfftInto(back, half, work));
    assert(irfftInto(half, x, work));
    auto data = RCArray!Sample(n);
    foreach (ref v; data[]) v = Sample(1, 0);
    Sample[n] output;
    assert(fftInto(data, output, work));
    assert(plan.ifftInto(output, data, work));
    assert(plan.fftInto(data, data, work));
    assert(ifftInto(data, data, work));
    foreach (v; data[]) assert(abs(v - Sample(1, 0)) < 1e-12);
    auto shortWork = RCArray!Sample(1);
    assert(!plan.fftInto(data, data, shortWork));
    assert(!plan.fftInto(data, data, data));
    assert(!plan.fftInto(data, data, null));
    auto overlap = rcslice!Sample(n + 1);
    overlap.lightScope.field[] = Sample(2, 0);
    assert(!plan.fftInto(overlap[0 .. n], overlap[1 .. $], work));
    foreach (v; overlap.lightScope.field) assert(v == Sample(2, 0));
    assert(!plan.fftInto(data, work[0 .. n], work));
    assert(plan.fftInto(output, output, work));
    foreach (v; data[]) assert(abs(v - Sample(1, 0)) < 1e-12);
}

private void allocator() @system @nogc
{
    import std.experimental.allocator : dispose;
    import std.experimental.allocator.mallocator : Mallocator;
    import std.experimental.allocator.building_blocks.region : InSituRegion;
    alias a = Mallocator.instance;
    auto plan = prepareFft!RCArray(FftComplexPlan!double.requirements(8));
    auto x = rcslice!double(8);
    x.lightScope.field[] = 1;
    auto bins = makeRfft(a, x);
    scope(exit) a.dispose(bins);
    auto half = rcRfft(x);
    assert(bins == half[]);
    auto more = plan.makeRfft(a, x);
    scope(exit) a.dispose(more);
    assert(more == bins);
    auto oneOff = makeIrfft(a, half, x.length);
    scope(exit) a.dispose(oneOff);
    assert(oneOff == x.lightScope.field);
    auto back = plan.makeIrfft(a, half);
    scope(exit) a.dispose(back);
    assert(back == x.lightScope.field);
    auto data = RCArray!Sample(8);
    foreach (ref v; data[]) v = Sample(1, 0);
    assert(plan.fftInto(data, data, null));
    assert(plan.ifftInto(data, data, null));
    auto full = plan.makeFft(a, data);
    scope(exit) a.dispose(full);
    auto restored = makeIfft(a, rcFft(data));
    scope(exit) a.dispose(restored);
    assert(restored == data[]);
    auto spectrum = makeFft(a, data);
    scope(exit) a.dispose(spectrum);
    assert(full == spectrum);
    auto other = plan.makeIfft(a, rcFft(data));
    scope(exit) a.dispose(other);
    assert(other == data[]);
    InSituRegion!(5 * Sample.sizeof, Sample.alignof) region;
    assert(makeRfft(region, x) is null);
    auto reclaimed = region.allocate(5 * Sample.sizeof);
    assert(reclaimed.length == 5 * Sample.sizeof);
    region.deallocate(reclaimed);
}

void main()
{
    check!(float, 8)();
    check!(double, 7)();
    buffers();
    allocator();
}
