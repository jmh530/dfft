module mir_buffers;

import dfft;
import dfft_mir;
import mir.ndslice.allocation : rcslice, slice;
import mir.ndslice.dynamic : strided;
import mir.rc.array : RCArray;
import std.complex : Complex, abs;
import std.math : abs;

private R success(R)(FftResult!R result, size_t expected) @safe pure nothrow @nogc
{
    assert(result.status == FftStatus.success);
    assert(result.value.length == expected);
    return result.value;
}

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
    try
    {
        realPlan.rcRfft(x[1 .. $]);
        assert(0);
    }
    catch (FftException e) { assert(e.status == FftStatus.lengthMismatch); }
    auto half = rcRfft(x);
    static assert(is(typeof(half) == RCArray!Z));
    auto back = irfft(half, n);
    auto restored = realPlan.irfft(half);
    auto attempted = tryRfft(x);
    static assert(is(typeof(attempted.value) == Z[]));
    assert(attempted.status == FftStatus.success && attempted.value == bins);
    assert(success(realPlan.tryRfft(x), x.length / 2 + 1) == bins);
    assert(success(tryIrfft(half, n), x.length) == back);
    assert(success(realPlan.tryIrfft(half), x.length) == restored);
    assert(tryIrfft(half, n + 2).status == FftStatus.lengthMismatch);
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
    assert(success(tryFft(data), data.length) == full);
    assert(success(plan.tryFft(data), data.length) == full);
    assert(success(tryIfft(spectrum), data.length) == samples);
    assert(success(plan.tryIfft(spectrum), data.length) == samples);
    assert(samples == plan.ifft(spectrum));
    foreach (i; 0 .. n) assert(abs(samples[i] - data[i]) < 100 * T.epsilon);
    assert(realPlan.tryRfftInto(x, half) == FftStatus.success);
    assert(tryIrfftInto(half, x) == FftStatus.success);
    realPlan.rfftInto(x, half);
    irfftInto(half, x);
    auto shortOutput = RCArray!Z(1);
    const failure = realPlan.tryRfftInto(x, shortOutput);
    assert(failure == FftStatus.lengthMismatch);
    try
    {
        realPlan.rfftInto(x, shortOutput);
        assert(0);
    }
    catch (FftException e) assert(e.status == failure);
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
    // The two round trips above may have rounded x. Compare views of the
    // same current samples exactly, and use a tolerance for the original.
    const current = rfft(x.lightScope.field);
    assert(rfft(readOnly) == current);
    assert(rfft(x[0 .. n]) == current);
    foreach (i, z; current) assert(abs(z - bins[i]) < 100 * T.epsilon);
}

private void buffers() @safe @nogc
{
    enum n = 7;
    auto plan = success(tryPrepareFft!RCArray(FftComplexPlan!double.requirements(n)), n);
    auto x = rcslice!double(n);
    x.lightScope.field[] = 1;
    auto half = RCArray!Sample(4);
    auto work = rcslice!Sample(irfftWorkspaceLength!double(n));
    assert(tryRfftInto(x, half, work) == FftStatus.success);
    assert(abs(half[0].re - n) < 1e-12);
    double[n] back;
    assert(plan.tryIrfftInto(half, back, work) == FftStatus.success);
    foreach (v; back) assert(abs(v - 1) < 1e-12);
    assert(plan.tryRfftInto(back, half, work) == FftStatus.success);
    assert(tryIrfftInto(half, x, work) == FftStatus.success);
    auto data = RCArray!Sample(n);
    foreach (ref v; data[]) v = Sample(1, 0);
    Sample[n] output;
    assert(tryFftInto(data, output, work) == FftStatus.success);
    assert(plan.tryIfftInto(output, data, work) == FftStatus.success);
    assert(plan.tryFftInto(data, data, work) == FftStatus.success);
    assert(tryIfftInto(data, data, work) == FftStatus.success);
    foreach (v; data[]) assert(abs(v - Sample(1, 0)) < 1e-12);
    auto shortWork = RCArray!Sample(1);
    assert(plan.tryFftInto(data, data, shortWork) == FftStatus.insufficientWorkspace);
    assert(plan.tryFftInto(data, data, data) == FftStatus.overlap);
    assert(plan.tryFftInto(data, data, null) == FftStatus.insufficientWorkspace);
    auto overlap = rcslice!Sample(n + 1);
    overlap.lightScope.field[] = Sample(2, 0);
    assert(plan.tryFftInto(overlap[0 .. n], overlap[1 .. $], work) == FftStatus.overlap);
    foreach (v; overlap.lightScope.field) assert(v == Sample(2, 0));
    assert(plan.tryFftInto(data, work[0 .. n], work) == FftStatus.overlap);
    assert(plan.tryFftInto(output, output, work) == FftStatus.success);
    foreach (v; data[]) assert(abs(v - Sample(1, 0)) < 1e-12);
}

private void allocator(T)() @system nothrow @nogc
{
    import std.experimental.allocator : dispose;
    import std.experimental.allocator.mallocator : Mallocator;
    import std.experimental.allocator.building_blocks.region : InSituRegion;
    alias Z = Complex!T;
    alias a = Mallocator.instance;
    auto plan = success(tryPrepareFft!RCArray(FftComplexPlan!T.requirements(8)), 8);
    auto x = rcslice!T(8);
    x.lightScope.field[] = 1;
    auto bins = success(tryMakeRfft(a, x), x.length / 2 + 1);
    scope(exit) a.dispose(bins);
    auto half = success(tryRcRfft(x), x.length / 2 + 1);
    assert(bins == half[]);
    auto more = success(plan.tryMakeRfft(a, x), x.length / 2 + 1);
    scope(exit) a.dispose(more);
    assert(more == bins);
    auto oneOff = success(tryMakeIrfft(a, half, x.length), x.length);
    scope(exit) a.dispose(oneOff);
    assert(oneOff == x.lightScope.field);
    auto back = success(plan.tryMakeIrfft(a, half), x.length);
    scope(exit) a.dispose(back);
    assert(back == x.lightScope.field);
    auto data = RCArray!Z(8);
    foreach (ref v; data[]) v = Z(1, 0);
    assert(plan.tryFftInto(data, data, null) == FftStatus.success);
    assert(plan.tryIfftInto(data, data, null) == FftStatus.success);
    auto full = success(plan.tryMakeFft(a, data), data.length);
    scope(exit) a.dispose(full);
    auto rcSpectrum = success(tryRcFft(data), data.length);
    auto restored = success(tryMakeIfft(a, rcSpectrum), data.length);
    scope(exit) a.dispose(restored);
    assert(restored == data[]);
    auto spectrum = success(tryMakeFft(a, data), data.length);
    scope(exit) a.dispose(spectrum);
    assert(full == spectrum);
    auto other = success(plan.tryMakeIfft(a, rcSpectrum), data.length);
    scope(exit) a.dispose(other);
    assert(other == data[]);
    // Leave room for alignment padding, but not for the FFT workspace.
    InSituRegion!(5 * Z.sizeof + Z.alignof, Z.alignof) region;
    assert(tryMakeRfft(region, x).status == FftStatus.insufficientWorkspace);
    auto reclaimed = region.allocate(5 * Z.sizeof);
    assert(reclaimed.length == 5 * Z.sizeof);
    region.deallocate(reclaimed);
}

// With DIP1008 the throwing path can also run without the GC. Catch the
// exception here so the caller remains nothrow.
static if (__traits(compiles, () @nogc { throw new Exception("test"); }))
private void checkNogcThrows(ref const FftRealPlan!double plan) @safe @nogc nothrow
{
    double[8] input;
    input[] = 1;
    Sample[5] output;
    Sample[4] tables;
    auto spec = plan.spec;
    auto mir = RCArray!Sample(5);
    try
    {
        auto owned = prepareFft!RCArray(spec);
        assert(owned.spec == spec);
        rfftInto(input, output, tables);
        plan.rfftInto(input, output, null);
        if (!spec.initialize(tables)) assert(0);
        spec.rfftInto(tables, input, output, null);
        plan.rfftInto(input, mir, null);
        auto bins = plan.rcRfft(input);
        auto back = plan.rcIrfft(bins);
        assert(back[] == input[]);
        assert(mir[0].re == 8 && output[0] == mir[0]);
        plan.rfftInto(input, output[1 .. $], null);
        assert(0);
    }
    catch (Exception e)
    {
        auto failure = cast(FftException) e;
        assert(failure && failure.status == FftStatus.lengthMismatch);
    }
}

static if (__traits(compiles, () @nogc { throw new Exception("test"); }))
private void checkAllocatorThrows() @system nothrow @nogc
{
    import std.experimental.allocator.building_blocks.region : InSituRegion;
    InSituRegion!(5 * Sample.sizeof, Sample.alignof) region;
    auto x = rcslice!double(8);
    try
    {
        makeRfft(region, x);
        assert(0);
    }
    catch (Exception e)
    {
        auto failure = cast(FftException) e;
        assert(failure && failure.status == FftStatus.insufficientWorkspace);
    }
    assert(region.allocate(5 * Sample.sizeof).length == 5 * Sample.sizeof);
}

void main()
{
    static if (is(typeof(checkNogcThrows)))
    {
        auto plan = FftRealPlan!double(8);
        checkNogcThrows(plan);
        checkAllocatorThrows();
    }
    check!(float, 8)();
    check!(double, 7)();
    check!(real, 7)();
    check!(real, 8)();
    buffers();
    allocator!double();
    allocator!real();
}
