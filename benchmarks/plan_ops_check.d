module plan_ops_check;

import plan_ops;
import core.memory : GC;
import std.complex : Complex, abs;
import std.math : abs;
import std.experimental.allocator : dispose;
import std.experimental.allocator.mallocator : Mallocator;
import std.experimental.allocator.building_blocks.region : InSituRegion;
import std.exception : assertThrown;

private void repeat(T, size_t n)(ref const FftRealPlan!T r, ref const FftComplexPlan!T c)
    @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    enum rs = FftRealPlan!T.requirements(n);
    enum cs = FftComplexPlan!T.requirements(n);
    T[n] x, y;
    Z[rs.bins] bins;
    Z[rs.scratchLength] rw;
    Z[n] data, spectrum, original;
    Z[cs.scratchLength] cw;
    static assert(!__traits(compiles, c.rfftInto(x, bins, rw)));
    static assert(!__traits(compiles, r.fftInto(data, spectrum, cw)));
    foreach (j; 0 .. 3)
    {
        x[] = 0;
        x[j % n] = 1;
        data[] = Z(0, 0);
        data[j % n] = Z(1, -1);
        original = data;
        assert(r.rfftInto(x, bins, rw[0 .. rs.forwardScratchLength]));
        assert(abs(bins[0].re - 1) < 100 * T.epsilon);
        assert(irfftInto(r, bins, y, rw));
        foreach (i, v; y) assert(abs(v - T(i == j % n)) < 100 * T.epsilon);
        assert(fftInto(c, data, spectrum, cw));
        assert(data == original);
        assert(abs(spectrum[0] - Z(1, -1)) < 100 * T.epsilon);
        assert(c.fftInto(data, data, cw));
        assert(data == spectrum);
        assert(c.ifftInto(data, data, cw));
        foreach (i, v; data) assert(abs(v - original[i]) < 100 * T.epsilon);
    }
}

private void check(T, size_t n)()
{
    alias Z = Complex!T;
    const r = FftRealPlan!T(n);
    const c = FftComplexPlan!T(n);
    const before = GC.allocatedInCurrentThread;
    repeat!(T, n)(r, c);
    assert(before == GC.allocatedInCurrentThread);

    T[n] x;
    x[] = 0;
    x[n-1] = 1;
    auto bins = r.rfft(x);
    auto y = r.irfft(bins);
    static assert(is(typeof(bins) == Z[n/2+1]));
    static assert(is(typeof(y) == T[]));
    assert(y.length == n);
    auto fromSlice = rfft(r, x[]);
    static assert(is(typeof(fromSlice) == Z[]));
    assert(fromSlice == bins[]);
    assert(r.rfftInto(x, bins));
    assert(r.irfftInto(bins, y));
    foreach (i, v; y) assert(abs(v - x[i]) < 100 * T.epsilon);
    auto oneOff = rfft(x);
    assert(rfftInto(x, oneOff));
    auto restored = irfft!n(oneOff);
    foreach (i, v; restored) assert(abs(v - x[i]) < 100 * T.epsilon);

    Z[n] z;
    z[] = Z(0, 0);
    z[n-1] = Z(2, 1);
    auto full = c.fft(z);
    auto back = c.ifft(full);
    static assert(is(typeof(back) == Z[n]));
    assert(c.fftInto(z, full));
    assert(c.ifftInto(full, back));
    auto dynamicBins = c.fft(z[]);
    auto dynamicBack = c.ifft(dynamicBins);
    static assert(is(typeof(dynamicBack) == Z[]));
    auto expected = fft(z[]);
    foreach (i, v; back)
    {
        assert(abs(v - z[i]) < 100 * T.epsilon);
        assert(abs(dynamicBack[i] - v) < 100 * T.epsilon);
        assert(abs(full[i] - expected[i]) < 100 * T.epsilon);
    }
}

private void failures()
{
    alias Z = Complex!double;
    auto c = FftComplexPlan!double(7);
    auto r = FftRealPlan!double(22);
    auto invalid = FftComplexPlan!double(0);
    Z[8] data;
    data[] = Z(9, 1);
    Z[35] w;
    assert(!invalid.fftInto(data, data, w));
    assert(!c.fftInto(data[0 .. 7], data[1 .. 8], w));
    assert(!c.ifftInto(data[0 .. 7], data[0 .. 7], data[]));
    assert(!c.fftInto(data[0 .. 7], data[0 .. 7], w[0 .. 6]));
    assertThrown!Exception(c.fft(data));
    foreach (v; data) assert(v == Z(9, 1));
    Z[12] bins;
    bins[] = Z(3, 4);
    double[22] x;
    x[] = 7;
    assert(!r.rfftInto(x, bins, w[0 .. 23]));
    assert(!r.rfftInto(x, bins[1 .. $]));
    assert(!r.irfftInto(bins, x, w[0 .. 34]));
    assert(!r.irfftInto(bins, x[1 .. $]));
    foreach (v; bins) assert(v == Z(3, 4));
    foreach (v; x) assert(v == 7);
}

private void manual(ref const FftRealPlan!double r, ref const FftComplexPlan!double c)
    @system @nogc
{
    alias Z = Complex!double;
    double[22] x;
    x[] = 0;
    x[1] = 1;
    auto a = Mallocator.instance;
    auto bins = r.makeRfft(a, x);
    scope(exit) a.dispose(bins);
    auto back = r.makeIrfft(a, bins);
    scope(exit) a.dispose(back);
    assert(back.length == x.length && abs(back[1] - 1) < 1e-12);

    Z[7] z;
    z[] = Z(0, 0);
    z[1] = Z(1, -1);
    // Two results plus scratch fit. There is no room for new tables.
    InSituRegion!(3 * z.sizeof, Z.alignof) arena;
    auto spectrum = c.makeFft(arena, z);
    scope(exit) arena.dispose(spectrum);
    auto result = c.makeIfft(arena, spectrum);
    scope(exit) arena.dispose(result);
    assert(result.length == 7 && abs(result[1] - z[1]) < 1e-12);
    InSituRegion!(z.sizeof, Z.alignof) small;
    assert(c.makeFft(small, z) is null);
    assert(small.allocate(z.sizeof).length == z.sizeof);
    auto once = makeFft(a, z);
    scope(exit) a.dispose(once);
    assert(once == spectrum);
}

version (MirRC)
{
    import plan_rc;
    import mir.rc.array : RCArray;
    import mir.ndslice.allocation : rcslice;

    private void counted() @safe @nogc
    {
        alias Z = Complex!double;
        auto r = FftRealPlan!(double, RCArray)(22);
        auto c = FftComplexPlan!(double, rcslice)(7);
        double[22] x;
        x[] = 0;
        x[1] = 1;
        const bins = r.rcRfft(x);
        auto back = r.rcIrfft(bins);
        static assert(is(typeof(back) == RCArray!double));
        assert(back.length == 22 && abs(back[1] - 1) < 1e-12);
        assert(r.rcRfft(x[1 .. $]).length == 0);
        auto view = x;
        auto realVector = back.asSlice;
        auto half = r.rcRfft(realVector);
        auto restored = r.rcIrfft(half);
        static assert(is(typeof(restored) == typeof(realVector)));
        auto work = rcslice!Z(r.spec.scratchLength);
        assert(r.rfftInto(realVector, half, work));
        assert(r.irfftInto(half, view, work));
        assert(abs(view[1] - 1) < 1e-12);
        auto z = rcslice!Z(7);
        foreach (i; 0 .. 7) z[i] = Z(i == 1, 0);
        const full = c.rcFft(z);
        auto y = c.rcIfft(full);
        static assert(is(typeof(y) == typeof(z)));
        assert(abs(y[1] - Z(1, 0)) < 1e-12);
        auto one = rcFft(z);
        assert(one.length == full.length);
        assert(c.fftInto(z, z, work));
        assert(c.ifftInto(z, z, work));
    }
}

void main()
{
    static foreach (n; [1, 2, 7, 8, 9, 22, 97])
    {
        check!(float, n)();
        check!(double, n)();
    }
    failures();
    auto r = FftRealPlan!double(22);
    auto c = FftComplexPlan!double(7);
    manual(r, c);
    version (MirRC) counted();
}
