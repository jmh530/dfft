// Compare the released plan methods with the optional UFCS surface.
module native_plan_check;

import dfft : FftPlan, RealPlan, ComplexPlan, GeneralRealPlan, GeneralPlan, Sample;
import plan_ops;
import std.complex : Complex, abs;
import std.math : abs;
import std.experimental.allocator : dispose;
import std.experimental.allocator.mallocator : Mallocator;
import core.memory : GC;

private void radixTwo(T, size_t n)(ref const ComplexPlan!T c, ref const RealPlan!T r)
    @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    Z[n] x, bins, expected;
    x[] = Z(0, 0);
    x[n-1] = Z(1, -1);
    c.forward(x[], expected[]);
    assert(c.fftInto(x, bins));
    assert(expected == bins);
    assert(c.ifftInto(bins, bins));
    foreach (i, z; bins) assert(abs(z - x[i]) < 100 * T.epsilon);
    assert(c.fftInto(x, x));
    assert(x == expected);
    assert(c.ifftInto(x, bins));

    T[n] signal, back;
    Z[n/2+1] half, reference;
    Z[n/2] work;
    signal[] = 0;
    signal[n-1] = 1;
    r.forward(signal[], reference[]);
    assert(r.rfftInto(signal, half));
    assert(half == reference);
    assert(r.irfftInto(half, back, work));
    foreach (i, v; back) assert(abs(v - signal[i]) < 100 * T.epsilon);
    static if (n > 1) assert(!r.irfftInto(half, back, null));
    else assert(r.irfftInto(half, back, null));
}

private void general(T, size_t n)(ref const GeneralPlan!T p, ref const GeneralRealPlan!T r)
    @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    enum cs = GeneralPlan!T.requirements(n);
    enum rs = GeneralRealPlan!T.requirements(n);
    Z[cs.scratchLength] work;
    Z[cs.realScratchLength] full;
    Z[rs.scratchLength] packed;
    Z[n] data, bins, reference;
    data[] = Z(0, 0);
    data[n-1] = Z(1, -1);
    reference = data;
    p.forward(reference[], work[]);
    assert(p.fftInto(data, bins, work));
    assert(bins == reference);
    assert(p.ifftInto(bins, bins, work));
    foreach (i, z; bins) assert(abs(z - data[i]) < 100 * T.epsilon);
    static if (cs.scratchLength)
        assert(!p.fftInto(data, bins, null));
    else assert(p.fftInto(data, bins, null));

    T[n] x, y;
    x[] = 0;
    x[n-1] = 1;
    Z[n/2+1] half, expected;
    p.forwardReal(x[], expected[], full[]);
    half[] = Z(3, 0);
    assert(!p.rfftInto(x, half, work));
    assert(half[0] == Z(3, 0));
    assert(p.rfftInto(x, half, full));
    assert(half == expected);
    assert(p.irfftInto(half, y, full));
    foreach (i, v; y) assert(abs(v - x[i]) < 100 * T.epsilon);
    r.forward(x[], expected[], packed[]);
    assert(r.rfftInto(x, half, packed[0 .. rs.forwardScratchLength]));
    assert(half == expected);
    assert(r.irfftInto(half, y, packed));
    foreach (i, v; y) assert(abs(v - x[i]) < 100 * T.epsilon);
}

private void check(T, size_t n)()
{
    const p = GeneralPlan!T(n);
    const r = GeneralRealPlan!T(n);
    const before = GC.allocatedInCurrentThread;
    general!(T, n)(p, r);
    assert(GC.allocatedInCurrentThread == before);
    static if (!(n & (n - 1)))
    {
        const c = ComplexPlan!T(n);
        const realPlan = RealPlan!T(n);
        radixTwo!(T, n)(c, realPlan);
    }
    alias Z = Complex!T;
    Z[n] data;
    data[] = Z(1, -1);
    auto bins = p.fft(data);
    assert(bins.length == n);
    auto back = p.ifft(bins);
    foreach (v; back) assert(abs(v - data[0]) < 100 * T.epsilon);
    T[n] x;
    x[] = 0;
    x[n-1] = 1;
    auto half = p.rfft(x);
    assert(half.length == n/2+1);
    auto y = p.irfft(half);
    assert(y.length == n);
    foreach (i, v; y) assert(abs(v - x[i]) < 100 * T.epsilon);
    auto a = Mallocator.instance;
    auto result = r.makeRfft(a, x);
    scope(exit) a.dispose(result);
    auto restored = r.makeIrfft(a, result);
    scope(exit) a.dispose(restored);
    assert(restored.length == n);
    foreach (i, v; restored) assert(abs(v - x[i]) < 100 * T.epsilon);
    version (MirRC)
    {
        import plan_rc;
        auto rcBins = p.rcRfft(x);
        auto rcBack = p.rcIrfft(rcBins);
        assert(rcBack.length == n);
        foreach (i, v; rcBack[]) assert(abs(v - x[i]) < 100 * T.epsilon);
    }
}

private void checkOverlap() @system
{
    auto r = GeneralRealPlan!double(8);
    Sample[5] bins;
    Sample[4] scratch;
    bins[] = Sample(1, -1);
    scratch[] = Sample(2, -2);
    const before = bins;
    const original = scratch;
    auto aliasBins = (cast(double[]) bins[])[0 .. 8];
    auto aliasWork = cast(double[]) scratch[];
    assert(!r.rfftInto(aliasBins, bins, scratch));
    assert(!r.irfftInto(bins, aliasBins, scratch));
    assert(!r.rfftInto(aliasWork, bins, scratch));
    assert(!r.irfftInto(bins, aliasWork, scratch));
    assert(bins == before && scratch == original);
}

void main()
{
    checkOverlap();
    static foreach (n; [1, 2, 7, 8, 9, 22, 97])
    {
        check!(float, n)();
        check!(double, n)();
    }
    auto c = FftPlan(8);
    Sample[8] x;
    x[] = Sample(1, 0);
    assert(c.fftInto(x, x));
    assert(x[0] == Sample(8, 0));
}
