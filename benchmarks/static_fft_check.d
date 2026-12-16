module static_fft_check;

import static_fft;
import dfft : Sample, GeneralRealPlan;
import std.complex : Complex, abs;
import std.math : abs;
import core.memory : GC;

private void check(T, size_t n)() @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    T[n] signal;
    Z[n] data;
    foreach (i; 0 .. n)
    {
        signal[i] = T(i == n - 1);
        data[i] = Z(signal[i], -signal[i]);
    }
    const original = signal;
    const copy = data;
    auto bins = rfft(signal);
    auto full = fft(data);
    static assert(is(typeof(bins) == Z[n / 2 + 1]));
    static assert(is(typeof(full) == Z[n]));
    static assert(!__traits(compiles, irfft!(n + 2)(bins)));
    assert(signal == original && data == copy);
    assert(abs(bins[0].re - 1) < 100 * T.epsilon);
    assert(abs(full[0] - Z(1, -1)) < 100 * T.epsilon);
    const spectrum = bins;
    const entire = full;
    auto realBack = irfft!n(spectrum);
    auto complexBack = inverseFft(entire);
    static assert(is(typeof(realBack) == T[n]));
    static assert(is(typeof(complexBack) == Z[n]));
    foreach (i; 0 .. n)
    {
        assert(abs(realBack[i] - signal[i]) < 100 * T.epsilon);
        assert(abs(complexBack[i] - data[i]) < 100 * T.epsilon);
    }
}

private void checkDynamic() @safe
{
    immutable double[8] signal = [1, 2, 3, 4, 5, 6, 7, 8];
    auto bins = rfft(signal);
    static assert(is(typeof(bins) == Sample[5]));
    static assert(is(typeof(rfft([1.0, 2.0])) == Sample[2]));
    auto dynamicBins = rfft(signal[]);
    static assert(is(typeof(dynamicBins) == Sample[]));
    assert(dynamicBins == bins[]);
    auto back = irfft(bins, signal.length);
    static assert(is(typeof(back) == double[]));
    foreach (i, x; back) assert(abs(x - signal[i]) < 1e-12);
    auto complexBins = fft(bins[]);
    static assert(is(typeof(complexBins) == Sample[]));
    assert(complexBins == fft(bins)[]);
    auto values = inverseFft(complexBins);
    static assert(is(typeof(values) == Sample[]));
    assert(values == inverseFft(fft(bins))[]);
}

private void checkWorkspace(T, size_t n)() @system
{
    alias Z = Complex!T;
    enum spec = GeneralRealPlan!T.requirements(n);
    enum forwardBytes = (spec.tableLength + spec.forwardScratchLength) * Z.sizeof;
    enum inverseBytes = (spec.tableLength + spec.scratchLength) * Z.sizeof;
    T[n] signal;
    signal[] = 0;
    signal[1] = 1;
    const before = GC.allocatedInCurrentThread;
    auto bins = rfft(signal);
    const middle = GC.allocatedInCurrentThread;
    auto back = irfft!n(bins);
    const after = GC.allocatedInCurrentThread;
    static assert(is(typeof(back) == T[n]));
    assert((middle > before) == (forwardBytes > 32 * 1024));
    assert((after > middle) == (inverseBytes > 32 * 1024));
    foreach (i, x; back) assert(abs(x - signal[i]) < 100 * T.epsilon);

    version (ReportWorkspace)
    {
        import std.stdio : writefln;
        writefln("%s,%s,%s,%s,%s,%s", T.stringof, n, forwardBytes, inverseBytes,
            middle - before, after - middle);
    }
}

private void checkComplexHeap() @system
{
    Sample[511] signal;
    signal[] = Sample(0, 0);
    signal[1] = Sample(1, -1);
    const before = GC.allocatedInCurrentThread;
    auto bins = fft(signal);
    const middle = GC.allocatedInCurrentThread;
    auto back = inverseFft(bins);
    assert(middle > before && GC.allocatedInCurrentThread > middle);
    foreach (i, z; back) assert(abs(z - signal[i]) < 1e-12);
}

void main()
{
    static foreach (n; [1, 2, 7, 8, 9, 22, 97, 240])
    {
        check!(float, n)();
        check!(double, n)();
    }
    checkDynamic();
    checkComplexHeap();
    version (ReportWorkspace)
    {
        import std.stdio : writeln;
        writeln("type,length,forward_payload,inverse_payload,forward_gc,inverse_gc");
    }
    static foreach (n; [511, 512, 513, 2048, 4096, 8192])
        checkWorkspace!(double, n)();
    checkWorkspace!(float, 511)();
}
