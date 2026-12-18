module mir_results;

import dfft;
import dfft_mir;
import mir.ndslice.allocation : rcslice;
import mir.rc.array : RCArray;
import std.complex : abs;
import std.math : abs;

private R success(R)(FftResult!R result) @safe nothrow @nogc
{
    assert(result.status == FftStatus.success && result.value.length);
    return result.value;
}

private auto withoutDC(scope const(double)[] x) @safe nothrow @nogc
{
    auto bins = success(tryRcRfft(x));
    return bins.asSlice[1 .. $];
}

// The original plan, input and scratch owners all die here. Only the
// returned plan copy and the owning spectrum may be used by the caller.
private auto localSpectrum(P)(ref P copy) @safe nothrow @nogc
{
    auto original = success(tryPrepareFft!RCArray(FftRealPlan!double.requirements(7)));
    copy = original;
    scope input = RCArray!double(7);
    foreach (i; 0 .. input.length) input[i] = i + 1;
    return original.tryRcRfft(input);
}

private void checkRetainedOwners() @safe nothrow @nogc
{
    alias Plan = typeof(tryPrepareFft!RCArray(FftRealPlan!double.requirements(7)).value);
    auto copy = Plan.init;
    auto result = localSpectrum(copy);
    static assert(is(typeof(result.value) == RCArray!Sample));
    assert(result.status == FftStatus.success && result.value.length == 4);
    auto bins = result.value;
    result = typeof(result).init;
    foreach (iteration; 0 .. 2)
    {
        auto back = success(copy.tryRcIrfft(bins));
        assert(back.length == 7);
        foreach (i, v; back[]) assert(abs(v - (i + 1)) < 1e-12);
    }
}

// A pointer-backed Slice can accept a shape without allocating any
// coefficients. Reject that empty backing store before initialization.
private void checkMissingStorage() @safe nothrow @nogc
{
    import mir.ndslice.slice : Slice;
    alias View = Slice!(Sample*);
    enum spec = FftRealPlan!double.requirements(7);
    static if (__traits(compiles, tryPrepareFft!View(spec)))
    {
        auto result = tryPrepareFft!View(spec);
        assert(result.status == FftStatus.insufficientTables && !result.value.length);
    }
}

private void checkBackend() @safe nothrow @nogc
{
    static struct Identity
    {
        enum inPlace = false;
        static bool supports(size_t n) @safe pure nothrow @nogc { return n == 1; }
        this(size_t n) @safe nothrow @nogc { assert(n == 1); }
        void execute(bool inverse)(scope const(Sample)[] x, scope Sample[] y)
            const @safe nothrow @nogc
        {
            y[0] = x[0];
        }
    }
    auto plan = FftComplexPlan!(double, Identity).tryCreate(1).value;
    auto input = RCArray!Sample(1);
    input[0] = Sample(3, 4);
    auto bins = success(plan.tryRcFft(input));
    auto restored = success(plan.tryRcIfft(bins.asSlice));
    assert(restored[0] == input[0]);
    auto signal = success(plan.tryRcIrfft(bins));
    assert(signal[0] == 3);
    auto realPlan = FftRealPlan!(double, Identity).tryCreate(1).value;
    auto half = success(realPlan.tryRcRfft(signal.asSlice));
    assert(half[0] == Sample(3, 0));
    Sample[2] work;
    assert(realPlan.tryRfftInto(signal, bins, work) == FftStatus.success);
    assert(bins[0] == half[0]);
}

void main() @safe nothrow @nogc
{
    checkBackend();
    checkMissingStorage();
    checkRetainedOwners();
    double[7] x = [1, 2, 3, 4, 5, 6, 7];
    auto bins = success(tryRcRfft(x));
    static assert(is(typeof(bins) == RCArray!Sample));
    auto back = success(tryRcIrfft(bins, x.length));
    static assert(is(typeof(back) == RCArray!double));
    assert(back.length == x.length);
    foreach (i, v; back[]) assert(abs(v - x[i]) < 1e-12);
    assert(tryRcIrfft(bins, 10).status == FftStatus.lengthMismatch);
    assert(tryRcRfft(x[0 .. 0]).status == FftStatus.unsupportedLength);
    auto emptyPlan = FftRealPlan!double.init;
    assert(emptyPlan.tryRcRfft(x).status == FftStatus.invalidPlan);

    auto plan = success(tryPrepareFft!RCArray(FftRealPlan!double.requirements(7)));
    auto padded = rcslice!double(9);
    auto signal = padded[1 .. $-1];
    signal.lightScope.field[] = x[];
    auto half = success(plan.tryRcRfft(signal));
    static assert(is(typeof(half) == RCArray!Sample));
    auto view = half.asSlice;
    assert(view.lightScope.field.ptr == half[].ptr);
    auto restored = success(plan.tryRcIrfft(view));
    static assert(is(typeof(restored) == RCArray!double));
    assert(restored.length == x.length);
    foreach (i, v; restored[]) assert(abs(v - x[i]) < 1e-12);
    auto retained = withoutDC(x);
    assert(retained.lightScope.field == bins[][1 .. $]);
    auto invalid = plan.tryRcRfft(padded);
    assert(invalid.status == FftStatus.lengthMismatch && !invalid.value.length);

    auto complexPlan = success(tryPrepareFft!rcslice(FftComplexPlan!double.requirements(4)));
    auto arrayPlan = success(tryPrepareFft!RCArray(complexPlan.spec));
    assert(complexPlan.hasUnordered && arrayPlan.hasUnordered);
    Sample[4] ordered = [Sample(1, 0), Sample(0, 1), Sample(2, 0), Sample(0, 3)];
    const saved = ordered;
    assert(complexPlan.fftUnordered(ordered));
    assert(complexPlan.ifftUnordered(ordered));
    assert(ordered == saved);
    assert(arrayPlan.fftUnordered(ordered));
    assert(arrayPlan.ifftUnordered(ordered));
    assert(ordered == saved);
    auto spectrum = success(complexPlan.tryRcFft(view));
    auto values = success(complexPlan.tryRcIfft(spectrum.asSlice));
    static assert(is(typeof(spectrum) == RCArray!Sample));
    static assert(is(typeof(values) == RCArray!Sample));
    assert(values.length == 4);
    auto full = success(tryRcFft(bins.asSlice));
    auto original = success(tryRcIfft(full.asSlice));
    static assert(is(typeof(full) == RCArray!Sample));
    static assert(is(typeof(original) == RCArray!Sample));
    foreach (i; 0 .. bins.length)
    {
        assert(abs(original[i] - bins[i]) < 1e-12);
        assert(abs(values[i] - bins[i]) < 1e-12);
    }
}
