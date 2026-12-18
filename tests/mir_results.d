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
    return success(tryRcRfft(x)).asSlice[1 .. $];
}

void main() @safe nothrow @nogc
{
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
