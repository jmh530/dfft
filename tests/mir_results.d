module mir_results;

import dfft;
import dfft_mir;
import mir.ndslice.allocation : rcslice;
import mir.rc.array : RCArray;
import std.math : abs;

void main() @safe @nogc
{
    double[7] x = [1, 2, 3, 4, 5, 6, 7];
    auto bins = rcRfft(x);
    static assert(is(typeof(bins) == RCArray!Sample));
    auto back = rcIrfft(bins, x.length);
    foreach (i, v; back[]) assert(abs(v - x[i]) < 1e-12);
    assert(!rcIrfft(bins, 10).length);

    auto plan = prepareFft!RCArray(FftRealPlan!double.requirements(7));
    auto signal = rcslice!double(7);
    signal.lightScope.field[] = x[];
    auto half = plan.rcRfft(signal);
    static assert(is(typeof(half) == typeof(rcslice!Sample(4))));
    auto restored = plan.rcIrfft(half);
    foreach (i, v; restored.lightScope.field) assert(abs(v - x[i]) < 1e-12);

    auto complexPlan = prepareFft!rcslice(FftComplexPlan!double.requirements(4));
    auto spectrum = complexPlan.rcFft(half);
    auto values = complexPlan.rcIfft(spectrum);
    assert(values.length == 4);
    auto full = rcFft(bins);
    auto original = rcIfft(full);
    foreach (i; 0 .. bins.length)
    {
        assert(abs(original[i].re - bins[i].re) < 1e-12);
        assert(abs(values[i].im - bins[i].im) < 1e-12);
    }
}
