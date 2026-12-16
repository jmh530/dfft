// Runtime-sized real transforms using only the C heap for FFT storage.
import core.stdc.stdlib : malloc, free;
import dfft;
import std.math : abs;

private bool run(size_t n) @system nothrow @nogc
{
    const layout = FftRealPlan!double.requirements(n);
    if (!layout.length) return false;

    // Each count fits its own allocation. Zero tables or scratch are valid.
    auto samples = cast(double*) malloc(n * double.sizeof);
    if (!samples) return false;
    scope(exit) free(samples);
    auto bins = cast(Sample*) malloc(layout.bins * Sample.sizeof);
    if (!bins) return false;
    scope(exit) free(bins);
    auto tables = cast(Sample*) malloc(layout.tableLength * Sample.sizeof);
    if (!tables && layout.tableLength) return false;
    scope(exit) free(tables);
    auto scratch = cast(Sample*) malloc(layout.scratchLength * Sample.sizeof);
    if (!scratch && layout.scratchLength) return false;
    scope(exit) free(scratch);

    return process(layout, samples[0 .. n], bins[0 .. layout.bins],
        tables[0 .. layout.tableLength], scratch[0 .. layout.scratchLength]);
}

private bool process(FftRealSpec!double layout, scope double[] samples,
    scope Sample[] bins, scope Sample[] tables, scope Sample[] scratch)
    @safe pure nothrow @nogc
{
    if (!layout.initialize(tables)) return false;
    foreach (shift; 0 .. samples.length)
    {
        samples[] = 0;
        samples[shift] = 1;
        if (layout.tryRfftInto(tables, samples, bins, scratch) != FftStatus.success) return false;
        if (layout.tryIrfftInto(tables, bins, samples, scratch) != FftStatus.success) return false;
        foreach (i, v; samples) assert(abs(v - (i == shift)) < 1e-12);
    }
    return true;
}

int main() @system nothrow @nogc
{
    foreach (n; [1, 2, 7, 16, 22])
        if (!run(n)) return 1;
    return 0;
}
