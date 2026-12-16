// Reuse the same buffers across a known set of real transform lengths.
import dfft;
import std.algorithm.comparison : max;
import std.complex : Complex;
import std.math : abs;

private alias Bin = Complex!float;

int main() @safe
{
    size_t[] lengths = [16, 22, 32, 17];
    size_t sampleCount, tableCount, binCount, scratchCount;
    // A shorter transform can need more workspace than a power of two.
    foreach (n; lengths)
    {
        const layout = FftRealPlan!float.requirements(n);
        assert(layout.length);
        sampleCount = max(sampleCount, n);
        tableCount = max(tableCount, layout.tableLength);
        binCount = max(binCount, layout.bins);
        scratchCount = max(scratchCount, layout.scratchLength);
    }

    auto samples = new float[sampleCount];
    auto tables = new Bin[tableCount];
    auto bins = new Bin[binCount];
    auto scratch = new Bin[scratchCount];
    foreach (n; lengths)
        if (!process(FftRealPlan!float.requirements(n), samples, tables, bins, scratch)) return 1;
    return 0;
}

private bool process(FftRealSpec!float layout, scope float[] samples,
    scope Bin[] tables, scope Bin[] bins, scope Bin[] scratch)
    @safe pure nothrow @nogc
{
    samples = samples[0 .. layout.length];
    tables = tables[0 .. layout.tableLength];
    bins = bins[0 .. layout.bins];
    scratch = scratch[0 .. layout.scratchLength];

    // Changing length replaces the previous tables. Reuse them within the batch.
    if (!layout.initialize(tables)) return false;
    foreach (shift; 0 .. samples.length)
    {
        samples[] = 0;
        samples[shift] = 1;
        if (layout.tryRfftInto(tables, samples, bins, scratch) != FftStatus.success) return false;
        if (layout.tryIrfftInto(tables, bins, samples, scratch) != FftStatus.success) return false;
        foreach (i, v; samples) assert(abs(v - (i == shift)) < 1e-5f);
    }
    return true;
}
