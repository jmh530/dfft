// Build with -i -Isource. All FFT storage lives on the stack.
import dfft;
import std.math : abs;

int main() @safe pure nothrow @nogc
{
    enum layout = FftRealPlan!double.requirements(22);
    static assert(layout.length == 22);
    Sample[layout.tableLength] tables;
    Sample[layout.bins] bins;
    Sample[layout.scratchLength] scratch;
    double[layout.length] samples;

    if (!layout.initialize(tables[])) return 1;
    foreach (shift; 0 .. samples.length)
    {
        samples[] = 0;
        samples[shift] = 1;
        if (layout.tryRfftInto(tables[], samples[], bins[], scratch[]) != FftStatus.success) return 1;
        if (layout.tryIrfftInto(tables[], bins[], samples[], scratch[]) != FftStatus.success) return 1;
        foreach (i, v; samples) assert(abs(v - (i == shift)) < 1e-12);
    }
    return 0;
}
