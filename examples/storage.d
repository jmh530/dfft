// Build with -i -Isource. All FFT storage lives on the stack.
import dfft;
import std.math : abs;

void main() @safe pure nothrow @nogc
{
    enum layout = GeneralRealPlan!double.requirements(22);
    static assert(layout.length == 22);
    Sample[layout.tableLength] tables;
    Sample[layout.bins] bins;
    Sample[layout.scratchLength] scratch;
    double[layout.length] samples;

    layout.initialize(tables[]);
    foreach (shift; 0 .. samples.length)
    {
        samples[] = 0;
        samples[shift] = 1;
        layout.forward(tables[], samples[], bins[], scratch[]);
        layout.inverse(tables[], bins[], samples[], scratch[]);
        foreach (i, v; samples) assert(abs(v - (i == shift)) < 1e-12);
    }
}
