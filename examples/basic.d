import dfft;
import std.complex : Complex;
import std.math : isClose;
import std.stdio : writeln;

void main() @safe
{
    double[4] samples = [1, 2, 3, 4];
    auto spectrum = rfft(samples[]);
    writeln(spectrum);
    auto restored = irfft(spectrum, samples.length);
    foreach (i, v; samples) assert(isClose(restored[i], v));

    auto plan = RealPlan!double(samples.length);
    auto scratch = new Sample[plan.scratchLength];
    plan.forward(samples[], spectrum);
    plan.inverse(spectrum, restored, scratch);

    immutable complexPlan = ComplexPlan!float(4);
    Complex!float[4] x, y;
    x[] = Complex!float(1, 0);
    complexPlan.forward(x[], y[]);
    assert(y[0] == Complex!float(4, 0));
    complexPlan.inverse(y[]);
    assert(x == y);
    assert(inverseFft(fft(x[])) == x[]);
}
