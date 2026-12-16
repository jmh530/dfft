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

    auto plan = FftRealPlan!double(samples.length);
    auto scratch = new Sample[plan.scratchLength];
    if (!plan.rfftInto(samples[], spectrum, null)) assert(0, "Invalid FFT buffers");
    if (!plan.irfftInto(spectrum, restored, scratch)) assert(0, "Invalid FFT buffers");

    immutable complexPlan = FftComplexPlan!float(4);
    Complex!float[4] x, y;
    x[] = Complex!float(1, 0);
    if (!complexPlan.fftInto(x[], y[], null)) assert(0, "Invalid FFT buffers");
    assert(y[0] == Complex!float(4, 0));
    if (!complexPlan.ifftInto(y[], y[], null)) assert(0, "Invalid FFT buffers");
    assert(x == y);
    assert(ifft(fft(x[])) == x[]);
}
