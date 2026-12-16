import dfft;
import std.math : abs;

void main() @safe
{
    double[7] x = [1, 0, 2, 0, -1, 0, 3];
    auto plan = FftComplexPlan!double(x.length);
    auto scratch = new Sample[plan.realScratchLength];
    auto bins = new Sample[plan.realBins];
    double[7] restored;
    if (plan.tryRfftInto(x[], bins, scratch) != FftStatus.success) assert(0, "Invalid FFT buffers");
    if (plan.tryIrfftInto(bins, restored[], scratch) != FftStatus.success) assert(0, "Invalid FFT buffers");
    foreach (i, v; restored) assert(abs(v - x[i]) < 1e-12);
}
