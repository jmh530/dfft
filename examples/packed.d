import dfft;
import std.math : abs;

void main() @safe
{
    double[14] samples;
    samples[] = 0;
    samples[3] = 1;

    auto plan = GeneralRealPlan!double(samples.length);
    auto bins = new Sample[plan.bins];
    auto scratch = new Sample[plan.scratchLength];
    double[14] restored;

    plan.forward(samples[], bins, scratch);
    plan.inverse(bins, restored[], scratch);
    foreach (i, v; restored) assert(abs(v - samples[i]) < 1e-12);
}
