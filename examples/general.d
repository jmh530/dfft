import dfft;
import std.math : abs;

void main() @safe
{
    double[7] x = [1, 0, 2, 0, -1, 0, 3];
    auto plan = GeneralPlan!double(x.length);
    auto scratch = new Sample[plan.realScratchLength];
    auto bins = new Sample[plan.bins];
    double[7] restored;
    plan.forwardReal(x[], bins, scratch);
    plan.inverseReal(bins, restored[], scratch);
    foreach (i, v; restored) assert(abs(v - x[i]) < 1e-12);
}
