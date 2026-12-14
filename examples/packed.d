import dfft;
import std.math : abs;

// Allocate the plan and buffers once, then reuse them for every frame.
void main() @safe
{
    auto plan = GeneralRealPlan!double(14);
    auto samples = new double[plan.length];
    auto bins = new Sample[plan.bins];
    auto scratch = new Sample[plan.scratchLength];
    process(plan, samples, bins, scratch);
}

private void process(ref const GeneralRealPlan!double plan, scope double[] samples,
    scope Sample[] bins, scope Sample[] scratch) @safe pure nothrow @nogc
{
    foreach (shift; 0 .. samples.length)
    {
        samples[] = 0;
        samples[shift] = 1;
        plan.forward(samples, bins, scratch);
        plan.inverse(bins, samples, scratch);
        foreach (i, v; samples) assert(abs(v - (i == shift)) < 1e-12);
    }
}
