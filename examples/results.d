// Choose result storage independently of the plan's tables.
import dfft;
import std.experimental.allocator : dispose;
import std.experimental.allocator.mallocator : Mallocator;
import std.math : abs;

void main()
{
    double[7] x = [1, 2, 3, 4, 5, 6, 7];
    auto bins = rfft(x);
    static assert(is(typeof(bins) == Sample[4]));
    auto back = irfft!7(bins);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);

    auto plan = FftRealPlan!double(x.length);
    roundTrip(plan, x[]);
}

void roundTrip(ref const FftRealPlan!double plan, scope const(double)[] x) @nogc
{
    auto bins = plan.makeRfft(Mallocator.instance, x);
    if (!bins.length) return;
    scope(exit) Mallocator.instance.dispose(bins);

    auto back = plan.makeIrfft(Mallocator.instance, bins);
    if (!back.length) return;
    scope(exit) Mallocator.instance.dispose(back);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);
}
