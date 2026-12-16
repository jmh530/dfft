// Choose result storage independently of the plan's tables.
import dfft;
import std.experimental.allocator : dispose;
import std.experimental.allocator.mallocator : Mallocator;
import std.math : abs;

int main()
{
    double[7] x = [1, 2, 3, 4, 5, 6, 7];
    auto bins = rfft(x);
    static assert(is(typeof(bins) == Sample[4]));
    auto back = irfft!7(bins);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);

    auto plan = FftRealPlan!double(x.length);
    auto fixedBins = plan.rfft(x);
    auto fixedBack = plan.irfft!7(fixedBins);
    static assert(is(typeof(fixedBins) == Sample[4]));
    static assert(is(typeof(fixedBack) == double[7]));
    auto dynamicBins = plan.rfft(x[]);
    auto dynamicBack = plan.irfft(dynamicBins);
    static assert(is(typeof(dynamicBins) == Sample[]));
    static assert(is(typeof(dynamicBack) == double[]));
    foreach (i, v; x)
    {
        assert(abs(v - fixedBack[i]) < 1e-12);
        assert(abs(v - dynamicBack[i]) < 1e-12);
    }
    return roundTrip(plan, x[]) ? 0 : 1;
}

private bool roundTrip(ref const FftRealPlan!double plan, scope const(double)[] x) nothrow @nogc
{
    auto binsResult = plan.tryMakeRfft(Mallocator.instance, x);
    if (binsResult.status != FftStatus.success) return false;
    auto bins = binsResult.value;
    scope(exit) Mallocator.instance.dispose(bins);
    if (bins.length != plan.bins) return false;

    auto backResult = plan.tryMakeIrfft(Mallocator.instance, bins);
    if (backResult.status != FftStatus.success) return false;
    auto back = backResult.value;
    scope(exit) Mallocator.instance.dispose(back);
    if (back.length != x.length) return false;
    foreach (i, v; back)
        if (!(abs(v - x[i]) < 1e-12)) return false;
    return true;
}
