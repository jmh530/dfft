// Compile with DPosterior's diagnostic estimators. See downstream.md and splits.md.
module posterior.bench;

import core.memory : GC;
import core.time : MonoTime;
import posterior.diagnostics : McmcWorkspace, essBulk, essTail, essQuantile, essMean, mcseMean;
import std.algorithm : sort;
import std.exception : enforce;
import std.math : abs, isFinite;
import std.stdio : writeln, writefln;

private enum Metric { bulk, tail, quantile, mean, mcse }

private double evaluate(Metric metric, double[][] chains, McmcWorkspace work)
    @safe pure nothrow @nogc
{
    final switch (metric)
    {
        case Metric.bulk: return essBulk(chains, work);
        case Metric.tail: return essTail(chains, work);
        case Metric.quantile: return essQuantile(chains, 0.25, work);
        case Metric.mean: return essMean(chains, work);
        case Metric.mcse: return mcseMean(chains, work);
    }
}

version (SplitStudy)
private void checkLags()
{
    import posterior.internal.spectrum : Spectrum;
    auto fft = Spectrum(2049);
    foreach (half; [7, 512, 1024])
    {
        auto x = new double[8 * half];
        foreach (i, ref v; x) v = (i * 31 % 101 - 50.0) / 50;
        enforce(fft.fits(half));
        fft.compute(x, half);
        foreach (lag; 0 .. half)
        {
            double sum = 0;
            for (size_t b = 0; b < x.length; b += half)
                foreach (i; 0 .. half - lag)
                    sum += x[b + i] * x[b + i + lag];
            enforce(abs(fft.lag(lag) - sum / x.length) < 1e-12);
        }
    }
}

void main()
{
    import std.traits : EnumMembers;
    import posterior.internal.spectrum : Spectrum;
    enum counted = __traits(hasMember, Spectrum, "calls");
    static if (__traits(hasMember, Spectrum, "backend")) enum backend = Spectrum.backend;
    else version (Paired) enum backend = "dfft";
    else enum backend = "original";
    version (SplitStudy)
    {
        checkLags();
        enum signals = ["noise", "ar99", "trend"];
    }
    else enum signals = ["noise", "trend"];
    writeln("backend,n,signal,metric,fft_calls,median_us,min_us,max_us,relative_error,value,checksum");
    foreach (n; [2049, 8192])
    {
        auto chains = new double[][](4, n);
        auto direct = McmcWorkspace(4*n);
        auto fast = McmcWorkspace(4*n, n);
        enforce(fast.spectrum.fits(n/2));
        foreach (signal; signals)
        {
            uint seed = 4729;
            foreach (c, chain; chains)
                foreach (i, ref v; chain)
                {
                    seed = seed * 1664525 + 1013904223;
                    v = seed / 2147483648.0 - 1;
                    if (signal == "trend") v += 10.0 * i / n + 0.125 * c;
                    if (signal == "ar99" && i) v += 0.99 * chain[i - 1];
                }
            foreach (metric; [EnumMembers!Metric])
            {
                const expected = evaluate(metric, chains, direct);
                static if (counted) *fast.spectrum.calls = 0;
                const actual = evaluate(metric, chains, fast);
                const error = abs(actual / expected - 1);
                enforce(isFinite(actual) && error < 1e-11);
                static if (counted)
                {
                    const calls = cast(int)*fast.spectrum.calls;
                    enforce(calls == (signal == "noise" ? 0 : metric == Metric.tail ? 2 : 1));
                }
                else enum calls = -1;
                long[9] ns;
                double checksum = 0;
                foreach (i; 0 .. ns.length)
                {
                    const before = GC.allocatedInCurrentThread;
                    const start = MonoTime.currTime;
                    checksum += evaluate(metric, chains, fast);
                    ns[i] = (MonoTime.currTime - start).total!"nsecs";
                    enforce(GC.allocatedInCurrentThread == before);
                    enforce(abs(checksum / (i + 1) / expected - 1) < 1e-11);
                }
                sort(ns[]);
                writefln("%s,%s,%s,%s,%s,%.3f,%.3f,%.3f,%.8g,%.15g,%.15g",
                    backend, n, signal, metric, calls,
                    ns[4]/1e3, ns[0]/1e3, ns[8]/1e3, error, actual, checksum);
            }
        }
    }
}
