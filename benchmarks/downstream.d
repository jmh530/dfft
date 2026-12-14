// Build twice with the same external diagnostics module. See downstream.md.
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

void main()
{
    import std.traits : EnumMembers;
    version (Paired) enum backend = "dfft";
    else enum backend = "original";
    writeln("backend,n,signal,metric,fft_calls,median_us,min_us,max_us,relative_error,value,checksum");
    foreach (n; [2049, 8192])
    {
        auto chains = new double[][](4, n);
        auto direct = McmcWorkspace(4*n);
        auto fast = McmcWorkspace(4*n, n);
        enforce(fast.spectrum.fits(n/2));
        foreach (persistent; [false, true])
        {
            uint seed = 4729;
            foreach (c, chain; chains)
                foreach (i, ref v; chain)
                {
                    seed = seed * 1664525 + 1013904223;
                    v = seed / 2147483648.0 - 1;
                    if (persistent) v += 10.0 * i / n + 0.125 * c;
                }
            foreach (metric; [EnumMembers!Metric])
            {
                const expected = evaluate(metric, chains, direct);
                version (Paired) *fast.spectrum.calls = 0;
                const actual = evaluate(metric, chains, fast);
                const error = abs(actual / expected - 1);
                enforce(isFinite(actual) && error < 1e-11);
                version (Paired)
                {
                    const calls = cast(int)*fast.spectrum.calls;
                    enforce((calls > 0) == persistent);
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
                }
                sort(ns[]);
                writefln("%s,%s,%s,%s,%s,%.3f,%.3f,%.3f,%.8g,%.15g,%.15g",
                    backend, n, persistent ? "trend" : "noise", metric, calls,
                    ns[4]/1e3, ns[0]/1e3, ns[8]/1e3, error, actual, checksum);
            }
        }
    }
}
