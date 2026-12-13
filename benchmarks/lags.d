// Direct lag crossover on eight already-centered split traces.
module lags;
import dfft;
import core.time : MonoTime;
import std.algorithm : sort;
import std.math : isClose;
import std.stdio : writeln, writefln;

private double direct(scope const(double)[] x, size_t half, size_t count)
    @safe pure nothrow @nogc
{
    double total = 0;
    foreach (lag; 0 .. count)
    {
        double sum = 0;
        for (size_t start = 0; start < x.length; start += half)
            foreach (j; lag .. half) sum += x[start+j] * x[start+j-lag];
        total += sum;
    }
    return total;
}

private double paired(ref const FftPlan plan, scope const(double)[] x, size_t half,
    scope Sample[] buf, scope double[] power, size_t count)
    @safe pure nothrow @nogc
{
    power[] = 0;
    for (size_t start = 0; start < x.length; start += 2 * half)
    {
        foreach (i; 0 .. half) buf[i] = Sample(x[start+i], x[start+half+i]);
        buf[half .. $] = Sample(0, 0);
        plan.forwardUnordered(buf);
        foreach (k, z; buf) power[k] += z.re*z.re + z.im*z.im;
    }
    foreach (k, v; power) buf[k] = Sample(v, 0);
    plan.inverseUnordered(buf);
    double total = 0;
    foreach (z; buf[0 .. count]) total += z.re;
    return total;
}

void main()
{
    writeln("half,lags,method,median_ns,min_ns,max_ns,sum");
    foreach (half; [512, 1500, 8192])
    {
        size_t n = 1;
        while (n < 2*half) n *= 2;
        auto plan = FftPlan(n);
        auto x = new double[8*half];
        auto buf = new Sample[n];
        auto power = new double[n];
        foreach (i, ref v; x) v = (i % half - (half-1)*0.5) / half;
        foreach (count; [2, 8, 16, 32, 64])
        {
            double[2] sums;
            long[9][2] ns;
            foreach (round; 0 .. 10)
                foreach (j; 0 .. 2)
                {
                    const mode = (j + round) % 2;
                    auto start = MonoTime.currTime;
                    sums[mode] = mode ? paired(plan, x, half, buf, power, count)
                                      : direct(x, half, count);
                    const elapsed = (MonoTime.currTime - start).total!"nsecs";
                    if (round) ns[mode][round-1] = elapsed;
                }
            assert(isClose(sums[0], sums[1], 1e-11));
            foreach (i, name; ["direct", "paired"])
            {
                sort(ns[i][]);
                writefln("%d,%d,%s,%d,%d,%d,%.12g", half, count, name,
                    ns[i][4], ns[i][0], ns[i][8], sums[i]);
            }
        }
    }
}
