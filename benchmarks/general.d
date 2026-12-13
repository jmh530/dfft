// Warm arbitrary-length transforms and independent coefficient checks.
module general;

import core.memory : GC;
import core.time : MonoTime;
import dfft;
import std.algorithm : max, sort;
import std.complex : Complex, abs;
import std.exception : enforce;
import std.math : sqrt, abs;
import std.stdio : writeln, writefln;

version (External)
    extern(C) void reference(int, int, const(Sample)*, Sample*);

private void measure(T)(int n)
{
    alias Z = Complex!T;
    auto p = GeneralPlan!T(n);
    auto original = new Z[n], x = new Z[n], bins = new Z[p.bins];
    auto work = new Z[p.realScratchLength];
    auto a = new T[n], b = new T[n];
    uint seed = 4729;
    foreach (i, ref z; original)
    {
        seed = seed * 1664525 + 1013904223;
        a[i] = cast(T)(seed / 2147483648.0 - 1);
        z = Z(a[i], T(i*7 % 19 - 9.0) / 9);
    }

    x[] = original[];
    p.forward(x, work);
    double forwardError = double.nan;
    version (External)
    {
        auto src = new Sample[n], refBins = new Sample[n];
        foreach (i, z; original) src[i] = Sample(z.re, z.im);
        reference(1, n, src.ptr, refBins.ptr);
        double diff = 0, energy = 0;
        foreach (i, z; x)
        {
            const delta = Sample(z.re, z.im) - refBins[i];
            diff += delta.re^^2 + delta.im^^2;
            energy += refBins[i].re^^2 + refBins[i].im^^2;
        }
        forwardError = sqrt(diff / energy);
        enforce(forwardError < 64 * T.epsilon);
    }
    auto saved = x.dup;
    p.inverse(x, work);
    p.forwardReal(a, bins, work);
    p.inverseReal(bins, b, work);
    double peak = 0;
    foreach (i, z; original)
        peak = max(peak, abs(x[i] - z), double(abs(a[i] - b[i])));
    enforce(peak < 128 * T.epsilon);

    enum labels = ["forward-reset", "inverse-reset", "real-forward", "real-inverse"];
    double[7][4] times;
    const reps = max(3, 32768 / n);
    double checksum = 0;
    foreach (round; 0 .. 8)
        foreach (j; 0 .. 4)
        {
            const mode = (j + round) % 4;
            auto before = GC.allocatedInCurrentThread;
            auto start = MonoTime.currTime;
            foreach (i; 0 .. reps)
            {
                switch (mode)
                {
                    case 0:
                        x[] = original[];
                        p.forward(x, work);
                        checksum += x[i%n].re;
                        break;
                    case 1:
                        x[] = saved[];
                        p.inverse(x, work);
                        checksum += x[i%n].re;
                        break;
                    case 2:
                        p.forwardReal(a, bins, work);
                        checksum += bins[i%p.bins].re;
                        break;
                    default:
                        p.inverseReal(bins, b, work);
                        checksum += b[i%n];
                }
            }
            const elapsed = (MonoTime.currTime - start).total!"nsecs";
            enforce(GC.allocatedInCurrentThread == before);
            if (round) times[mode][round-1] = double(elapsed) / reps;
        }
    foreach (i, label; labels)
    {
        auto row = times[i][];
        sort(row);
        writefln("%s,%s,%s,%s,%.1f,%.1f,%.1f,%.6g,%.6g,%.9g", T.stringof, n, label,
            i < 2 ? p.scratchLength : p.realScratchLength, row[3], row[0], row[6],
            forwardError, peak, checksum);
    }
}

void main()
{
    writeln("type,n,operation,scratch_complex,median_ns,min_ns,max_ns,forward_l2,roundtrip_peak,checksum");
    foreach (n; [15, 97, 240, 1000, 1024, 1536, 3000, 4093, 8191, 10007, 15625, 65537])
    {
        measure!float(n);
        measure!double(n);
    }
}
