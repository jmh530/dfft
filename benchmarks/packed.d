// Alternate packed and full real transforms on the same input.
module packed;

import core.memory : GC;
import core.time : MonoTime;
import dfft;
import std.algorithm : max, sort;
import std.complex : Complex, abs;
import std.exception : enforce;
import std.math : abs, isFinite, sqrt;
import std.stdio : writeln, writefln;

private void measure(T)(int n)
{
    alias Z = Complex!T;
    auto full = GeneralPlan!T(n);
    auto packed = GeneralRealPlan!T(n);
    auto work = new Z[full.realScratchLength];
    auto small = new Z[packed.scratchLength];
    auto x = new T[n], y = new T[n];
    auto bins = new Z[full.bins], other = new Z[full.bins];
    uint seed = 4729;
    foreach (ref v; x)
    {
        seed = seed * 1664525 + 1013904223;
        v = cast(T)(seed / 2147483648.0 - 1);
    }

    full.forwardReal(x, bins, work);
    packed.forward(x, other, small);
    double diff = 0, energy = 0, peak = 0;
    foreach (i, z; bins)
    {
        const delta = z - other[i];
        diff += double(delta.re)^^2 + double(delta.im)^^2;
        energy += double(z.re)^^2 + double(z.im)^^2;
    }
    const relative = sqrt(diff / energy);
    packed.inverse(other, y, small);
    foreach (i, v; x) peak = max(peak, abs(double(v) - y[i]));
    enforce(relative < 64 * T.epsilon && peak < 128 * T.epsilon);

    enum labels = ["full-forward", "packed-forward", "full-inverse", "packed-inverse"];
    double[9][4] times;
    const reps = max(4, 65536 / n);
    double checksum = 0;
    foreach (round; 0 .. 10)
        foreach (j; 0 .. 4)
        {
            const mode = (round + j) % 4;
            const before = GC.allocatedInCurrentThread;
            const start = MonoTime.currTime;
            foreach (i; 0 .. reps)
            {
                switch (mode)
                {
                    case 0: full.forwardReal(x, other, work); break;
                    case 1: packed.forward(x, other, small); break;
                    case 2: full.inverseReal(bins, y, work); break;
                    default: packed.inverse(bins, y, small);
                }
                checksum += mode < 2 ? other[i % other.length].re : y[i % n];
            }
            const elapsed = (MonoTime.currTime - start).total!"nsecs";
            enforce(GC.allocatedInCurrentThread == before);
            if (round) times[mode][round-1] = double(elapsed) / reps;
        }
    enforce(isFinite(checksum));
    foreach (i, label; labels)
    {
        auto row = times[i][];
        sort(row);
        const size = i == 1 ? packed.forwardScratchLength :
            i == 3 ? packed.scratchLength : full.realScratchLength;
        writefln("%s,%s,%s,%s,%.1f,%.1f,%.1f,%.6g,%.6g,%.9g", T.stringof, n, label,
            size, row[4], row[0], row[8], relative, peak, checksum);
    }
}

void main()
{
    writeln("type,n,operation,scratch_complex,median_ns,min_ns,max_ns,relative_l2,roundtrip_peak,checksum");
    foreach (n; [6, 14, 97, 194, 240, 1000, 1024, 3000, 8186, 20014, 60000])
    {
        measure!float(n);
        measure!double(n);
    }
}
