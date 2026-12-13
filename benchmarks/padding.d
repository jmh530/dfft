// Compile together with the previous revision as module previous.
module padding;

import dfft : GeneralPlan;
import old = previous;
import core.memory : GC;
import core.time : MonoTime;
import std.algorithm : max, min, sort;
import std.complex : Complex, abs;
import std.exception : enforce;
import std.math : sqrt, isFinite;
import std.stdio : writeln, writefln;

private void compare(T)(int n)
{
    alias Z = Complex!T;
    alias Before = old.GeneralPlan!T;
    alias After = GeneralPlan!T;
    auto base = Before(n);
    auto plan = After(n);
    auto a = new Z[base.scratchLength], b = new Z[plan.scratchLength];
    auto src = new Z[n], x = new Z[n], y = new Z[n];
    uint seed = 4729;
    foreach (i, ref z; src)
    {
        seed = seed * 1664525 + 1013904223;
        z = Z(cast(T)(seed / 2147483648.0 - 1), T(i*7 % 19 - 9.0) / 9);
    }
    x[] = src[];
    y[] = src[];
    base.forward(x, a);
    plan.forward(y, b);
    double diff = 0, energy = 0;
    foreach (i, z; x)
    {
        const d = z - y[i];
        diff += double(d.re)^^2 + double(d.im)^^2;
        energy += double(z.re)^^2 + double(z.im)^^2;
    }
    const error = sqrt(diff / energy);
    enforce(error < 64 * T.epsilon);
    plan.inverse(y, b);
    foreach (i, z; y) enforce(abs(z - src[i]) < 128 * T.epsilon);

    // Interleave the two implementations. Time setup separately to keep
    // collection during setup out of the warm execution samples.
    double checksum = 0;
    foreach (setup; [false, true])
    {
        const reps = setup ? max(1, min(64, 4096/n)) : max(2, min(4096, 32768/n));
        double[9][2] times;
        ulong[2] bytes;
        foreach (round; 0 .. 10)
            foreach (j; 0 .. 2)
            {
                const mode = (round+j) % 2;
                const before = GC.allocatedInCurrentThread;
                const start = MonoTime.currTime;
                foreach (i; 0 .. reps)
                {
                    if (setup)
                    {
                        if (mode) plan = After(n);
                        else base = Before(n);
                        checksum += mode ? plan.scratchLength : base.scratchLength;
                    }
                    else
                    {
                        x[] = src[];
                        if (mode) plan.forward(x, b);
                        else base.forward(x, a);
                        checksum += x[i%n].re;
                    }
                }
                const elapsed = (MonoTime.currTime - start).total!"nsecs";
                const delta = GC.allocatedInCurrentThread - before;
                if (!setup) enforce(!delta);
                if (round)
                {
                    times[mode][round-1] = double(elapsed) / reps;
                    bytes[mode] = max(bytes[mode], delta / reps);
                }
            }
        enforce(isFinite(checksum));
        foreach (i, label; ["previous", "current"])
        {
            auto row = times[i][];
            sort(row);
            writefln("%s,%d,%s,%s,%d,%.1f,%.1f,%.1f,%d,%.6g,%.9g",
                T.stringof, n, setup ? "plan" : "forward-reset", label,
                i ? b.length : a.length, row[4], row[0], row[8], bytes[i], error, checksum);
        }
    }
}

void main(string[] args)
{
    writeln("type,n,operation,version,scratch_complex,median_ns,min_ns,max_ns,max_gc_bytes,relative_l2,checksum");
    import std.conv : to;
    int[] lengths = [7, 11, 17, 23, 49, 97, 257, 521, 769, 1009, 2053, 4093, 8193, 10007, 12289, 32771, 65537];
    if (args.length > 1)
    {
        lengths.length = 0;
        foreach (arg; args[1 .. $]) lengths ~= to!int(arg);
    }
    foreach (n; lengths)
    {
        compare!float(n);
        compare!double(n);
    }
}
