// Compare the same forward transforms with GC-owned and caller-owned tables.
module storage;

import core.memory : GC;
import core.time : MonoTime;
import dfft;
import std.algorithm : max, min, sort;
import std.complex : Complex;
import std.exception : enforce;
import std.math : isFinite;
import std.stdio : writeln, writefln;

private void compare(T, bool packed)(int n)
{
    alias Z = Complex!T;
    static if (packed) alias Plan = GeneralRealPlan!T;
    else alias Plan = GeneralPlan!T;
    auto plan = Plan(n);
    const layout = Plan.requirements(n);
    auto tables = new Z[layout.tableLength];
    auto work = new Z[layout.forwardScratchLength];
    auto bins = new Z[layout.bins];
    static if (packed) auto input = new T[n];
    else auto input = new Z[n];
    uint seed = 4729;
    foreach (i, ref v; input)
    {
        seed = seed * 1664525 + 1013904223;
        const x = cast(T)(seed / 2147483648.0 - 1);
        static if (packed) v = x;
        else v = Z(x, T(i*7 % 19 - 9.0) / 9);
    }

    void execute(bool external) @safe nothrow @nogc
    {
        static if (packed)
        {
            if (external) layout.forward(tables, input, bins, work);
            else plan.forward(input, bins, work);
        }
        else
        {
            bins[] = input[];
            if (external) layout.forward(tables, bins, work);
            else plan.forward(bins, work);
        }
    }

    auto startBytes = GC.allocatedInCurrentThread;
    layout.initialize(tables);
    enforce(GC.allocatedInCurrentThread == startBytes);
    execute(false);
    auto reference = bins.dup;
    execute(true);
    enforce(reference == bins);

    foreach (setup; [false, true])
    {
        double[9][2] times;
        ulong[2] allocated;
        double checksum = 0;
        const reps = setup ? max(1, min(128, 8192/n)) : max(2, min(8192, 131072/n));
        foreach (round; 0 .. 10)
            foreach (j; 0 .. 2)
            {
                const mode = (j+round) % 2;
                const before = GC.allocatedInCurrentThread;
                const start = MonoTime.currTime;
                foreach (i; 0 .. reps)
                {
                    if (setup)
                    {
                        if (mode) layout.initialize(tables);
                        else plan = Plan(n);
                    }
                    else
                    {
                        execute(mode != 0);
                        checksum += bins[i % bins.length].re;
                    }
                }
                const elapsed = (MonoTime.currTime - start).total!"nsecs";
                const bytes = GC.allocatedInCurrentThread - before;
                if (!setup || mode) enforce(!bytes);
                if (setup)
                {
                    execute(mode != 0);
                    enforce(reference == bins);
                    checksum += bins[round % bins.length].re;
                }
                if (round)
                {
                    times[mode][round-1] = double(elapsed) / reps;
                    allocated[mode] = max(allocated[mode], bytes / reps);
                }
            }
        enforce(isFinite(checksum));
        foreach (i, name; ["plan", "layout"])
        {
            auto row = times[i][];
            sort(row);
            writefln("%s,%s,%s,%s,%s,%s,%s,%.1f,%.1f,%.1f,%s,%.9g",
                T.stringof, packed ? "real" : "complex", n, setup ? "setup" : "forward",
                name, layout.tableLength, work.length, row[4], row[0], row[8],
                allocated[i], checksum);
        }
    }
}

void main()
{
    writeln("type,signal,n,operation,owner,tables,scratch,median_ns,min_ns,max_ns,max_gc_bytes,checksum");
    foreach (n; [8, 22, 97, 240, 1024, 3000, 4093, 16384, 65537])
    {
        compare!(float, false)(n);
        compare!(float, true)(n);
        compare!(double, false)(n);
        compare!(double, true)(n);
    }
}
