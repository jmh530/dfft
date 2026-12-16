// Compare power-of-two plans with the two candidates for arbitrary lengths.
module consolidation;

import dfft : ComplexPlan, RealPlan, GeneralPlan, GeneralRealPlan;
import plan_ops : FftRealPlan, FftComplexPlan, fftInto, ifftInto, rfftInto, irfftInto;
import core.memory : GC;
import core.time : MonoTime;
import std.algorithm : min, max, sort;
import std.complex : Complex, abs;
import std.exception : enforce;
import std.math : abs, isFinite;
import std.stdio : writeln, writefln;

private void measure(T, bool realInput)(size_t n)
{
    alias Z = Complex!T;
    static if (realInput)
    {
        alias E = T;
        alias Specialized = RealPlan!T;
        alias General = GeneralRealPlan!T;
        alias Compact = FftRealPlan!T;
        enum kind = "real";
    }
    else
    {
        alias E = Z;
        alias Specialized = ComplexPlan!T;
        alias General = GeneralPlan!T;
        alias Compact = FftComplexPlan!T;
        enum kind = "complex";
    }

    const spec = General.requirements(n);
    const power = Specialized.requirements(n);
    enforce(power.length == n && power.tableLength == spec.tableLength &&
        power.scratchLength == spec.scratchLength && !spec.forwardScratchLength);

    const g0 = GC.allocatedInCurrentThread;
    auto specialized = Specialized(n);
    const g1 = GC.allocatedInCurrentThread;
    auto general = General(n);
    const g2 = GC.allocatedInCurrentThread;
    auto compact = Compact(n);
    const g3 = GC.allocatedInCurrentThread;
    enforce(compact.spec.length == n);
    const sizes = [Specialized.sizeof, General.sizeof, Compact.sizeof];
    const setup = [g1-g0, g2-g1, g3-g2];

    auto input = new E[n];
    foreach (i, ref v; input)
    {
        const a = cast(T)((i * 53 % 97 - 48.0) / 48);
        static if (realInput) v = a;
        else v = Z(a, cast(T)((i * 17 % 37 - 18.0) / 18));
    }
    auto output = new E[n];
    auto work = new Z[spec.scratchLength];
    static if (realInput)
    {
        auto bins = new Z[spec.bins];
        auto expected = new Z[spec.bins];
        specialized.forward(input, expected);
    }
    else
    {
        auto expected = new Z[n];
        specialized.forward(input, expected);
    }

    // Each path starts with the same preserved input. Complex inversion
    // overwrites the spectrum. Real inversion writes a separate vector.
    enum names = ["power", "general", "compact", "power_into", "general_into",
        "compact_into", "unordered"];
    enum modes = realInput ? 6 : 7;

    bool execute(size_t mode, bool forwardOnly) @safe nothrow @nogc
    {
        static if (realInput)
        {
            switch (mode)
            {
                case 0:
                    specialized.forward(input, bins);
                    if (!forwardOnly) specialized.inverse(bins, output, work);
                    return true;
                case 1:
                    general.forward(input, bins, null);
                    if (!forwardOnly) general.inverse(bins, output, work);
                    return true;
                case 2:
                    compact.forward(input, bins, null);
                    if (!forwardOnly) compact.inverse(bins, output, work);
                    return true;
                case 3:
                    return specialized.rfftInto(input, bins)
                        && (forwardOnly || specialized.irfftInto(bins, output, work));
                case 4:
                    return general.rfftInto(input, bins, null)
                        && (forwardOnly || general.irfftInto(bins, output, work));
                default:
                    return compact.rfftInto(input, bins, null)
                        && (forwardOnly || compact.irfftInto(bins, output, work));
            }
        }
        else
        {
            switch (mode)
            {
                case 0:
                    specialized.forward(input, output);
                    if (!forwardOnly) specialized.inverse(output);
                    return true;
                case 1:
                    output[] = input[];
                    general.forward(output, null);
                    if (!forwardOnly) general.inverse(output, null);
                    return true;
                case 2:
                    output[] = input[];
                    compact.forward(output, null);
                    if (!forwardOnly) compact.inverse(output, null);
                    return true;
                case 3:
                    return specialized.fftInto(input, output)
                        && (forwardOnly || specialized.ifftInto(output, output));
                case 4:
                    return general.fftInto(input, output, null)
                        && (forwardOnly || general.ifftInto(output, output, null));
                case 5:
                    return compact.fftInto(input, output, null)
                        && (forwardOnly || compact.ifftInto(output, output, null));
                default:
                    output[] = input[];
                    specialized.forwardUnordered(output);
                    specialized.inverseUnordered(output);
                    return true;
            }
        }
    }

    foreach (mode; 0 .. 6)
    {
        enforce(execute(mode, true));
        static if (realInput) enforce(bins == expected);
        else enforce(output == expected);
    }

    const reps = max(4, min(32768, 262144 / n));
    double[11][modes] times;
    double[modes] checksums;
    foreach (round; 0 .. 12)
        foreach (j; 0 .. modes)
        {
            const mode = (round + j) % modes;
            output[] = E.init;
            bool ok = true;
            double sum = 0;
            const before = GC.allocatedInCurrentThread;
            const start = MonoTime.currTime;
            foreach (k; 0 .. reps)
            {
                ok &= execute(mode, false);
                static if (realInput) sum += output[k % n];
                else sum += output[k % n].re;
            }
            const elapsed = (MonoTime.currTime - start).total!"nsecs";
            enforce(GC.allocatedInCurrentThread == before);
            enforce(ok && isFinite(sum));
            foreach (i, v; output) enforce(abs(v - input[i]) < 100 * T.epsilon);
            if (round) times[mode][round-1] = double(elapsed) / reps;
            checksums[mode] = sum;
        }

    foreach (mode; 0 .. modes)
    {
        auto row = times[mode][];
        sort(row);
        const owner = mode % 3;
        writefln("%s,%s,%s,%s,%s,%s,%s,%s,%s,%.1f,%.1f,%.1f,%.9g", T.stringof,
            kind, n, names[mode], sizes[owner], spec.tableLength * Z.sizeof,
            spec.scratchLength * Z.sizeof, setup[owner], reps, row[5], row[0], row[10],
            checksums[mode]);
    }
}

void main()
{
    writeln("precision,kind,n,path,plan_bytes,table_bytes,scratch_bytes,setup_gc_bytes,reps,median_ns,min_ns,max_ns,checksum");
    foreach (n; [1, 4, 16, 64, 256, 1024, 4096, 16384])
    {
        measure!(double, false)(n);
        measure!(double, true)(n);
        measure!(float, false)(n);
        measure!(float, true)(n);
    }
}
