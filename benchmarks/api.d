// Compare preserved-input forward transforms in one process. See api.md.
module api;

import dfft;
import dfft_mir : rcFft, rcRfft;
import mir.rc.array : RCArray;
static import v020;
import core.memory : GC;
import core.time : MonoTime;
import std.algorithm : min, max, sort;
import std.complex : Complex, abs;
import std.exception : enforce;
import std.math : isFinite;
import std.stdio : writeln, writefln;

private enum Path
{
    general, power, into, checked, tables, rcPlan, oneOff, oldOneOff, gcResult, rcResult
}

private void measure(T, bool realInput)(size_t n)
{
    alias Z = Complex!T;
    static if (realInput)
    {
        alias E = T;
        alias Plan = FftRealPlan!T;
        alias General = v020.GeneralRealPlan!T;
        alias Power = v020.RealPlan!T;
        alias transform = rfft;
        alias legacy = v020.rfft;
        alias into = rfftInto;
        alias checked = tryRfftInto;
        alias rc = rcRfft;
        enum kind = "real";
    }
    else
    {
        alias E = Z;
        alias Plan = FftComplexPlan!T;
        alias General = v020.GeneralPlan!T;
        alias Power = v020.ComplexPlan!T;
        alias transform = fft;
        alias legacy = v020.fft;
        alias into = fftInto;
        alias checked = tryFftInto;
        alias rc = rcFft;
        enum kind = "complex";
    }
    auto input = new E[n];
    foreach (i, ref x; input)
    {
        const a = cast(T)((i * 53 % 97 - 48.0) / 48);
        static if (realInput) x = a;
        else x = Z(a, cast(T)((i * 17 % 37 - 18.0) / 18));
    }

    const saved = input.dup;
    auto expected = legacy(input);
    enforce(input == saved);
    auto output = new Z[expected.length];
    auto general = General(n);
    auto plan = Plan(n);
    const spec = plan.spec;
    auto owner = prepareFft!RCArray(spec);
    auto tables = new Z[spec.tableLength];
    enforce(spec.initialize(tables));
    auto work = new Z[spec.forwardScratchLength];
    const isPower = (n & (n - 1)) == 0;
    auto power = isPower ? Power(n) : Power.init;

    // Keep allocating results alive until their last read. Check every bin
    // once outside timing, then consume a rotating bin on each iteration.
    double execute(bool verify)(Path path, size_t k)
    {
        double read(scope const(Z)[] bins)
        {
            static if (verify)
            {
                enforce(bins.length == expected.length);
                foreach (i, z; bins)
                    enforce(abs(z - expected[i]) / n < 100 * T.epsilon);
            }
            return bins[k % bins.length].re;
        }
        final switch (path)
        {
            case Path.general:
                static if (realInput) general.forward(input, output, work);
                else
                {
                    output[] = input[];
                    general.forward(output, work);
                }
                break;
            case Path.power:
                power.forward(input, output);
                break;
            case Path.into: into(plan, input, output, work); break;
            case Path.checked: enforce(checked(plan, input, output, work) == FftStatus.success); break;
            case Path.tables:
                static if (realInput) spec.rfftInto(tables, input, output, work);
                else spec.fftInto(tables, input, output, work);
                break;
            case Path.rcPlan: into(owner, input, output, work); break;
            case Path.oneOff: return read(transform(input));
            case Path.oldOneOff: return read(legacy(input));
            case Path.gcResult: return read(transform(plan, input));
            case Path.rcResult:
                auto bins = rc(plan, input);
                return read(bins[]);
        }
        return read(output);
    }

    enum count = Path.max + 1;
    double[9][count] times;
    size_t[count] reps, bytes;
    double[count] sums;
    foreach (i; 0 .. count)
    {
        const path = cast(Path)i;
        if (!isPower && path == Path.power) continue;
        // A partial write must not inherit correct bins from the preceding path.
        output[] = Z(T.nan, T.nan);
        execute!true(path, 0);
        enforce(input == saved);
        const allocating = path >= Path.oneOff;
        reps[i] = max(4, min(8192, (allocating ? 16384 : 131072) / n));
    }
    foreach (round; 0 .. 10)
        foreach (j; 0 .. count)
        {
            const i = (round + j) % count;
            if (!reps[i]) continue;
            double sum = 0;
            const before = GC.allocatedInCurrentThread;
            const start = MonoTime.currTime;
            foreach (k; 0 .. reps[i]) sum += execute!false(cast(Path)i, k);
            const elapsed = (MonoTime.currTime - start).total!"nsecs";
            const allocated = GC.allocatedInCurrentThread - before;
            if (i < Path.oneOff) enforce(!allocated);
            enforce(isFinite(sum) && input == saved);
            if (round) times[i][round - 1] = double(elapsed) / reps[i];
            bytes[i] = allocated / reps[i];
            sums[i] = sum;
        }
    foreach (i; 0 .. count)
    {
        if (!reps[i]) continue;
        auto row = sort(times[i][]);
        writefln("%s,%s,%s,%s,%s,%s,%.2f,%.2f,%.2f,%.9g", T.stringof, kind, n,
            cast(Path)i, reps[i], bytes[i], row[4], row[0], row[8], sums[i]);
    }
}

void main()
{
    writeln("precision,kind,n,path,reps,gc_bytes,median_ns,min_ns,max_ns,checksum");
    foreach (n; [8, 64, 256, 1000, 1024, 1009, 4096, 16384])
    {
        measure!(double, true)(n);
        measure!(double, false)(n);
        measure!(float, true)(n);
        measure!(float, false)(n);
    }
}
