// Compile with two copies of dfft exposing only the permutation for timing.
module stages;

import current;
import old = previous;
import core.memory : GC;
import core.time : MonoTime;
import std.algorithm : max, sort;
import std.complex : Complex, abs;
import std.exception : enforce;
import std.math : isFinite, sqrt;
import std.stdio : writeln, writefln;

version (External)
    extern(C) void reference(int, int, const(Sample)*, Sample*);

private void compare(T)(int n)
{
    alias Z = Complex!T;
    auto src = new Z[n], x = new Z[n];
    auto samples = new T[n], restored = new T[n];
    uint seed = 4729;
    foreach (i, ref z; src)
    {
        seed = seed * 1664525 + 1013904223;
        samples[i] = cast(T)(seed / 2147483648.0 - 1);
        z = Z(samples[i], T(i*7 % 19 - 9.0) / 9);
    }
    auto before = old.GeneralPlan!T(n);
    auto after = GeneralPlan!T(n);
    const m = after.scratchLength;
    enforce(before.scratchLength == m);
    auto work = new Z[m];
    x[] = src[];
    after.forward(x, work);
    const spectrum = x.dup;
    version (Permutation)
    {
        auto baseline = src.dup;
        before.forward(baseline, work);
        enforce(baseline == spectrum);
        baseline[] = src[];
        x[] = src[];
        old.permute!T(baseline);
        permute!T(x);
        enforce(x == baseline);
        permute!T(x);
        enforce(x == src);
        x[] = spectrum[];
    }
    version (External)
    {
        auto input = new Sample[n], expected = new Sample[n];
        foreach (i, z; src) input[i] = Sample(z.re, z.im);
        reference(1, n, input.ptr, expected.ptr);
        double energy = 0, diff = 0;
        foreach (i, z; expected)
        {
            const d = Sample(x[i].re, x[i].im) - z;
            energy += z.re^^2 + z.im^^2;
            diff += d.re^^2 + d.im^^2;
        }
        const error = sqrt(diff / energy);
        enforce(error < 64 * T.epsilon);
        writefln("%s,%d,%.8g", T.stringof, n, error);
    }
    after.inverse(x, work);
    foreach (i, z; x) enforce(abs(z - src[i]) < 128 * T.epsilon);
    version (External) return;

    alias Call = double delegate(int);
    void time(string op, Call a, Call b, bool setup = false)
    {
        const reps = setup ? max(1, 4096/n) : max(2, 131072/n);
        double[11][2] times;
        ulong[2] bytes;
        double checksum = 0;
        foreach (round; 0 .. 12)
            foreach (j; 0 .. 2)
            {
                const mode = (round+j) % 2;
                auto call = mode ? b : a;
                const allocated = GC.allocatedInCurrentThread;
                const start = MonoTime.currTime;
                foreach (i; 0 .. reps) checksum += call(i);
                const elapsed = (MonoTime.currTime - start).total!"nsecs";
                const delta = GC.allocatedInCurrentThread - allocated;
                enforce(setup || !delta);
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
            writefln("%s,%d,%s,%s,%.1f,%.1f,%.1f,%d,%.9g",
                T.stringof, n, op, label, row[5], row[0], row[10], bytes[i], checksum);
        }
    }

    if (!m)
    {
        auto a = old.ComplexPlan!T(n);
        auto b = ComplexPlan!T(n);
        auto r = old.RealPlan!T(n);
        auto s = RealPlan!T(n);
        auto bins = new Z[s.bins], scratch = new Z[s.scratchLength];
        time("forward", (i) { a.forward(src, x); return x[i%n].re; },
                        (i) { b.forward(src, x); return x[i%n].re; });
        time("inverse", (i) { a.inverse(spectrum, x); return x[i%n].re; },
                        (i) { b.inverse(spectrum, x); return x[i%n].re; });
        time("permutation", (i) { old.permute!T(x); return x[i%n].re; },
                            (i) { permute!T(x); return x[i%n].re; });
        time("unordered-pair", (i) {
            x[] = src[]; a.forwardUnordered(x); a.inverseUnordered(x); return x[i%n].re;
        }, (i) {
            x[] = src[]; b.forwardUnordered(x); b.inverseUnordered(x); return x[i%n].re;
        });
        time("real-forward", (i) { r.forward(samples, bins); return bins[i%bins.length].re; },
                             (i) { s.forward(samples, bins); return bins[i%bins.length].re; });
        time("real-inverse", (i) { r.inverse(bins, restored, scratch); return restored[i%n]; },
                             (i) { s.inverse(bins, restored, scratch); return restored[i%n]; });
    }
    else
    {
        time("forward", (i) { x[] = src[]; before.forward(x, work); return x[i%n].re; },
                        (i) { x[] = src[]; after.forward(x, work); return x[i%n].re; });
        time("inverse", (i) { x[] = spectrum[]; before.inverse(x, work); return x[i%n].re; },
                        (i) { x[] = spectrum[]; after.inverse(x, work); return x[i%n].re; });
    }
    time("general-plan", (i) { before = old.GeneralPlan!T(n); return before.length; },
                         (i) { after = GeneralPlan!T(n); return after.length; }, true);
}

void main()
{
    version (External) writeln("type,n,forward_l2");
    else writeln("type,n,operation,version,median_ns,min_ns,max_ns,max_gc_bytes,checksum");
    version (Permutation)
        enum lengths = [32, 64, 128, 256, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 1048576];
    else
        enum lengths = [256, 512, 1024, 8192, 16384, 65536, 4093, 65537];
    foreach (n; lengths)
    {
        compare!float(n);
        compare!double(n);
    }
}
