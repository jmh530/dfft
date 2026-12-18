// Compare dynamic complex results with a005a58 and v0.2.0 in one process.
module complex_copy;

static import beforedup;
static import dfft;
static import v020;
import core.memory : GC;
import core.time : MonoTime;
import std.algorithm : min, max, sort;
import std.complex : Complex;
import std.exception : enforce;
import std.math : isFinite;
import std.stdio : writeln, writefln;

private void measure(T)(size_t n)
{
    alias Z = Complex!T;
    auto input = new Z[n];
    foreach (i, ref z; input)
        z = Z(cast(T)((i * 53 % 97 - 48.0) / 48), cast(T)((i * 17 % 37 - 18.0) / 18));
    const saved = input.dup;
    auto old = beforedup.FftComplexPlan!T(n);
    auto plan = dfft.FftComplexPlan!T(n);
    enum paths = ["oldForward", "forward", "oldPrepared", "prepared",
        "oldInverse", "inverse", "v020Forward"];
    Z[] run(size_t path)
    {
        switch (path)
        {
            case 0: return beforedup.fft(input);
            case 1: return dfft.fft(input);
            case 2: return beforedup.fft(old, input);
            case 3: return dfft.fft(plan, input);
            case 4: return beforedup.ifft(input);
            case 5: return dfft.ifft(input);
            case 6: return v020.fft(input);
            default: assert(0);
        }
    }
    const reps = max(8, min(4096, 32768 / n));
    enum count = paths.length;
    double[13][count] samples;
    size_t[count] bytes;
    double[count] sums;
    foreach (path; 0 .. count)
    {
        auto result = run(path);
        enforce(result == run(path == 4 || path == 5 ? 4 : 0));
        enforce(input == saved && result.ptr !is input.ptr);
    }
    foreach (round; 0 .. 14)
        foreach (j; 0 .. count)
        {
            const path = (j + round) % count;
            double sum = 0;
            const before = GC.allocatedInCurrentThread;
            const start = MonoTime.currTime;
            foreach (k; 0 .. reps)
                sum += run(path)[k % n].re;
            const elapsed = (MonoTime.currTime - start).total!"nsecs";
            bytes[path] = (GC.allocatedInCurrentThread - before) / reps;
            enforce(isFinite(sum) && input == saved);
            sums[path] = sum;
            if (round) samples[path][round - 1] = double(elapsed) / reps;
        }
    foreach (i, path; paths)
    {
        auto row = sort(samples[i][]);
        writefln("%s,%s,%s,%s,%s,%.2f,%.2f,%.2f,%.9g", T.stringof, n, path,
            reps, bytes[i], row[6], row[0], row[12], sums[i]);
    }
}

void main()
{
    writeln("precision,n,path,reps,gc_bytes,median_ns,min_ns,max_ns,checksum");
    foreach (n; [8, 64, 256, 960, 1000, 1009, 1024, 1200, 4096, 16384])
    {
        measure!double(n);
        measure!float(n);
    }
}
