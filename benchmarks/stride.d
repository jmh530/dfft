module stride;

// Compile a private copy in this module so the experiment can reuse the
// packing and butterfly kernels without adding hooks to the public library.
import std.string : indexOf, replace;
private enum nativeSource = import("dfft.d");
private enum header = "module dfft;";
static assert(nativeSource.indexOf(header) >= 0);
mixin(nativeSource[nativeSource.indexOf(header) + header.length .. $]);

import core.memory : GC;
import core.time : MonoTime;
import mir.ndslice.dynamic : reversed;
import mir.ndslice.slice : sliced;
import std.algorithm : max, min, sort;
import std.math : abs, isFinite;
import std.stdio : writefln, writeln;

private struct Column(T)
{
    T[] storage;
    ptrdiff_t first, step;

    ref T opIndex(size_t i) return scope @safe pure nothrow @nogc
    {
        return storage[first + cast(ptrdiff_t) i * step];
    }
}

// Fold the strided load into packing, or into real-to-complex promotion
// for odd lengths. Keep the actual FFT contiguous in both cases.
private void readView(T, V)(ref const GeneralRealPlan!T p, scope V view,
    scope Complex!T[] bins, scope Complex!T[] work) @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    const n = p.length;
    if (n == 1)
    {
        bins[0] = Z(view[0], 0);
        return;
    }
    if (n % 2)
    {
        auto x = work[0 .. n];
        foreach (i, ref z; x) z = Z(view[i], 0);
        p.plan.forward(x, work[n .. $]);
        bins[] = x[0 .. bins.length];
        bins[0].im = 0;
        return;
    }
    auto pairs = bins[0 .. n/2];
    foreach (i, ref z; pairs) z = Z(view[2*i], view[2*i+1]);
    p.plan.forward(pairs, work);
    p.packing.finish(bins);
}

private void writeView(T, V)(ref const GeneralRealPlan!T p, scope const(Complex!T)[] bins,
    scope V view, scope Complex!T[] work) @safe pure nothrow @nogc
{
    const n = p.length;
    if (n == 1)
    {
        view[0] = bins[0].re;
        return;
    }
    if (n % 2)
    {
        auto x = work[0 .. n];
        x[0 .. bins.length] = bins[];
        x[0].im = 0;
        foreach (i; bins.length .. n) x[i] = conj(x[n-i]);
        p.plan.inverse(x, work[n .. $]);
        foreach (i, z; x) view[i] = z.re;
        return;
    }
    auto pairs = work[0 .. n/2];
    p.packing.prepare(bins, pairs);
    p.plan.inverse(pairs, work[n/2 .. $]);
    foreach (i, z; pairs)
    {
        view[2*i] = z.re;
        view[2*i+1] = z.im;
    }
}

private void compare(T)(size_t n, int step)
{
    alias Z = Complex!T;
    const pitch = abs(step);
    const col = pitch / 2;
    auto src = new T[n*pitch], dst = new T[n*pitch];
    src[] = dst[] = -9;
    auto input = src.sliced(n, pitch)[0 .. $, col];
    auto output = dst.sliced(n, pitch)[0 .. $, col];
    if (step < 0)
    {
        input = input.reversed;
        output = output.reversed;
    }
    const first = cast(ptrdiff_t)(step < 0 ? (n-1)*pitch + col : col);
    auto raw = Column!T(src, first, step);
    auto target = Column!T(dst, first, step);
    auto x = new T[n], temp = new T[n];
    foreach (i, ref v; x)
    {
        v = T(i*53 % 97 - 48.0) / 48;
        raw[i] = v;
        enforce(input[i] == v);
    }
    auto p = GeneralRealPlan!T(n);
    auto bins = new Z[p.bins], work = new Z[p.scratchLength];
    p.forward(x, bins, work);
    auto expected = bins.dup;
    auto restored = new T[n];
    p.inverse(expected, restored, work);
    foreach (i, v; restored) enforce(abs(v - x[i]) < 100*T.epsilon);

    enum names = ["flat-copy", "mir-copy", "flat-fused", "mir-fused", "contiguous"];
    const count = step == 1 ? names.length : names.length - 1;
    void forward(size_t mode) @safe nothrow @nogc
    {
        switch (mode)
        {
            case 0: foreach (i, ref v; temp) v = raw[i]; break;
            case 1: foreach (i, ref v; temp) v = input[i]; break;
            case 2: return readView(p, raw, bins, work);
            case 3: return readView(p, input, bins, work);
            default: return p.forward(src, bins, work);
        }
        p.forward(temp, bins, work);
    }
    void inverse(size_t mode) @safe nothrow @nogc
    {
        switch (mode)
        {
            case 0:
                p.inverse(expected, temp, work);
                foreach (i, v; temp) target[i] = v;
                return;
            case 1:
                p.inverse(expected, temp, work);
                foreach (i, v; temp) output[i] = v;
                return;
            case 2: return writeView(p, expected, target, work);
            case 3: return writeView(p, expected, output, work);
            default: return p.inverse(expected, dst, work);
        }
    }
    foreach (mode; 0 .. count)
    {
        bins[] = Z.init;
        forward(mode);
        enforce(bins == expected);
        dst[] = -9;
        inverse(mode);
        foreach (i, v; restored) enforce(target[i] == v && raw[i] == x[i]);
        foreach (i, v; dst)
            if (i % pitch != col) enforce(v == -9 && src[i] == -9);
    }

    const reps = max(4, min(4096, 131072/n));
    foreach (inv; [false, true])
    {
        double[9][names.length] times;
        double checksum = 0;
        foreach (round; 0 .. 10)
            foreach (j; 0 .. count)
            {
                const mode = (round+j) % count;
                const before = GC.allocatedInCurrentThread;
                const start = MonoTime.currTime;
                if (inv)
                    foreach (k; 0 .. reps)
                    {
                        inverse(mode);
                        checksum += target[k % n];
                    }
                else
                    foreach (k; 0 .. reps)
                    {
                        forward(mode);
                        checksum += bins[k % bins.length].re;
                    }
                const elapsed = (MonoTime.currTime - start).total!"nsecs";
                enforce(GC.allocatedInCurrentThread == before);
                if (round) times[mode][round-1] = double(elapsed)/reps;
            }
        enforce(isFinite(checksum));
        foreach (mode; 0 .. count)
        {
            auto row = times[mode][];
            sort(row);
            writefln("%s,%s,%s,%s,%s,%s,%s,%.1f,%.1f,%.1f,%.9g", T.stringof, n, step,
                inv ? "inverse" : "forward", names[mode], mode < 2 ? n*T.sizeof : 0,
                reps, row[4], row[0], row[8], checksum);
        }
    }
}

// Instantiate the same radix-two butterflies and permutation on a Mir
// view. Only the buffer type changes. No private dfft symbols are exported.
private struct ViewKernel(T, View)
{
    alias Z = Complex!T;
    const(Z)[] roots;
    private enum begin = nativeSource.indexOf("private static void reorder(");
    private enum end = nativeSource.indexOf("\n}", begin);
    static assert(begin >= 0 && end > begin);
    mixin(nativeSource[begin .. end].replace("scope Z[] buffer", "scope View buffer"));
}

// Each call starts and ends in the column, including the intermediate
// spectrum between forward and inverse. Time pairs to keep values bounded.
private void compareComplex(T)(size_t n, int step)
{
    alias Z = Complex!T;
    const pitch = abs(step);
    const col = pitch/2;
    auto data = new Z[n*pitch];
    data[] = Z(-9, -9);
    auto view = data.sliced(n, pitch)[0 .. $, col];
    if (step < 0) view = view.reversed;
    const first = cast(ptrdiff_t)(step < 0 ? (n-1)*pitch + col : col);
    auto raw = Column!Z(data, first, step);
    auto plan = ComplexPlan!T(n);
    auto direct = ViewKernel!(T, typeof(view))(plan.kernel.roots);
    auto tmp = new Z[n], seed = new Z[n];
    foreach (i, ref z; seed)
        z = Z(T(i*53 % 97 - 48.0) / 48, T(i*17 % 61 - 30.0) / 30);
    auto expected = fft(seed);

    void run(bool inv)(size_t mode) @safe nothrow @nogc
    {
        if (mode == 2)
        {
            static if (inv) direct.reorder(view);
            direct.unordered!inv(view);
            static if (inv)
            {
                const scale = T(1)/cast(T)n;
                foreach (i; 0 .. n) view[i] *= scale;
            }
            else direct.reorder(view);
            return;
        }
        if (mode == 0) foreach (i, ref z; tmp) z = raw[i];
        else foreach (i, ref z; tmp) z = view[i];
        static if (inv) plan.inverse(tmp);
        else plan.forward(tmp);
        if (mode == 0) foreach (i, z; tmp) raw[i] = z;
        else foreach (i, z; tmp) view[i] = z;
    }

    enum names = ["flat-copy", "mir-copy", "mir-inplace"];
    double[9][names.length] times;
    const reps = max(2, min(2048, 65536/n));
    double checksum = 0;
    foreach (round; 0 .. 10)
        foreach (j; 0 .. names.length)
        {
            const mode = (j+round) % names.length;
            foreach (i, z; seed) raw[i] = z;
            run!false(mode);
            foreach (i, z; expected) enforce(raw[i] == z);
            run!true(mode);
            foreach (i, z; seed)
            {
                import std.complex : abs;
                enforce(abs(raw[i] - z) < 100*T.epsilon);
            }
            const before = GC.allocatedInCurrentThread;
            const start = MonoTime.currTime;
            foreach (k; 0 .. reps)
            {
                run!false(mode);
                checksum += raw[k % n].re;
                run!true(mode);
            }
            const elapsed = (MonoTime.currTime - start).total!"nsecs";
            enforce(GC.allocatedInCurrentThread == before);
            if (round) times[mode][round-1] = double(elapsed)/reps;
            foreach (i, z; data)
                if (i % pitch != col) enforce(z == Z(-9, -9));
        }
    enforce(isFinite(checksum));
    foreach (mode, name; names)
    {
        auto row = times[mode][];
        sort(row);
        writefln("%s,%s,%s,complex-pair,%s,%s,%s,%.1f,%.1f,%.1f,%.9g",
            T.stringof, n, step, name, mode < 2 ? n*Z.sizeof : 0,
            reps, row[4], row[0], row[8], checksum);
    }
}

void main()
{
    writeln("type,n,stride,direction,method,extra_bytes,reps,median_ns,min_ns,max_ns,checksum");
    foreach (n; [1, 16, 63, 240, 1024, 4093, 16384])
        foreach (step; [1, 2, 8, -8, 64])
        {
            compare!float(n, step);
            compare!double(n, step);
        }
    foreach (n; [16, 256, 1024, 16384])
        foreach (step; [1, 2, 8, -8, 64])
        {
            compareComplex!float(n, step);
            compareComplex!double(n, step);
        }
}
