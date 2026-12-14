module speed;

import dfft;
import core.memory : GC;
import core.time : MonoTime;
import std.algorithm : max, min, sort;
import std.complex : abs;
import std.exception : enforce;
import std.math : sqrt, isFinite;
import std.numeric : Fft;
import std.stdio : writeln, writefln;

version (External)
{
    import kiss : KissDouble;
    import eigen.unsupported.fft : FFT;
    import dfftw3.fftw3;
    extern(C) void reference(int, int, const(Sample)*, Sample*);
}

private struct Trial
{
    string name;
    double delegate(size_t) call;
    double[7] ns;
    ulong allocated;
    double error = double.nan;
}

private void run(int n)
{
    Trial[] trials;
    auto x = new Sample[n], y = new Sample[n];
    auto a = new double[n], b = new double[n];
    uint seed = 4729;
    foreach (i, ref z; x)
    {
        seed = seed * 1664525 + 1013904223;
        a[i] = seed / 2147483648.0 - 1;
        z = Sample(a[i], (i * 7 % 19) - 9.0);
    }

    void check(string name, double delegate(size_t) call, const(Sample)[] expected,
        bool prepared = false)
    {
        if (!prepared) call(0);
        double energy = 0, diff = 0;
        foreach (i, z; expected)
        {
            energy += z.re^^2 + z.im^^2;
            auto d = y[i] - z;
            diff += d.re^^2 + d.im^^2;
        }
        const err = sqrt(diff / energy);
        enforce(err < (name == "phobos" ? 1e-5 : 1e-11), name);
        trials ~= Trial(name, call, [0,0,0,0,0,0,0], 0, err);
    }

    const radix = FftPlan.supports(n);
    auto expected = new Sample[n];
    if (radix) expected = fft(x);
    else
    {
        version (External) reference(1, n, x.ptr, expected.ptr);
        else return;
    }

    // Keep every plan and owning matrix alive until all timed calls finish.
    auto p = FftPlan(radix ? n : 1);
    auto rp = RealPlan!double(radix ? n : 1);
    auto h = new Sample[rp.bins];
    auto work = new Sample[rp.scratchLength];
    auto strided = new double[8*n];
    foreach (i, v; a) strided[8*i] = v;
    auto ph = new Fft(radix ? n : 2);
    if (radix)
    {
        rp.forward(a, h);
        trials ~= Trial("plan", (j) {
            auto fresh = FftPlan(n);
            // Observe the table via the retained plan on the next warm call.
            p = fresh;
            return double(p.length);
        });
        trials ~= Trial("real-plan", (j) {
            rp = RealPlan!double(n);
            return double(rp.length);
        });
        trials ~= Trial("one-off", (j) => fft(x)[j%n].re);
        trials ~= Trial("real-one-off", (j) => rfft(a)[j%h.length].re);
        trials ~= Trial("inverse-one-off", (j) => inverseFft(expected)[j%n].re);
        trials ~= Trial("real-inverse-one-off", (j) => irfft(h, n)[j%n]);
        trials ~= Trial("gather8-real-forward", (j) {
            foreach (i, ref v; b) v = strided[8*i];
            rp.forward(b, h);
            return h[j%h.length].re;
        });
        trials ~= Trial("forward", (j) { p.forward(x, y); return y[j%n].re; });
        trials ~= Trial("inverse", (j) { p.inverse(expected, y); return y[j%n].re; });
        trials ~= Trial("in-place-reset", (j) { y[] = x[]; p.forward(y); return y[j%n].re; });
        trials ~= Trial("inverse-reset", (j) { y[] = expected[]; p.inverse(y); return y[j%n].re; });
        trials ~= Trial("unordered-reset", (j) {
            y[] = x[]; p.forwardUnordered(y); return y[j%n].re;
        });
        trials ~= Trial("real-forward", (j) { rp.forward(a, h); return h[j%h.length].re; });
        trials ~= Trial("real-inverse", (j) { rp.inverse(h, b, work); return b[j%n]; });
        check("phobos", (j) { ph.fft(x, y); return y[j%n].re; }, expected);
    }
    version (External)
    {
        if (!radix)
        {
            auto general = GeneralPlan!double(n);
            auto scratch = new Sample[general.scratchLength];
            check("general-forward", (j) {
                y[] = x[];
                general.forward(y, scratch);
                return y[j%n].re;
            }, expected);
        }
        auto kiss = ComplexPlan!(double, KissDouble)(n);
        static assert(!kiss.inPlace && !kiss.hasUnordered);
        check("kiss", (j) { kiss.forward(x, y); return y[j%n].re; }, expected);
        auto recovered = new Sample[n];
        kiss.inverse(y, recovered);
        foreach (i, z; x) enforce(abs(recovered[i] - z) < 1e-10);
        check("eigen", (j) { reference(0, n, x.ptr, y.ptr); return y[j%n].re; }, expected);
        check("pocket", (j) { reference(1, n, x.ptr, y.ptr); return y[j%n].re; }, expected);
        FFT!double eigen;
        auto src = eigen.fwd(x);
        auto dst = eigen.fwd(x);
        foreach (i, z; x) src[i] = z;
        eigen.fwd(dst, src);
        foreach (i, z; x) y[i] = dst[i];
        check("eigen-d", (j) { eigen.fwd(dst, src); return dst[j%n].re; }, expected, true);

        auto input = fftw_alloc_complex(n);
        auto output = fftw_alloc_complex(n);
        enforce(input && output);
        scope(exit) { fftw_free(input); fftw_free(output); }
        auto plan = fftw_plan_dft_1d(n, input, output, -1, 64);
        enforce(plan);
        scope(exit) fftw_destroy_plan(plan);
        input[0 .. n] = x[];
        fftw_execute(plan);
        y[] = output[0 .. n];
        check("fftw-estimate", (j) { fftw_execute(plan); return output[j%n].re; }, expected, true);
        // Timings must finish before scope(exit) destroys FFTW storage.
        measure(n, trials);
    }
    else measure(n, trials);
}

private void measure(int n, Trial[] trials)
{
    double checksum = 0;
    foreach (round; 0 .. 8)
        foreach (j; 0 .. trials.length)
        {
            ref t = trials[(j + round * 3) % trials.length];
            const reps = max(2, min(4096, 131072 / n));
            auto before = GC.allocatedInCurrentThread;
            auto start = MonoTime.currTime;
            foreach (i; 0 .. reps) checksum += t.call(i);
            auto elapsed = (MonoTime.currTime - start).total!"nsecs";
            if (round)
            {
                t.ns[round-1] = double(elapsed) / reps;
                t.allocated = max(t.allocated, (GC.allocatedInCurrentThread - before) / reps);
            }
        }
    enforce(isFinite(checksum));
    foreach (ref t; trials)
    {
        sort(t.ns[]);
        writefln("%d,%s,%.1f,%.1f,%.1f,%d,%.5g,%.8g", n, t.name,
            t.ns[3], t.ns[0], t.ns[6], t.allocated, t.error, checksum);
    }
}

void main()
{
    writeln("n,operation,median_ns,min_ns,max_ns,max_gc_bytes,relative_l2,rounds_checksum");
    foreach (n; [8, 32, 97, 240, 343, 1024, 3000, 4096, 16384, 262144]) run(n);
}
