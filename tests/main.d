module tests;

import dfft;
import std.complex : Complex, conj, abs;
import std.math : abs, cos, sin, log2, PI, sqrt;
import std.algorithm : max;

void main() {}

// The real part of the complex autocorrelation is the sum of the two
// real autocorrelations. Reduce eight split chains to four forward FFTs.
@safe unittest
{
    import std.math : isClose;
    foreach (half; [7, 8, 513, 512])
    {
        size_t n = 1;
        while (n < 2 * half) n *= 2;
        auto plan = FftComplexPlan!double(n);
        auto x = new double[8 * half];
        foreach (i, ref v; x) v = (i * 37 % 101) / 100.0 - 0.4;
        auto buffer = new Sample[n];
        auto power = new Sample[n];
        power[] = Sample(0, 0);
        for (size_t start = 0; start < x.length; start += 2 * half)
        {
            foreach (i; 0 .. half)
                buffer[i] = Sample(x[start + i], x[start + half + i]);
            buffer[half .. $] = Sample(0, 0);
            assert(plan.fftUnordered(buffer));
            foreach (i, z; buffer) power[i].re += z.re * z.re + z.im * z.im;
        }
        assert(plan.ifftUnordered(power));
        foreach (lag; 0 .. half)
        {
            double expected = 0;
            foreach (c; 0 .. 8)
                foreach (i; lag .. half)
                    expected += x[c * half + i] * x[c * half + i - lag];
            assert(isClose(power[lag].re, expected, 1e-11, 1e-11));
        }
    }
}

// An unordered product must give the same circular convolution across
// both stage schedules, including the transition to a second fused pair.
@safe unittest
{
    import std.meta : AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        Complex!T[512] left, right, product, factor;
        foreach (n; [8, 16, 32, 64, 128, 256, 512])
        {
            auto plan = FftComplexPlan!T(n);
            auto x = left[0 .. n], y = right[0 .. n];
            foreach (j; 0 .. n)
            {
                x[j] = Complex!T((j % 7 - 3) / T(4), (j % 5 - 2) / T(4));
                y[j] = Complex!T((j % 3 - 1) / T(2), (j % 11 - 5) / T(8));
            }
            auto a = product[0 .. n], b = factor[0 .. n];
            a[] = x[];
            b[] = y[];
            assert(plan.fftUnordered(a));
            assert(plan.fftUnordered(b));
            foreach (j, ref z; a) z *= b[j];
            assert(plan.ifftUnordered(a));
            foreach (k; 0 .. n)
            {
                auto expected = Wide(0, 0);
                foreach (j; 0 .. n) expected += x[j] * y[(k + n - j) % n];
                assert(abs(Wide(a[k].re, a[k].im) - expected) < 16 * n * T.epsilon);
            }
        }
    }}
}

private alias Wide = Complex!real;

private Wide direct(T)(const(Complex!T)[] x, size_t k, bool inverse) @safe
{
    auto sum = Wide(0, 0);
    foreach (j, z; x)
    {
        const angle = (inverse ? 2 : -2) * PI * ((ulong(j)*k) % x.length) / x.length;
        sum += Wide(z.re, z.im) * Wide(cos(angle), sin(angle));
    }
    return inverse ? sum / x.length : sum;
}

// Force inference of every native execution path under downstream attributes.
private void exercise(T)(ref const FftComplexPlan!T plan, ref const FftRealPlan!T rp,
    scope Complex!T[] a, scope Complex!T[] b, scope T[] x)
    @safe pure nothrow @nogc
{
    assert(plan.tryFftInto(a, a, null) == FftStatus.success);
    assert(plan.tryIfftInto(a, a, null) == FftStatus.success);
    assert(plan.tryFftInto(a, b, null) == FftStatus.success);
    assert(plan.tryIfftInto(b, a, null) == FftStatus.success);
    assert(plan.fftUnordered(a));
    assert(plan.ifftUnordered(a));
    assert(rp.tryRfftInto(x, a[0 .. rp.bins], null) == FftStatus.success);
    assert(rp.tryIrfftInto(a[0 .. rp.bins], x, b) == FftStatus.success);
}

private void validate(T)() @safe
{
    alias Z = Complex!T;
    uint seed = 137;
    T draw()
    {
        seed = seed * 1664525 + 1013904223;
        return cast(T)((seed >> 8) / 8388608.0 - 1);
    }
    auto scratch = new Z[32768];
    foreach (n; [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 16384, 65536, 8])
    {
        auto plan = FftComplexPlan!T(n);
        auto rp = FftRealPlan!T(n);
        auto a = new Z[n], b = new Z[n];
        auto x = new T[n];
        const tol = 12 * T.epsilon * (1 + log2(real(n)));
        foreach (signal; 0 .. (n <= 256 ? 7 : 1))
        {
            foreach (i, ref z; a)
            {
                const angle = 2 * PI * 3 * i / n;
                final switch (cast(Kind) signal)
                {
                    case Kind.random: z = Z(draw(), draw()); break;
                    case Kind.tone: z = Z(cast(T)cos(angle), cast(T)sin(angle)); break;
                    case Kind.constant: z = Z(3, 0); break;
                    case Kind.alternating: z = Z(i % 2 ? -1 : 1, 0); break;
                    case Kind.sparse: z = Z(i == n/2 ? -5 : 0, 0); break;
                    case Kind.large: z = Z(draw(), draw()) * (T.max / 1024); break;
                    case Kind.small: z = Z(draw(), draw()) * (T.min_normal * 1024); break;
                }
                x[i] = z.re;
            }
            auto original = a.dup;
            auto copy = plan;
            assert(copy.tryFftInto(a, b, null) == FftStatus.success);
            assert(a == original);
            assert(plan.tryFftInto(a, a, null) == FftStatus.success);
            assert(a == b && b == fft(original));
            auto inv = ifft(original);
            auto y = rfft(x);
            assert(y[0].im == 0 && y[$-1].im == 0);
            auto full = new Z[n];
            foreach (i, v; x) full[i] = Z(v, 0);
            assert(plan.tryFftInto(full, full, null) == FftStatus.success);
            auto saved = y.dup;
            auto restored = new T[n];
            assert(rp.tryIrfftInto(y, restored, scratch) == FftStatus.success);
            assert(y == saved && restored == irfft(y, n));
            assert(plan.tryIfftInto(a, a, null) == FftStatus.success);
            real scale = 0;
            foreach (v; original) scale = max(scale, abs(real(v.re)), abs(real(v.im)));
            if (scale == 0) scale = 1;
            real energy = 0, spectral = 0, error = 0, peak = 0, halfPeak = 0;
            foreach (k, z; original)
            {
                const value = Wide(z.re, z.im) / scale;
                const bin = Wide(b[k].re, b[k].im) / scale;
                const diff = Wide(a[k].re, a[k].im) / scale - value;
                energy += value.re^^2 + value.im^^2;
                spectral += bin.re^^2 + bin.im^^2;
                error += diff.re^^2 + diff.im^^2;
                const refBin = k < y.length ? y[k] : conj(y[n-k]);
                const realErr = abs(Wide(full[k].re, full[k].im) -
                    Wide(refBin.re, refBin.im)) / scale;
                halfPeak = max(halfPeak, realErr);
                assert(realErr <= tol * n);
                assert(abs(real(restored[k]) - x[k]) / scale <= tol);
                if (n <= 256)
                {
                    const delta = abs(bin - direct(original, k, false) / scale);
                    peak = max(peak, delta);
                    assert(delta <= tol * n);
                    assert(abs(Wide(inv[k].re, inv[k].im) / scale -
                        direct(original, k, true) / scale) <= tol);
                }
            }
            assert(abs(spectral / n - energy) <= tol * energy);
            assert(sqrt(error / energy) <= tol);
            version (Report)
            {
                import std.stdio : writefln;
                writefln("%s,%s,%s,%.6g,%.6g,%.6g,%.6g", T.stringof, n, signal,
                    n <= 256 ? peak / n : real.nan, halfPeak / n,
                    sqrt(error / energy), abs(spectral / n / energy - 1));
            }
            exercise(plan, rp, a, b, x);
        }
    }
}

private enum Kind { random, tone, constant, alternating, sparse, large, small }

@safe unittest
{
    validate!float();
    validate!double();
    validate!real();
}

// Invalid sizes and overlap are reported without writing to the destination.
@safe unittest
{
    import std.exception : assertThrown;

    static assert(!__traits(compiles, FftComplexPlan!int(2)));
    assert(!FftComplexPlan!double.supports(size_t.max));
    assert(FftRealPlan!float(3).length == 3);
    assertThrown(irfft([Sample(0, 0)], 2));
    auto p = FftComplexPlan!double(4);
    auto r = FftRealPlan!double(4);
    Sample[8] b;
    double[4] x;
    version (assert)
    {
        assert(p.tryFftInto(b[], b[], null) != FftStatus.success);
        assert(p.tryIfftInto(b[0 .. 4], b[1 .. 5], null) != FftStatus.success);
        assert(r.tryRfftInto(x[], b[], null) != FftStatus.success);
        assert(r.tryIrfftInto(b[0 .. 3], x[], b[3 .. 4]) != FftStatus.success);
        assert(r.tryIrfftInto(b[0 .. 3], x[], b[1 .. 3]) != FftStatus.success);
    }
}

// Linear convolution, cross-correlation and arbitrary half-spectrum input.
@safe unittest
{
    double[8] a = [1, 2, 3, 0, 0, 0, 0, 0], b = [4, 5, 0, 0, 0, 0, 0, 0];
    auto x = rfft(a[]), y = rfft(b[]);
    auto cross = x.dup;
    foreach (k, ref v; x)
    {
        cross[k] *= conj(y[k]);
        v *= y[k];
    }
    auto c = irfft(x, 8), d = irfft(cross, 8);
    foreach (i, v; [4, 13, 22, 15, 0, 0, 0, 0]) assert(abs(c[i] - v) < 1e-13);
    foreach (i, v; [14, 23, 12, 0, 0, 0, 0, 5]) assert(abs(d[i] - v) < 1e-13);
    Sample[5] bins = [Sample(1, 2), Sample(3, 4), Sample(-1, 3), Sample(0, 5), Sample(7, 8)];
    auto actual = irfft(bins[], 8);
    auto full = bins[].dup;
    full[0].im = full[4].im = 0;
    foreach_reverse (i; 1 .. 4) full ~= conj(bins[i]);
    foreach (i, v; actual) assert(abs(v - direct(full, i, true).re) < 1e-13);
}

// Reassign and move the original while an independent copy is in use.
@safe unittest
{
    import core.lifetime : move;
    auto p = FftComplexPlan!double(8);
    auto copy = p;
    p = FftComplexPlan!double(4);
    auto moved = move(p);
    Sample[8] x;
    x[] = Sample(0, 0);
    x[1] = Sample(1, 0);
    assert(copy.tryFftInto(x[], x[], null) == FftStatus.success);
    assert(copy.tryIfftInto(x[], x[], null) == FftStatus.success);
    assert(abs(x[1].re - 1) < 1e-14);
    assert(copy.length == 8 && moved.length == 4);
    assert(moved.tryFftInto(x[0 .. 4], x[0 .. 4], null) == FftStatus.success);
    assert(abs(x[1].im + 1) < 1e-14);

    auto rp = FftRealPlan!double(8);
    auto other = rp;
    rp = FftRealPlan!double(1);
    double[8] a = [1, -1, 1, -1, 1, -1, 1, -1];
    Sample[5] bins;
    assert(other.tryRfftInto(a[], bins[], null) == FftStatus.success);
    assert(bins[4] == Sample(8, 0));
    assert(other.tryIrfftInto(bins[], a[], x[]) == FftStatus.success);
    assert(a[1] == -1 && rp.bins == 1);
}

// A weak DC component amid near cancellation needs an absolute error check.
@safe unittest
{
    double[8] x = [1, -1, 1, -1, 1, -1, 1, -1 + 16 * double.epsilon];
    auto bins = rfft(x[]);
    assert(abs(bins[0].re - 16 * double.epsilon) <= double.epsilon);
    assert(abs(bins[4].re - 8) <= 16 * double.epsilon);
}

// A single impulse at index 1 gives the eighth roots of unity. Rounding
// the angle to double loses precision even when the output type is real.
@safe unittest
{
    real[8] x = [0, 1, 0, 0, 0, 0, 0, 0];
    auto plan = FftRealPlan!real(x.length);
    auto bins = plan.rfft(x);
    static assert(is(typeof(bins) == Wide[5]));
    const root = sqrt(0.5L);
    assert(abs(bins[1] - Wide(root, -root)) < 4 * real.epsilon);
    auto back = plan.irfft!8(bins);
    static assert(is(typeof(back) == real[8]));
    foreach (i, v; back) assert(abs(v - x[i]) < 8 * real.epsilon);

    // The sum retains the small difference even on targets where real
    // has more significand bits than double.
    x[0] = -1 + 8 * real.epsilon;
    assert(rfft(x)[0].re == 8 * real.epsilon);
    static if (real.max_exp > double.max_exp)
    {
        x[] = 0;
        x[0] = real(double.max) * 4;
        foreach (z; rfft(x)) assert(z == Wide(x[0], 0));
    }
}

// Independent forward bins, computed with 65-digit Python Decimal arithmetic
// and Taylor series for sine and cosine. With w = exp(-2*pi*i*k/n), each
// reference is x[1]*w + x[4]*w^^4. The inputs are exact in binary.
@safe unittest
{
    static void check(size_t n, size_t k, Wide expected) @safe
    {
        import std.format : format;
        auto x = new Wide[n];
        x[] = Wide(0, 0);
        x[1] = Wide(1, -0.5L);
        x[4] = Wide(-0.25L, 0.75L);
        const error = abs(fft(x)[k] - expected);
        assert(error < 32 * real.epsilon, format("fft n=%s k=%s error=%s", n, k, error));
    }

    // Mixed radix (7 * 5), then Bluestein with 32- and 24-point convolutions.
    check(35, 9, Wide(-0.656426089671852176982738538829037643L,
                      -0.193974236217425781092854077653602823L));
    check(17, 12, Wide(-0.575557225946104636734056552231264963L,
                        1.209170082202498622208924295546094043L));
    // Bin 10 is sensitive to rounding the radix-three sine to double.
    check(11, 10, Wide(0.708476944279607513099334011216028638L,
                      -0.560068893007521371309472635483798433L));

    // Packing 22 real samples invokes the 11-point complex transform.
    real[22] x;
    x[] = 0;
    x[1] = 1;
    x[4] = -0.25L;
    const expected = Wide(-0.067998544934510151771660243613472261L,
                          -1.124981646244832127903001026356391711L);
    assert(abs(rfft(x)[5] - expected) < 32 * real.epsilon);
}

private void generalCases(T)() @safe
{
    alias Z = Complex!T;
    auto scratch = new Z[50_000];
    foreach (n; [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 21, 23, 25, 26, 27, 30,
                 28, 32, 35, 45, 48, 49, 64, 75, 77, 81, 96, 97, 112, 121, 125, 150, 194, 196, 210,
                 225, 240, 257, 343, 768, 1000, 1023, 2401, 3000, 7168, 8186, 8191, 8192, 10007, 3])
    {
        auto plan = FftComplexPlan!T(n);
        auto copy = plan;
        auto realPlan = FftRealPlan!T(n);
        assert(realPlan.length == n && realPlan.bins == plan.realBins);
        assert(plan.length == n && plan.realBins == n / 2 + 1);
        assert(plan.realScratchLength == n + plan.scratchLength);
        auto input = new Z[n], samples = new T[n];
        auto bins = new Z[plan.realBins], restored = new T[n];
        const tol = 24 * T.epsilon * (1 + log2(real(n)));
        foreach (pass; 0 .. 2)
        {
            foreach (i, ref z; input)
            {
                samples[i] = pass ? T(i == n-1) : T(i*53 % 97 - 48.0) / 48;
                z = Z(samples[i], pass ? T(0) : T(i*17 % 61 - 30.0) / 30);
            }
            auto saved = input.dup;
            auto forward = fft(input);
            auto backward = ifft(input);
            assert(input == saved);
            assert(copy.tryFftInto(input, input, scratch) == FftStatus.success);
            assert(input == forward);
            assert(plan.tryIfftInto(input, input, scratch) == FftStatus.success);
            auto realInput = samples.dup;
            assert(plan.tryRfftInto(samples, bins, scratch) == FftStatus.success);
            assert(samples == realInput);
            // Compare packed execution with a full-length complex transform.
            auto packed = new Z[realPlan.bins];
            assert(realPlan.tryRfftInto(samples, packed, scratch[0 .. realPlan.forwardScratchLength]) == FftStatus.success);
            assert(samples == realInput && packed == rfft(samples));
            foreach (k, z; bins) assert(abs(z - packed[k]) <= tol * n);
            assert(bins[0].im == 0);
            if (n % 2 == 0) assert(bins[$-1].im == 0);
            auto originalBins = bins.dup;
            assert(copy.tryIrfftInto(bins, restored, scratch) == FftStatus.success);
            assert(bins == originalBins);
            auto unpacked = new T[n];
            assert(realPlan.tryIrfftInto(bins, unpacked, scratch[0 .. realPlan.scratchLength]) == FftStatus.success);
            assert(bins == originalBins && unpacked == irfft(bins, n));
            foreach (i, v; restored) assert(abs(v - unpacked[i]) <= tol);
            foreach (k; 0 .. n)
            {
                assert(abs(input[k] - saved[k]) < tol);
                assert(abs(restored[k] - samples[k]) < tol);
                if (pass) assert(abs(abs(forward[k]) - 1) < tol);
                // Every small bin, plus boundary and interior bins for long transforms.
                if (n > 257 && k != 0 && k != 1 && k != n/3 && k != n/2 && k != n-1)
                    continue;
                assert(abs(Wide(forward[k].re, forward[k].im) -
                    direct(saved, k, false)) <= tol * n);
                assert(abs(Wide(backward[k].re, backward[k].im) -
                    direct(saved, k, true)) <= tol);
            }
            foreach (i, v; samples) input[i] = Z(v, 0);
            foreach (k; 0 .. bins.length)
                if (n <= 257 || k == 0 || k == n/3 || k == n/2)
                    assert(abs(Wide(bins[k].re, bins[k].im) -
                        direct(input, k, false)) <= tol * n);
        }
    }
}

@safe unittest
{
    generalCases!float();
    generalCases!double();
    generalCases!real();
    // The last bin of an odd spectrum has a distinct conjugate partner.
    Sample[3] bins = [Sample(0, 7), Sample(0, 0), Sample(0, 1)];
    auto y = irfft(bins[], 5);
    foreach (i, v; y) assert(abs(v + 0.4 * sin(4 * PI * i / 5)) < 1e-14);
    assert(FftComplexPlan!double(16).scratchLength == 0);
    assert(FftComplexPlan!double(15).scratchLength == 15);
    assert(FftComplexPlan!double(343).scratchLength == 343);
    assert(FftComplexPlan!double(210).scratchLength == 210);
    assert(FftComplexPlan!double(77).scratchLength == 192);
    assert(FftComplexPlan!double(17).scratchLength == 32);
}

// The chirp for +(n-1) and -(n-1) shares one slot at the shortest
// embedding. Probe both extremes, including the adjacent larger sizes
// where sharing any further offsets would corrupt the result.
@safe unittest
{
    import std.meta : AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        alias Z = Complex!T;
        foreach (pair; [[33, 64], [34, 96], [47, 96], [51, 128],
                       [65, 128], [66, 192], [97, 192], [99, 256],
                       [769, 1536], [770, 2048], [65537, 131072]])
        {
            const n = pair[0];
            auto plan = FftComplexPlan!T(n);
            version (LDC_AddressSanitizer)
            {
                // ASan can put plan on a fake stack outside the GC's scan.
                // Keep a copy in thread-local storage through this iteration.
                static FftComplexPlan!T root = FftComplexPlan!T.init;
                root = plan;
                scope (exit) root = FftComplexPlan!T.init;
            }
            if (n == 65537)
            {
                import core.memory : GC;
                GC.collect();
            }
            assert(plan.scratchLength == pair[1]);
            auto scratch = new Z[plan.scratchLength + 1];
            scratch[$-1] = Z(2, 3);
            auto x = new Z[n];
            x[] = Z(0, 0);
            x[0] = Z(1, 2);
            x[$-1] = Z(-3, 1);
            auto saved = x.dup;
            assert(plan.tryFftInto(x, x, scratch[0 .. $-1]) == FftStatus.success);
            foreach (k; [0, 1, n/2, n-2, n-1])
                assert(abs(Wide(x[k].re, x[k].im) - direct(saved, k, false)) < 128*T.epsilon);
            assert(plan.tryIfftInto(x, x, scratch) == FftStatus.success);
            foreach (i, z; x) assert(abs(z - saved[i]) < 128*T.epsilon);
            assert(scratch[$-1] == Z(2, 3));
        }
    }}
}

// A length-4093 impulse needs an 8192-point convolution. Its unscaled
// inverse would overflow even though the requested DFT is constant.
@safe unittest
{
    import std.meta : AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        auto x = new Complex!T[4093];
        x[] = Complex!T(0, 0);
        const amplitude = T.max / 1024;
        x[0] = Complex!T(amplitude, 0);
        foreach (z; fft(x))
        {
            assert(abs(z.re / amplitude - 1) < 32 * T.epsilon);
            assert(abs(z.im / amplitude) < 32 * T.epsilon);
        }
    }}
}

@system unittest
{
    import std.exception : assertThrown;

    assertThrown(FftComplexPlan!double(0));
    assertThrown(FftComplexPlan!double(size_t.max));
    assertThrown(fft(new Sample[0]));
    assertThrown(rfft(new double[0]));
    assertThrown(irfft(new Sample[1], 0));
    assert(!FftComplexPlan!float.supports(size_t.max / Complex!float.sizeof));
    version (assert)
    {
        auto plan = FftComplexPlan!double(7);
        Sample[23] x;
        double[7] y;
        assert(plan.tryFftInto(x[0 .. 7], x[0 .. 7], x[7 .. 6 + plan.scratchLength]) != FftStatus.success);
        assert(plan.tryIfftInto(x[0 .. 7], x[0 .. 7], x[6 .. 22]) != FftStatus.success);
        assert(plan.tryRfftInto(y[], x[0 .. 4], x[]) != FftStatus.success);
        assert(plan.tryIrfftInto(x[0 .. 4], y[], x[4 .. 3 + plan.realScratchLength]) != FftStatus.success);
    }
}

@safe unittest
{
    import std.exception : assertThrown;
    alias Plan = FftRealPlan!double;
    assertThrown(Plan(0));
    assert(!Plan.supports(size_t.max));
    assert(Plan(8).forwardScratchLength == 0);
    assert(Plan(6).forwardScratchLength == 3);
    assert(Plan(6).scratchLength == 6);
    assert(Plan(14).forwardScratchLength == 7);
    assert(Plan(14).scratchLength == 14);
    assert(Plan(22).forwardScratchLength == 24);
    assert(Plan(22).scratchLength == 35);

    // Arbitrary bins, including ignored imaginary DC and Nyquist.
    foreach (n; [6, 10, 12, 14, 22, 28, 30, 56, 96, 98, 154, 224])
    {
        auto p = Plan(n);
        auto copy = p;
        auto full = new Sample[n];
        foreach (i, ref z; full[0 .. p.bins]) z = Sample(i % 7 - 3.0, i % 11 - 2.0);
        auto work = new Sample[p.scratchLength + 1];
        work[$-1] = Sample(11, 7);
        auto y = new double[n];
        assert(copy.tryIrfftInto(full[0 .. p.bins], y, work) == FftStatus.success);
        assert(work[$-1] == Sample(11, 7));
        full[0].im = full[n/2].im = 0;
        foreach (i; p.bins .. n) full[i] = conj(full[n-i]);
        foreach (i, v; y) assert(abs(v - direct(full, i, true).re) < 1e-13);
    }
}

// Recombining reflected pairs must not overflow on a finite impulse
// or flush two identical subnormal components by halving too early.
@safe unittest
{
    import std.meta : AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        foreach (n; [6, 8, 10])
        {
            auto x = new T[n];
            x[] = 0;
            foreach (amplitude; [T.max * T(0.75), T.min_normal * T.epsilon])
            {
                x[0] = amplitude;
                foreach (z; rfft(x)) assert(z == Complex!T(amplitude, 0));
            }
            auto bins = new Complex!T[n/2+1];
            bins[] = Complex!T(0, 0);
            bins[0].re = bins[$-1].re = T.max;
            foreach (i, v; irfft(bins, n))
                assert(abs(v / T.max - (i % 2 ? T(0) : T(2) / n)) <= T.epsilon);
        }
    }}
}

@system unittest
{
    version (assert)
    {
        auto p = FftRealPlan!double(14);
        double[14] x;
        Sample[8] bins;
        Sample[23] scratch;
        assert(p.tryRfftInto(x[], bins[], scratch[0 .. p.forwardScratchLength-1]) != FftStatus.success);
        assert(p.tryIrfftInto(bins[], x[], scratch[0 .. p.scratchLength-1]) != FftStatus.success);
        assert(p.tryRfftInto(x[], scratch[0 .. 8], scratch[]) != FftStatus.success);
        assert(p.tryIrfftInto(scratch[0 .. 8], x[], scratch[]) != FftStatus.success);
    }
}

@safe pure nothrow @nogc unittest
{
    static double dc() @safe pure nothrow @nogc
    {
        enum layout = FftRealPlan!double.requirements(2);
        double[2] samples = [1, 2];
        Sample[2] bins;
        assert(layout.tryRfftInto(null, samples[], bins[], null) == FftStatus.success);
        return bins[0].re;
    }
    static assert(dc() == 3);
}

// A shared allocation is valid up to the first overlapping scalar.
@system unittest
{
    version (assert)
    {
        import std.meta : AliasSeq;
        static foreach (T; AliasSeq!(float, double, real))
        {{
            alias Z = Complex!T;
            enum layout = FftRealPlan!T.requirements(8);
            Z[21] storage;
            auto tables = storage[0 .. 4];
            auto samples = cast(T[]) storage[4 .. 8];
            auto bins = storage[8 .. 13];
            auto work = storage[13 .. 21];
            assert(layout.initialize(tables));
            auto saved = tables.dup;
            samples[] = 0;
            samples[0] = 1;
            assert(layout.tryRfftInto(tables, samples, bins, null) == FftStatus.success);
            assert(layout.tryIrfftInto(tables, bins, samples, work) == FftStatus.success);
            assert(samples[0] == 1);

            auto scalars = cast(T[]) storage[];
            auto touchesTable = scalars[7 .. 15];
            auto touchesBins = scalars[9 .. 17];
            auto touchesWork = scalars[26 .. 34];
            assert(layout.tryRfftInto(tables, touchesTable, bins, null) != FftStatus.success);
            assert(layout.tryIrfftInto(tables, bins, touchesTable, work) != FftStatus.success);
            assert(tables == saved);

            auto packed = FftRealPlan!T(8);
            assert(packed.tryRfftInto(touchesBins, bins, null) != FftStatus.success);
            assert(packed.tryIrfftInto(bins, touchesWork, work) != FftStatus.success);
            auto realPlan = FftRealPlan!T(8);
            assert(realPlan.tryRfftInto(touchesWork, bins, work) != FftStatus.success);
            assert(realPlan.tryIrfftInto(bins, touchesBins, work) != FftStatus.success);
            auto general = FftComplexPlan!T(8);
            assert(general.tryRfftInto(touchesWork, bins, work) != FftStatus.success);
            assert(general.tryIrfftInto(bins, touchesBins, work) != FftStatus.success);
        }}
    }
}

// Size queries must work at compile time without constructing a plan.
@safe pure nothrow @nogc unittest
{
    alias C = FftComplexPlan!double;
    alias R = FftRealPlan!double;
    static assert(C.requirements(97).tableLength == 97 + 192 + 96);
    static assert(R.requirements(194).tableLength == 48 + 385);
    static assert(R.requirements(194).forwardScratchLength == 192);
    static assert(R.requirements(194).scratchLength == 289);
    static assert(R.requirements(1).scratchLength == 0);
    static assert(FftRealPlan!double.requirements(2).tableLength == 0);
    static assert(!FftRealPlan!double.supports(0));
    static assert(!FftRealPlan!double.supports(size_t.max / double.sizeof + 1));
    static assert(FftRealPlan!double.requirements(3).length == 3);
    static assert(FftComplexPlan!double.requirements(3).length == 3);
    static assert(!C.requirements(0).length && !R.requirements(0).length);
    static assert(!C.requirements(size_t.max).length && !R.requirements(size_t.max).length);
    // m = 2*(n-1) fits with n, but adding m/2 roots exceeds the byte limit.
    enum huge = (size_t.max / Sample.sizeof + 1) / 4 + 1;
    static assert(!C.supports(huge));
    static assert(!R.supports(2 * huge));
    static assert(!__traits(compiles, FftComplexSpec!double(32, 1)));
    static assert(!__traits(compiles, FftRealSpec!double(12, C.requirements(5))));
    // A call cannot manufacture a plan that escapes with local tables.
    Sample[128] tables;
    static assert(!__traits(compiles, C(C.requirements(11), tables[])));
    static assert(!__traits(compiles, R(R.requirements(22), tables[])));
    static assert(!__traits(compiles, R(22, tables[])));
}

private void checkLayouts(T)() @safe
{
    alias Z = Complex!T;
    foreach (n; [1, 2, 3, 4, 7, 8, 11, 14, 16, 17, 22, 34, 49, 64, 77, 97, 128, 194, 240])
    {
        const c = FftComplexPlan!T.requirements(n);
        const r = FftRealPlan!T.requirements(n);
        auto cp = FftComplexPlan!T(n);
        auto rp = FftRealPlan!T(n);
        assert(c.length == n && c.bins == n && c.scratchLength == cp.scratchLength);
        assert(cp.bins == n && cp.realBins == n / 2 + 1 && cp.realBins == r.bins);
        assert(FftRealPlan!T.supports(n) == (FftRealPlan!T.requirements(n).length != 0));
        assert(c.realScratchLength == cp.realScratchLength);
        assert(r.length == n && r.bins == rp.bins);
        assert(r.forwardScratchLength == rp.forwardScratchLength);
        assert(r.scratchLength == rp.scratchLength);
        if (cp.hasUnordered)
        {
            assert(c.scratchLength == 0 && r.forwardScratchLength == 0);
            assert(r.scratchLength == n / 2);
            assert(c.tableLength == n / 2 && r.tableLength == 2 * (n / 4));
        }

        auto ct = new Z[c.tableLength + 1], rt = new Z[r.tableLength + 1];
        ct[$-1] = rt[$-1] = Z(11, 7);
        assert(c.initialize(ct));
        assert(r.initialize(rt));
        assert(ct[$-1] == Z(11, 7) && rt[$-1] == Z(11, 7));
        auto originalC = ct.dup, originalR = rt.dup;
        auto work = new Z[max(c.scratchLength, r.scratchLength)];
        auto x = new Z[n], y = new T[n], bins = new Z[r.bins];
        foreach (pass; 0 .. 2)
        {
            foreach (i, ref z; x)
            {
                y[i] = T(i % 7) - T(pass);
                z = Z(y[i], T(i % 3));
            }
            auto expected = fft(x);
            assert(c.tryFftInto(ct[0 .. $-1], x, x, work[0 .. c.forwardScratchLength]) == FftStatus.success);
            assert(x == expected);
            assert(c.tryIfftInto(ct, x, x, work[0 .. c.scratchLength]) == FftStatus.success);
            assert(x == ifft(expected));
            assert(r.tryRfftInto(rt[0 .. $-1], y, bins, work[0 .. r.forwardScratchLength]) == FftStatus.success);
            assert(bins == rfft(y));
            assert(r.tryIrfftInto(rt, bins, y, work[0 .. r.scratchLength]) == FftStatus.success);
            assert(y == irfft(bins, n));
        }
        assert(ct == originalC && rt == originalR);
    }
}

@safe unittest
{
    checkLayouts!float();
    checkLayouts!double();
    checkLayouts!real();
}

// Keep plan construction and caller allocations outside the measured region.
private void checkAllocations(T)()
{
    import core.memory : GC;
    alias Z = Complex!T;
    foreach (n; [1, 16, 21, 22, 97])
    {
        auto cp = FftComplexPlan!T(n);
        auto rp = FftRealPlan!T(n);
        const c = FftComplexPlan!T.requirements(n);
        const r = FftRealPlan!T.requirements(n);
        auto ct = new Z[c.tableLength], rt = new Z[r.tableLength];
        auto x = new Z[n], y = new T[n], bins = new Z[r.bins];
        auto work = new Z[max(cp.realScratchLength, rp.scratchLength)];
        const before = GC.allocatedInCurrentThread;
        assert(c.initialize(ct));
        assert(r.initialize(rt));
        foreach (pass; 0 .. 3)
        {
            x[] = Z(0, 0);
            y[] = 0;
            x[pass % n] = Z(1, 0);
            y[pass % n] = 1;
            assert(cp.tryFftInto(x, x, work) == FftStatus.success);
            assert(cp.tryIfftInto(x, x, work) == FftStatus.success);
            assert(cp.tryRfftInto(y, bins, work) == FftStatus.success);
            assert(cp.tryIrfftInto(bins, y, work) == FftStatus.success);
            assert(rp.tryRfftInto(y, bins, work) == FftStatus.success);
            assert(rp.tryIrfftInto(bins, y, work) == FftStatus.success);
            assert(c.tryFftInto(ct, x, x, work) == FftStatus.success);
            assert(c.tryIfftInto(ct, x, x, work) == FftStatus.success);
            assert(c.tryRfftInto(ct, y, bins, work) == FftStatus.success);
            assert(c.tryIrfftInto(ct, bins, y, work) == FftStatus.success);
            assert(r.tryRfftInto(rt, y, bins, work) == FftStatus.success);
            assert(r.tryIrfftInto(rt, bins, y, work) == FftStatus.success);
            assert(abs(x[pass % n].re - 1) < 100 * T.epsilon);
            assert(abs(y[pass % n] - 1) < 100 * T.epsilon);
        }
        assert(GC.allocatedInCurrentThread == before);
        if (cp.hasUnordered)
        {
            auto power = FftComplexPlan!T(n);
            auto packed = FftRealPlan!T(n);
            auto destination = new Z[n];
            const start = GC.allocatedInCurrentThread;
            foreach (pass; 0 .. 3)
                exercise(power, packed, x, destination, y);
            assert(GC.allocatedInCurrentThread == start);
        }
    }
}

@system unittest
{
    checkAllocations!float();
    checkAllocations!double();
    checkAllocations!real();
}

@system unittest
{
    version (assert)
    {
        auto c = FftComplexPlan!double.requirements(11);
        auto r = FftRealPlan!double.requirements(22);
        Sample[52] tables;
        Sample[35] work;
        Sample[12] bins;
        double[22] x;
        assert(!c.initialize(tables[0 .. 46]));
        assert(!r.initialize(tables[0 .. 51]));
        assert(c.initialize(tables[]));
        assert(c.tryFftInto(tables[], tables[0 .. 11], tables[0 .. 11], work[]) != FftStatus.success);
        assert(c.tryIfftInto(tables[], bins[0 .. 11], bins[0 .. 11], tables[0 .. 24]) != FftStatus.success);
        assert(r.initialize(tables[]));
        assert(r.tryRfftInto(tables[0 .. 51], x[], bins[], work[]) != FftStatus.success);
        assert(r.tryIrfftInto(tables[], bins[], x[], work[0 .. 34]) != FftStatus.success);
        assert(r.tryRfftInto(tables[], x[], tables[0 .. 12], work[]) != FftStatus.success);
    }
}

private void checkOneOff(T, size_t n)() @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    Z[fftWorkspaceLength!T(n)] cw;
    Z[irfftWorkspaceLength!T(n)] rw;
    Z[n] z, spectrum;
    Z[n / 2 + 1] bins;
    T[n] x, back;
    z[] = Z(0, 0);
    z[n-1] = Z(1, -1);
    x[] = 0;
    x[n-1] = 1;
    assert(tryFftInto(z, spectrum, cw) == FftStatus.success);
    assert(tryIfftInto(spectrum, spectrum, cw) == FftStatus.success);
    assert(tryRfftInto(x, bins, rw[0 .. rfftWorkspaceLength!T(n)]) == FftStatus.success);
    assert(tryIrfftInto(bins, back, rw) == FftStatus.success);
    foreach (i; 0 .. n)
    {
        assert(abs(spectrum[i] - z[i]) < 100 * T.epsilon);
        assert(abs(back[i] - x[i]) < 100 * T.epsilon);
    }
}

@safe pure nothrow @nogc unittest
{
    static foreach (n; [1, 2, 7, 8, 9, 22, 97])
    {
        checkOneOff!(float, n)();
        checkOneOff!(double, n)();
        checkOneOff!(real, n)();
    }
    Sample[1] z = [Sample(1, 0)];
    double[1] x = [1];
    assert(tryFftInto(z, z, null) == FftStatus.success);
    assert(tryIfftInto(z, z, null) == FftStatus.success);
    assert(tryRfftInto(x, z, null) == FftStatus.success);
    assert(tryIrfftInto(z, x, null) == FftStatus.success);
    static assert(fftWorkspaceLength!double(0) == size_t.max);
    static assert(rfftWorkspaceLength!float(size_t.max) == size_t.max);
    static assert(irfftWorkspaceLength!double(22) == 87);
}

// A raw error code must not disappear behind FftStatus.success.
@safe unittest
{
    import dfft.backend : BackendPlan;

    static struct Unchecked
    {
        enum inPlace = false;
        static bool supports(size_t n) @safe pure nothrow @nogc { return n == 1; }
        this(size_t n) @safe { assert(n == 1); }
        int execute(bool inverse)(scope const(Sample)[] x, scope Sample[] y) const @safe
        {
            return -1;
        }
    }
    static assert(!__traits(compiles, BackendPlan!(double, Unchecked).sizeof));

    // Temporary slices select a void overload, but the adapter passes lvalues.
    static struct RefStatus
    {
        enum inPlace = true;
        static bool supports(size_t n) @safe pure nothrow @nogc { return n == 1; }
        this(size_t n) @safe { assert(n == 1); }
        auto execute(bool inverse)(scope const(Sample)[] x, auto ref Sample[] y) const @safe
        {
            static if (inverse && __traits(isRef, y)) return -1;
        }
    }
    static assert(!__traits(compiles, BackendPlan!(double, RefStatus).sizeof));

    static struct UncheckedReal
    {
        alias RealKernel = UncheckedReal;
        void forward(scope const(double)[] x, scope Sample[] y) const {}
        int inverse(scope const(Sample)[] x, scope double[] y) const { return -1; }
    }
    static assert(!__traits(compiles, FftRealPlan!(double, UncheckedReal).sizeof));

    static struct Checked
    {
        enum inPlace = true;
        static bool supports(size_t n) @safe pure nothrow @nogc { return n == 1; }
        this(size_t n) @safe { assert(n == 1); }
        void execute(bool inverse)(scope const(Sample)[] x, scope Sample[] y) const @safe
        {
            throw new Exception("kernel execution");
        }
    }
    auto plan = FftComplexPlan!(double, Checked)(1);
    Sample[1] x = [Sample(1, 0)];
    try
    {
        cast(void) plan.tryIfftInto(x, x, null);
        assert(0);
    }
    catch (Exception e) { assert(e.msg == "kernel execution"); }
}

// The optional backend may support only separate input and output.
@safe unittest
{
    import dfft.backend : BackendPlan;
    static struct PairKernel
    {
        enum inPlace = false;
        static bool supports(size_t n) @safe pure nothrow @nogc { return n == 2; }
        this(size_t n) @safe { assert(supports(n)); }
        void execute(bool inverse)(scope const(Sample)[] x, scope Sample[] y)
            const @safe pure nothrow @nogc
        {
            y[0] = x[0] + x[1];
            y[1] = x[0] - x[1];
        }
    }
    alias Plan = BackendPlan!(double, PairKernel);
    static assert(!Plan.inPlace && !Plan.hasUnordered);
    auto p = Plan(2);
    Sample[2] x = [Sample(2, 1), Sample(1, 0)];
    Sample[2] bins, y;
    p.forward(x[], bins[]);
    p.inverse(bins[], y[]);
    assert(x == y);

    alias C = FftComplexPlan!(double, PairKernel);
    alias R = FftRealPlan!(double, PairKernel);
    static assert(!C.inPlace && FftComplexPlan!double.inPlace);
    assert(C.tryCreate(1).status == FftStatus.unsupportedLength);
    auto complexPlan = C.tryCreate(2).orThrow();
    auto realPlan = R(2);
    assert(!complexPlan.hasUnordered && !complexPlan.fftUnordered(x));
    assert(complexPlan.tryFftInto(x, x, null) == FftStatus.overlap);
    assert(complexPlan.fft(x[]) == bins[]);
    assert(complexPlan.ifft(complexPlan.fft(x)) == x);
    assert(realPlan.scratchLength == 4 && complexPlan.realScratchLength == 4);
    double[2] signal = [3, 1];
    Sample[4] work;
    assert(realPlan.tryRfftInto(signal, bins, work[0 .. 3]) == FftStatus.insufficientWorkspace);
    assert(realPlan.tryRfftInto(signal, bins, work) == FftStatus.success);
    assert(bins == [Sample(4, 0), Sample(2, 0)]);
    bins[0].im = bins[1].im = 99;
    assert(realPlan.irfft!2(bins) == signal);
    assert(complexPlan.irfft(bins) == signal[]);
    assert(realPlan.irfft(realPlan.rfft(signal[])) == signal[]);
}

private void checkRealKernel(T)() @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    static struct FourPoint
    {
        @disable this(this);
        @disable void opAssign(FourPoint);
        static bool supports(size_t n) @safe pure nothrow @nogc { return n == 4; }
        this(size_t n) @safe pure nothrow @nogc { assert(n == 4); }

        // Consume both output slices by ref. The plan must still use the
        // entire original buffer when copying or normalizing the result.
        void forward(scope const(T)[] x, scope ref Z[] y) const @safe pure nothrow @nogc
        {
            assert(y.length == 3);
            y[0] = Z(x[0] + x[1] + x[2] + x[3], 99);
            y[1] = Z(x[0] - x[2], x[3] - x[1]);
            y[2] = Z(x[0] - x[1] + x[2] - x[3], 99);
            y = y[$ .. $];
        }

        void inverse(scope const(Z)[] y, scope ref T[] x) const @safe pure nothrow @nogc
        {
            assert(x.length == 4);
            x[0] = y[0].re + y[2].re + 2 * y[1].re;
            x[1] = y[0].re - y[2].re - 2 * y[1].im;
            x[2] = y[0].re + y[2].re - 2 * y[1].re;
            x[3] = y[0].re - y[2].re + 2 * y[1].im;
            x = x[$ .. $];
        }
    }
    // The complex kernel supports only two samples and must never be
    // constructed when selecting the four-sample real kernel.
    static struct Backend
    {
        alias RealKernel = FourPoint;
        enum inPlace = false;
        static bool supports(size_t n) @safe pure nothrow @nogc { return n == 2; }
        this(size_t n) @safe pure nothrow @nogc { assert(n == 2); }
        void execute(bool inverse)(scope const(Z)[] x, scope Z[] y) const @safe pure nothrow @nogc
        {
            y[0] = x[0] + x[1];
            y[1] = x[0] - x[1];
        }
    }
    alias Plan = FftRealPlan!(T, Backend);
    alias ComplexPlan = FftComplexPlan!(T, Backend);
    assert(ComplexPlan.supports(2) && !ComplexPlan.supports(4));
    assert(!Plan.init.scratchLength && !Plan.supports(0));
    assert(Plan.tryCreate(2).status == FftStatus.unsupportedLength);
    auto created = Plan.tryCreate(4);
    assert(created.status == FftStatus.success);
    ref plan = created.value;
    assert(plan.length == 4 && plan.bins == 3);
    assert(plan.forwardScratchLength == 3 && plan.scratchLength == 3);
    T[4] input = [1, 2, 3, 4], back;
    Z[3] bins, work;
    assert(plan.tryRfftInto(input, bins, work) == FftStatus.success);
    assert(bins == [Z(10, 0), Z(-2, 2), Z(-2, 0)]);
    auto fixed = plan.tryRfft(input);
    assert(fixed.status == FftStatus.success && fixed.value == bins);
    auto restored = plan.tryIrfft!4(fixed.value);
    assert(restored.status == FftStatus.success && restored.value == input);
    bins[0].im = bins[2].im = 42;
    auto saved = bins;
    assert(plan.tryIrfftInto(bins, back, work) == FftStatus.success);
    assert(back == input && bins == saved);
}

@safe pure nothrow @nogc unittest
{
    checkRealKernel!float();
    checkRealKernel!double();
    checkRealKernel!real();
}

private void checkButterfly(T)() @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    static struct Butterfly
    {
        enum inPlace = true;
        static bool supports(size_t n) @safe pure nothrow @nogc { return n == 2; }
        this(size_t n) @safe pure nothrow @nogc { assert(n == 2); }
        void execute(bool inverse)(scope const(Z)[] x, scope ref Z[] y)
            const @safe pure nothrow @nogc
        {
            const a = x[0], b = x[1];
            y[0] = a + b;
            y[1] = a - b;
            y = y[$ .. $];
        }
        void unordered(bool inverse)(scope ref Z[] x) const @safe pure nothrow @nogc
        {
            execute!inverse(x, x);
        }
    }
    auto plan = FftComplexPlan!(T, Butterfly).tryCreate(2).value;
    Z[2] x = [Z(2, 1), Z(1, 0)];
    auto saved = x;
    assert(plan.hasUnordered && plan.fftUnordered(x));
    assert(plan.ifftUnordered(x) && x == saved);
    assert(plan.tryFftInto(x, x, null) == FftStatus.success);
    Z[2] separate;
    assert(plan.tryIfftInto(x, separate, null) == FftStatus.success && separate == saved);
    assert(plan.tryIfftInto(x, x, null) == FftStatus.success && x == saved);
    T[2] signal = [1, 3], back;
    Z[2] work;
    assert(plan.tryRfftInto(signal, x, work) == FftStatus.success);
    assert(plan.tryIrfftInto(x, back, work) == FftStatus.success && back == signal);
}

// The backend supplies unscaled sums. Both inverse paths normalize once.
@safe pure nothrow @nogc unittest
{
    checkButterfly!float();
    checkButterfly!real();
}
