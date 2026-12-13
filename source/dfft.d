/// One-dimensional Fourier transforms. See ComplexPlan and RealPlan.
module dfft;

import std.complex : Complex, conj;
import std.exception : enforce;

/// Double-precision sample and plan aliases retained from the extraction.
alias Sample = Complex!double;
/// ditto
alias FftPlan = ComplexPlan!double;

private enum scalar(T) = is(T == double) || is(T == float);

// Compute one quadrant in double even for float. Set the axes exactly.
private Complex!T phase(T)(size_t k, size_t n) @safe pure nothrow @nogc
{
    import std.math : PI, cos, sin;
    if (!k) return Complex!T(1, 0);
    if (4 * k == n) return Complex!T(0, -1);
    const angle = 2 * cast(double) PI * k / n;
    return Complex!T(cast(T) cos(angle), cast(T) -sin(angle));
}

private struct Radix2(T)
{
    alias Z = Complex!T;
    private Z[] roots;
    enum inPlace = true;

    static bool supports(size_t n) @safe pure nothrow @nogc
    {
        return n && !(n & (n - 1));
    }

    this(size_t n) @safe
    {
        roots = new Z[n / 2];
        foreach (k; 0 .. n / 2)
        {
            if (k <= n / 4)
                roots[k] = phase!T(k, n);
            else
            {
                const z = roots[n / 2 - k];
                roots[k] = Z(-z.re, z.im);
            }
        }
    }

    void execute(bool inverse)(scope const(Z)[] input, scope Z[] output)
        const @safe pure nothrow @nogc
    {
        if (input.ptr !is output.ptr) output[] = input[];
        static if (inverse) reorder(output);
        unordered!inverse(output);
        static if (!inverse) reorder(output);
    }

    private static void reorder(scope Z[] buffer) @safe pure nothrow @nogc
    {
        import core.bitop : bsf;
        size_t j;
        foreach (i; 1 .. buffer.length)
        {
            // Incrementing i flips its low 1 + ctz(i) bits. Flip the
            // corresponding high bits of the reversed index in one step.
            j ^= buffer.length - (buffer.length >> (1 + bsf(i)));
            if (i < j)
            {
                const temp = buffer[i];
                buffer[i] = buffer[j];
                buffer[j] = temp;
            }
        }
    }

    // Radix-2 decimation in frequency leaves the spectrum in bit-reversed
    // order. The inverse consumes that order directly. The inverse wrapper divides
    // the result by the transform length.
    void unordered(bool inverse)(scope Z[] buffer) const @safe pure nothrow @nogc
    {
        const n = buffer.length;
        if (n == 2)
        {
            const a = buffer[0], b = buffer[1];
            buffer[0] = a + b;
            buffer[1] = a - b;
            return;
        }
        for (size_t step = 1; step < n; step *= 2)
        {
            const half = inverse ? step : n / (2 * step);
            // Fuse the two innermost stages. Their only nontrivial
            // rotation is a quarter turn, so no table load is needed.
            if (half == 1) continue;
            if (half == 2)
            {
                for (size_t i = 0; i < n; i += 4)
                {
                    const a = buffer[i], b = buffer[i+1];
                    const c = buffer[i+2], d = buffer[i+3];
                    static if (inverse)
                    {
                        const diff = c - d;
                        const turn = Z(-diff.im, diff.re);
                        buffer[i] = (a + b) + (c + d);
                        buffer[i+1] = (a - b) + turn;
                        buffer[i+2] = (a + b) - (c + d);
                        buffer[i+3] = (a - b) - turn;
                    }
                    else
                    {
                        const diff = b - d;
                        const turn = Z(diff.im, -diff.re);
                        buffer[i] = (a + c) + (b + d);
                        buffer[i+1] = (a + c) - (b + d);
                        buffer[i+2] = (a - c) + turn;
                        buffer[i+3] = (a - c) - turn;
                    }
                }
                continue;
            }
            const stride = n / (2 * half);
            for (size_t base = 0; base < n; base += 2 * half)
                foreach (j; 0 .. half)
                {
                    const a = buffer[base + j];
                    const b = buffer[base + j + half];
                    const root = roots[j * stride];
                    static if (inverse)
                    {
                        const t = b * conj(root);
                        buffer[base + j] = a + t;
                        buffer[base + j + half] = a - t;
                    }
                    else
                    {
                        buffer[base + j] = a + b;
                        buffer[base + j + half] = (a - b) * root;
                    }
                }
        }
    }
}

/++
Fixed-length complex transforms in natural order. Native copies share a
read-only root table. Execution borrows contiguous slices only for the call.
Params:
    T = float or double.
    Backend = Concrete kernel type, defaulting to native radix two.
+/
struct ComplexPlan(T, Backend = Radix2!T)
    if (scalar!T)
{
    private alias Z = Complex!T;
    private Backend kernel;
    private size_t n;
    @disable this();

    /// True if the backend accepts a single mutable buffer.
    enum inPlace = Backend.inPlace;
    /// True if a matched pair of permutation-free operations is available.
    enum hasUnordered = __traits(hasMember, Backend, "unordered");

    /++ Params:
            length = Proposed number of complex values.
        Returns: Whether the size is representable and supported, ignoring available memory.
    +/
    static bool supports(size_t length) @safe pure nothrow @nogc
    {
        return length > 0 && length <= size_t.max / Z.sizeof && Backend.supports(length);
    }

    /++ Params:
            length = Number of complex samples, a positive power of two for native plans.
        Returns: A plan for exactly length samples. Native setup allocates length/2 roots.
        Throws: Exception for unsupported lengths or backend initialization failure.
    +/
    this(size_t length)
    {
        enforce(supports(length), "Unsupported complex FFT length");
        n = length;
        kernel = Backend(n);
    }

    /// Returns: Number of samples and bins.
    @property size_t length() const @safe pure nothrow @nogc { return n; }

    private void normalize(scope Z[] x) const @safe pure nothrow @nogc
    {
        const scale = T(1) / cast(T) n;
        foreach (ref z; x) z *= scale;
    }

    /++ Params:
            input = Exactly n samples in natural order, preserved.
            output = Disjoint n-element destination for the unscaled negative-exponent DFT.
        Returns: No value. The caller retains both slices.
    +/
    auto forward(scope const(Z)[] input, scope Z[] output) const
    in (n && input.length == n && output.length == n)
    in (disjoint(input, output))
    {
        kernel.execute!false(input, output);
    }

    static if (inPlace)
    {
        /++ Params:
                buffer = Exactly n values overwritten by the unscaled negative-exponent DFT in natural order.
            Returns: No value. The caller retains the buffer.
        +/
        auto forward(scope Z[] buffer) const
        in (n && buffer.length == n)
        {
            kernel.execute!false(buffer, buffer);
        }

        ///
        @safe unittest
        {
            auto plan = FftPlan(4);
            Sample[4] x;
            x[] = Sample(0, 0);
            x[0] = Sample(1, 0);
            plan.forward(x[]);
            foreach (z; x) assert(z == Sample(1, 0));
        }
    }

    /++ Params:
            input = Exactly n bins in natural order, preserved.
            output = Disjoint n-element destination for the positive-exponent inverse divided by n.
        Returns: No value. The caller retains both slices.
    +/
    auto inverse(scope const(Z)[] input, scope Z[] output) const
    in (n && input.length == n && output.length == n)
    in (disjoint(input, output))
    {
        kernel.execute!true(input, output);
        normalize(output);
    }

    static if (inPlace)
    {
        /++ Params:
                buffer = Exactly n values overwritten by the positive-exponent inverse divided by n in natural order.
            Returns: No value. The caller retains the buffer.
        +/
        auto inverse(scope Z[] buffer) const
        in (n && buffer.length == n)
        {
            kernel.execute!true(buffer, buffer);
            normalize(buffer);
        }

        ///
        @safe unittest
        {
            auto plan = FftPlan(4);
            Sample[4] x;
            x[] = Sample(1, 0);
            plan.inverse(x[]);
            assert(x[0] == Sample(1, 0));
            foreach (z; x[1 .. $]) assert(z == Sample(0, 0));
        }
    }

    static if (hasUnordered)
    {
        /++ Params:
                buffer = n samples replaced by the unscaled DFT in plan-specific order.
                    Only combine corresponding bins from the same plan.
            Returns: No value. Use inverseUnordered for reconstruction.
        +/
        auto forwardUnordered(scope Z[] buffer) const
        in (n && buffer.length == n)
        {
            kernel.unordered!false(buffer);
        }

        /++ Params:
                buffer = n bins in forwardUnordered order, replaced by natural-order
                    time samples scaled by 1/n after the inverse sum.
            Returns: No value.
        +/
        auto inverseUnordered(scope Z[] buffer) const
        in (n && buffer.length == n)
        {
            kernel.unordered!true(buffer);
            normalize(buffer);
        }
    }
}

private bool disjoint(T)(scope const(T)[] a, scope const(T)[] b) @safe pure nothrow @nogc
{
    import std.array : overlap;
    return !overlap(a, b).length;
}

/++
Packed real transforms with a nonnegative half spectrum. Copies share
read-only tables. All slices in one call must have disjoint storage.
Params:
    T = float or double.
+/
struct RealPlan(T)
    if (scalar!T)
{
    private alias Z = Complex!T;
    private ComplexPlan!T packed;
    private Z[] factors;
    private size_t n;
    @disable this();

    /++ Params:
            length = Positive power of two, including one.
        Returns: A reusable plan with a half-length FFT and recombination factors.
        Throws: Exception if the length is unsupported.
    +/
    this(size_t length) @safe
    {
        enforce(ComplexPlan!T.supports(length), "Unsupported real FFT length");
        n = length;
        packed = ComplexPlan!T(n == 1 ? 1 : n / 2);
        factors = new Z[n / 4];
        foreach (i, ref factor; factors)
        {
            const w = phase!T(i + 1, n);
            factor = Z(w.im, -w.re); // -i exp(-2 pi i k/n)
        }
    }

    /// Returns: Number of time samples.
    @property size_t length() const @safe pure nothrow @nogc { return n; }

    /// Returns: Number of nonnegative frequency bins, floor(n/2) + 1.
    @property size_t bins() const @safe pure nothrow @nogc { return n / 2 + 1; }

    /// Returns: Minimum inverse scratch length in complex elements. Forward needs none.
    @property size_t scratchLength() const @safe pure nothrow @nogc { return n / 2; }

    // Pair k and m-k, m = n/2. The packed spectrum is E + i O for
    // even and odd subsequences. Its reflected conjugate is E - i O.
    // Recover E and the weighted odd term together before either write.
    private void split(bool inverse)(scope const(Z)[] src, scope Z[] dst)
        const @safe pure nothrow @nogc
    {
        const m = n / 2;
        foreach (i, f; factors)
        {
            const k = i + 1;
            const a = src[k], b = conj(src[m - k]);
            const even = (a + b) * T(0.5);
            const odd = ((a - b) * T(0.5)) * (inverse ? conj(f) : f);
            dst[k] = even + odd;
            if (k != m - k) dst[m - k] = conj(even - odd);
        }
    }

    /++ Params:
            input = Exactly n real samples, preserved.
            spectrum = Exactly bins complex outputs, DC first, unscaled negative
                exponent. DC and the even-length Nyquist bin have zero imaginary part.
        Returns: No value. No additional scratch is needed.
    +/
    void forward(scope const(T)[] input, scope Z[] spectrum) const @safe pure nothrow @nogc
    in (n && input.length == n && spectrum.length == bins)
    {
        if (n == 1)
        {
            spectrum[0] = Z(input[0], 0);
            return;
        }
        auto pairs = spectrum[0 .. n / 2];
        foreach (i, ref z; pairs) z = Z(input[2*i], input[2*i+1]);
        packed.forward(pairs);
        const dc = pairs[0];
        split!false(pairs, pairs);
        spectrum[0] = Z(dc.re + dc.im, 0);
        spectrum[$-1] = Z(dc.re - dc.im, 0);
    }

    ///
    @safe unittest
    {
        double[4] x = [1, -1, 1, -1];
        Sample[3] y;
        RealPlan!double(4).forward(x[], y[]);
        assert(y[2] == Sample(4, 0));
    }

    /++ Params:
            spectrum = Exactly bins nonnegative frequencies, preserved. Imaginary
                parts at DC and Nyquist are ignored.
            output = Exactly n real samples reconstructed with 1/n normalization.
            scratch = At least scratchLength complex values. The used prefix is overwritten.
        Returns: No value. All buffers remain caller-owned.
    +/
    void inverse(scope const(Z)[] spectrum, scope T[] output, scope Z[] scratch)
        const @safe pure nothrow @nogc
    in (n && spectrum.length == bins && output.length == n && scratch.length >= scratchLength)
    in (disjoint(spectrum, scratch))
    {
        if (n == 1)
        {
            output[0] = spectrum[0].re;
            return;
        }
        auto pairs = scratch[0 .. scratchLength];
        const a = spectrum[0].re, b = spectrum[$-1].re;
        pairs[0] = Z((a + b) * T(0.5), (a - b) * T(0.5));
        split!true(spectrum, pairs);
        packed.inverse(pairs);
        foreach (i, z; pairs)
        {
            output[2*i] = z.re;
            output[2*i+1] = z.im;
        }
    }

    ///
    @safe unittest
    {
        Sample[2] y = [Sample(4, 0), Sample(2, 0)];
        Sample[1] scratch;
        double[2] x;
        RealPlan!double(2).inverse(y[], x[], scratch[]);
        assert(x[] == [3.0, 1.0]);
    }
}

/++ Params:
        T = float or double.
        input = Positive power-of-two slice of complex samples. Preserved.
    Returns: A new Complex!T array of n unscaled bins, DC first.
    Throws: Exception for unsupported sizes.
+/
Complex!T[] fft(T)(scope const(Complex!T)[] input) @safe
    if (scalar!T)
{
    auto plan = ComplexPlan!T(input.length);
    auto result = new Complex!T[plan.length];
    plan.forward(input, result);
    return result;
}

/++ Params:
        T = float or double.
        input = Positive power-of-two slice of natural-order complex bins. Preserved.
    Returns: A new Complex!T array of n samples after normalized inversion.
    Throws: Exception for unsupported sizes.
+/
Complex!T[] inverseFft(T)(scope const(Complex!T)[] input) @safe
    if (scalar!T)
{
    auto plan = ComplexPlan!T(input.length);
    auto result = new Complex!T[plan.length];
    plan.inverse(input, result);
    return result;
}

/++ Params:
        T = float or double.
        input = Positive power-of-two slice of real samples. Preserved.
    Returns: A new Complex!T array of floor(n/2)+1 unscaled bins, DC first.
    Throws: Exception for unsupported sizes.
+/
Complex!T[] rfft(T)(scope const(T)[] input) @safe
    if (scalar!T)
{
    auto plan = RealPlan!T(input.length);
    auto result = new Complex!T[plan.bins];
    plan.forward(input, result);
    return result;
}

/++ Params:
        T = float or double.
        input = Exactly floor(n/2)+1 nonnegative bins. Imaginary DC and Nyquist are ignored. Preserved.
        n = Original positive power-of-two sample count.
    Returns: A new T array of n samples after normalized inversion.
    Throws: Exception for unsupported sizes or inconsistent bin count.
+/
T[] irfft(T)(scope const(Complex!T)[] input, size_t n) @safe
    if (scalar!T)
{
    enforce(input.length == n / 2 + 1, "Incorrect half-spectrum length");
    auto plan = RealPlan!T(n);
    auto result = new T[plan.length];
    plan.inverse(input, result, new Complex!T[plan.scratchLength]);
    return result;
}

///
@safe unittest
{
    float[4] x = [1, 2, 3, 4];
    assert(irfft(rfft(x[]), x.length) == x[]);
}

@safe unittest
{
    import std.exception : assertThrown;
    import std.math : abs, cos, PI, sin;

    assertThrown(FftPlan(0));
    assertThrown(FftPlan(6));
    foreach (n; [1, 2, 4, 8, 32, 64])
    {
        auto plan = FftPlan(n);
        auto x = new Sample[n];
        foreach (i, ref z; x) z = Sample(i % 5 - 2.0, i % 7 - 3.0);
        auto original = x.dup;
        plan.forward(x);
        foreach (k, actual; x)
        {
            auto expected = Sample(0, 0);
            foreach (j, z; original)
            {
                const angle = -2.0 * cast(double)PI * j * k / n;
                expected += z * Sample(cos(angle), sin(angle));
            }
            assert(abs(actual.re - expected.re) < 1e-10);
            assert(abs(actual.im - expected.im) < 1e-10);
        }
        plan.inverse(x);
        foreach (i, z; x)
        {
            assert(abs(z.re - original[i].re) < 1e-12);
            assert(abs(z.im - original[i].im) < 1e-12);
        }
    }
}

@safe unittest
{
    import std.math : abs;
    // Unit impulse shifted by one sample, as in dlang/phobos#11190.
    Sample[8] x;
    x[] = Sample(0, 0);
    x[1] = Sample(1, 0);
    FftPlan(8).forward(x[]);
    foreach (z; x) assert(abs(z.re * z.re + z.im * z.im - 1) < 1e-14);
}
