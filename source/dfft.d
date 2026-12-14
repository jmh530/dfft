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
    if (2 * k == n) return Complex!T(-1, 0);
    if (4 * k == n) return Complex!T(0, -1);
    if (4 * k > n)
    {
        // Reflect the second quadrant without rounding an odd half period.
        const angle = cast(double) PI * (n - 2*k) / n;
        return Complex!T(cast(T) -cos(angle), cast(T) -sin(angle));
    }
    const angle = 2 * cast(double) PI * k / n;
    return Complex!T(cast(T) cos(angle), cast(T) -sin(angle));
}

private struct Radix2(T)
{
    alias Z = Complex!T;
    private const(Z)[] roots;
    enum inPlace = true;

    static bool supports(size_t n) @safe pure nothrow @nogc
    {
        return n && !(n & (n - 1));
    }

    this(size_t n) @safe
    {
        auto data = new Z[n / 2];
        initialize(n, data);
        roots = data;
    }

    static void initialize(size_t n, scope Z[] roots) @safe pure nothrow @nogc
    {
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
        if (buffer.length >= 64)
        {
            // Split the index into three high bits, a middle field and
            // three low bits. Reversal exchanges the outer fields and
            // reverses each field. Visit eight adjacent values per row.
            static immutable ubyte[8] rev = [0, 4, 2, 6, 1, 5, 3, 7];
            const stride = buffer.length / 8;
            size_t reversed;
            foreach (i; 0 .. stride / 8)
            {
                if (i) reversed ^= stride - (stride >> (1 + bsf(i)));
                const row = i * 8;
                // Each pair of blocks needs one transpose. Within a
                // self-paired block, exchange only the upper triangle.
                if (row > reversed) continue;
                foreach (a; 0 .. 8)
                    static foreach (b; 0 .. 8)
                    {
                        if (row != reversed || a < b)
                        {
                            const p = rev[a] * stride + row + b;
                            const q = rev[b] * stride + reversed + a;
                            const temp = buffer[p];
                            buffer[p] = buffer[q];
                            buffer[q] = temp;
                        }
                    }
            }
            return;
        }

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

    // Check every destination independently, including self-paired blocks
    // and both odd and even numbers of middle bits.
    @safe unittest
    {
        auto storage = new Z[32768];
        for (size_t n = 1; n <= storage.length; n *= 2)
        {
            auto x = storage[0 .. n];
            foreach (i, ref z; x) z = Z(T(i), -T(i));
            reorder(x);
            foreach (i, z; x)
            {
                size_t expected;
                for (size_t bit = 1; bit < n; bit *= 2)
                    expected = 2 * expected + ((i & bit) != 0);
                assert(z == Z(T(expected), -T(expected)));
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
        if (n < 4) return;

        // Leave an unpaired eight-point stage for odd log2 lengths.
        import core.bitop : bsf;
        const odd = bsf(n) & 1;
        static if (inverse)
        {
            lastFour!inverse(buffer);
            if (odd) stageEight!inverse(buffer);
        }

        for (size_t span = inverse ? (odd ? 32 : 16) : n;
            span >= 16 && span <= n; span = inverse ? span * 4 : span / 4)
        {
            const quarter = span / 4;
            const stride = n / span;
            for (size_t base = 0; base < n; base += span)
                foreach (j; 0 .. quarter)
                {
                    const i = base + j;
                    const a = buffer[i], b = buffer[i + quarter];
                    const c = buffer[i + 2*quarter], d = buffer[i + 3*quarter];
                    const w = roots[j * stride], v = roots[2 * j * stride];
                    // The second odd branch uses the same root with a
                    // quarter turn. Store residues 0, 2, 1, 3 for bit reversal.
                    static if (inverse)
                    {
                        const bv = b * conj(v), dv = d * conj(v);
                        const p = (c + dv) * conj(w);
                        const q = (c - dv) * conj(w);
                        const turn = Z(-q.im, q.re);
                        buffer[i] = (a + bv) + p;
                        buffer[i + quarter] = (a - bv) + turn;
                        buffer[i + 2*quarter] = (a + bv) - p;
                        buffer[i + 3*quarter] = (a - bv) - turn;
                    }
                    else
                    {
                        const p = a - c, q = b - d;
                        const turn = Z(q.im, -q.re);
                        buffer[i] = (a + c) + (b + d);
                        buffer[i + quarter] = ((a + c) - (b + d)) * v;
                        buffer[i + 2*quarter] = (p + turn) * w;
                        buffer[i + 3*quarter] = ((p - turn) * w) * v;
                    }
                }
        }
        static if (!inverse)
        {
            if (odd) stageEight!inverse(buffer);
            lastFour!inverse(buffer);
        }
    }

    private static void lastFour(bool inverse)(scope Z[] buffer) @safe pure nothrow @nogc
    {
        const n = buffer.length;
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
    }

    private void stageEight(bool inverse)(scope Z[] buffer) const @safe pure nothrow @nogc
    {
        const n = buffer.length;
        enum half = 4;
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

    static if (is(Backend == Radix2!T))
    {
        /++ Params:
                length = Proposed power-of-two sample count.
            Returns: Native complex storage layout, or a zero-length layout
                if unsupported. No storage is allocated.
        +/
        static ComplexLayout!T requirements(size_t length) @safe pure nothrow @nogc
        {
            return supports(length) ? ComplexLayout!T(length, 0) : ComplexLayout!T.init;
        }
    }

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

private bool disjoint(T, U)(scope const(T)[] a, scope const(U)[] b) @safe pure nothrow @nogc
{
    import std.array : overlap;
    if (!a.length || !b.length) return true;
    static if (is(T == U))
        return !overlap(a, b).length;
    else
    {
        // CTFE disallows reinterpreting a real array as complex or vice versa.
        if (__ctfe) return true;
        return !overlap(cast(const(ubyte)[]) a, cast(const(ubyte)[]) b).length;
    }
}

// Both packed plans use the same recombination for n = 2m.
// When m is odd each interior bin has a distinct partner.
private struct RealPacking(T)
{
    private alias Z = Complex!T;
    private const(Z)[] factors;

    this(size_t n) @safe
    {
        auto data = new Z[n / 4];
        initialize(n, data);
        factors = data;
    }

    static void initialize(size_t n, scope Z[] factors) @safe pure nothrow @nogc
    {
        foreach (i, ref factor; factors)
        {
            const w = phase!T(i + 1, n);
            factor = Z(w.im, -w.re); // -i exp(-2 pi i k/n)
        }
    }

    // Return the half-sum and half-difference. Only halve first near
    // overflow, since halving two equal least subnormals loses both.
    private static Z halves(T a, T b) @safe pure nothrow @nogc
    {
        import std.math : abs;
        if (abs(a) > T.max / 2 || abs(b) > T.max / 2)
        {
            a *= T(0.5);
            b *= T(0.5);
            return Z(a + b, a - b);
        }
        return Z((a + b) * T(0.5), (a - b) * T(0.5));
    }

    // Pair k and m-k, m = n/2. The packed spectrum is E + i O for
    // even and odd subsequences. Its reflected conjugate is E - i O.
    // Recover E and the weighted odd term together before either write.
    private void split(bool inverse)(scope const(Z)[] src, scope Z[] dst)
        const @safe pure nothrow @nogc
    {
        const m = dst.length;
        foreach (i, f; factors)
        {
            const k = i + 1;
            const a = src[k], b = conj(src[m - k]);
            const x = halves(a.re, b.re), y = halves(a.im, b.im);
            const even = Z(x.re, y.re);
            const odd = Z(x.im, y.im) * (inverse ? conj(f) : f);
            dst[k] = even + odd;
            if (k != m - k) dst[m - k] = conj(even - odd);
        }
    }

    void finish(scope Z[] spectrum) const @safe pure nothrow @nogc
    {
        auto pairs = spectrum[0 .. $-1];
        const dc = pairs[0];
        split!false(pairs, pairs);
        spectrum[0] = Z(dc.re + dc.im, 0);
        spectrum[$-1] = Z(dc.re - dc.im, 0);
    }

    void prepare(scope const(Z)[] spectrum, scope Z[] pairs)
        const @safe pure nothrow @nogc
    {
        const a = spectrum[0].re, b = spectrum[$-1].re;
        pairs[0] = halves(a, b);
        split!true(spectrum, pairs);
    }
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
    private RealPacking!T packing;
    private size_t n;
    @disable this();

    /++ Params:
            length = Proposed power-of-two real sample count.
        Returns: Real storage layout, or a zero-length layout if unsupported.
            No storage is allocated.
    +/
    static RealLayout!T requirements(size_t length) @safe pure nothrow @nogc
    {
        if (!supports(length)) return RealLayout!T.init;
        return GeneralRealPlan!T.requirements(length);
    }

    /++ Params:
            length = Proposed number of real samples.
        Returns: True for representable positive powers of two, including one.
            This does not check available memory.
    +/
    static bool supports(size_t length) @safe pure nothrow @nogc
    {
        return ComplexPlan!T.supports(length);
    }

    ///
    @safe pure nothrow @nogc unittest
    {
        static assert(RealPlan!double.supports(1));
        static assert(RealPlan!double.supports(1024));
        static assert(!RealPlan!double.supports(12));
    }

    /++ Params:
            length = Positive power of two, including one.
        Returns: A reusable plan with a half-length FFT and recombination factors.
        Throws: Exception if the length is unsupported.
    +/
    this(size_t length) @safe
    {
        enforce(supports(length), "Unsupported real FFT length");
        n = length;
        packed = ComplexPlan!T(n == 1 ? 1 : n / 2);
        packing = RealPacking!T(n);
    }

    /// Returns: Number of time samples.
    @property size_t length() const @safe pure nothrow @nogc { return n; }

    /// Returns: Number of nonnegative frequency bins, floor(n/2) + 1.
    @property size_t bins() const @safe pure nothrow @nogc { return n / 2 + 1; }

    /// Returns: Minimum inverse scratch length in complex elements. Forward needs none.
    @property size_t scratchLength() const @safe pure nothrow @nogc { return n / 2; }

    /++ Params:
            input = Exactly n real samples, preserved.
            spectrum = Exactly bins complex outputs, DC first, unscaled negative
                exponent. DC and the even-length Nyquist bin have zero imaginary part.
        Returns: No value. No additional scratch is needed.
    +/
    void forward(scope const(T)[] input, scope Z[] spectrum) const @safe pure nothrow @nogc
    in (n && input.length == n && spectrum.length == bins)
    in (disjoint(input, spectrum))
    {
        if (n == 1)
        {
            spectrum[0] = Z(input[0], 0);
            return;
        }
        auto pairs = spectrum[0 .. n / 2];
        foreach (i, ref z; pairs) z = Z(input[2*i], input[2*i+1]);
        packed.forward(pairs);
        packing.finish(spectrum);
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
    in (disjoint(output, spectrum) && disjoint(output, scratch))
    {
        if (n == 1)
        {
            output[0] = spectrum[0].re;
            return;
        }
        auto pairs = scratch[0 .. scratchLength];
        packing.prepare(spectrum, pairs);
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

/++
Storage for a native complex FFT, obtained from ComplexPlan.requirements
or GeneralPlan.requirements. Counts are in Complex!T elements. A layout
stores only sizes. Initialize tables once and pass them unchanged to each
execution. All slices in a call must be disjoint. No call retains a slice.
Params:
    T = float or double.
+/
struct ComplexLayout(T)
    if (scalar!T)
{
    private alias Z = Complex!T;
    private size_t n, work;

    // Prevent positional aggregate construction with inconsistent sizes.
    private this(size_t length, size_t scratch) @safe pure nothrow @nogc
    {
        n = length;
        work = scratch;
    }

    /// Returns: Sample count, or zero for an unsupported request.
    @property size_t length() const @safe pure nothrow @nogc { return n; }

    /// Returns: Full complex spectrum length, equal to length. GeneralPlan.bins
    /// counts only the nonnegative bins used by its real operations.
    @property size_t bins() const @safe pure nothrow @nogc { return n; }

    /// Returns: Persistent complex elements, excluding the input and scratch.
    @property size_t tableLength() const @safe pure nothrow @nogc
    {
        if (!work) return n / 2;
        return work == n ? n : n + work + work/2;
    }

    /// Returns: Minimum forward scratch in complex elements.
    @property size_t forwardScratchLength() const @safe pure nothrow @nogc { return work; }

    /// Returns: Minimum scratch in complex elements for either direction.
    @property size_t scratchLength() const @safe pure nothrow @nogc { return work; }

    /// Returns: Scratch for the full-length real operations on GeneralPlan.
    @property size_t realScratchLength() const @safe pure nothrow @nogc { return n + work; }

    /++ Params:
            tables = At least tableLength writable elements for a supported length.
                The prefix is overwritten without reading its initial contents.
        Returns: No value. Keep the initialized prefix unchanged until the last use.
    +/
    void initialize(scope Z[] tables) const @safe pure nothrow @nogc
    in (n && tables.length >= tableLength)
    {
        scope view = GeneralPlan!T(this, tables);
        view.initialize(tables[0 .. tableLength]);
    }

    /++ Params:
            tables = At least tableLength elements initialized by this layout.
            buffer = Exactly length samples overwritten by unscaled bins, DC first.
            scratch = At least scratchLength elements, omitted for powers of two.
        Returns: No value. The caller retains all storage.
    +/
    void forward(scope const(Z)[] tables, scope Z[] buffer, scope Z[] scratch = null)
        const @safe pure nothrow @nogc
    in (n && tables.length >= tableLength)
    in (disjoint(tables, buffer) && disjoint(tables, scratch))
    {
        scope view = GeneralPlan!T(this, tables);
        view.forward(buffer, scratch);
    }

    /++ Params:
            tables = At least tableLength elements initialized by this layout.
            buffer = Exactly length natural-order bins overwritten by normalized samples.
            scratch = At least scratchLength elements, omitted for powers of two.
        Returns: No value. The caller retains all storage.
    +/
    void inverse(scope const(Z)[] tables, scope Z[] buffer, scope Z[] scratch = null)
        const @safe pure nothrow @nogc
    in (n && tables.length >= tableLength)
    in (disjoint(tables, buffer) && disjoint(tables, scratch))
    {
        scope view = GeneralPlan!T(this, tables);
        view.inverse(buffer, scratch);
    }
}

///
@safe pure nothrow @nogc unittest
{
    enum layout = GeneralPlan!double.requirements(7);
    Sample[layout.tableLength] tables;
    Sample[layout.scratchLength] scratch;
    Sample[7] x;
    x[] = Sample(1, 0);
    layout.initialize(tables[]);
    layout.forward(tables[], x[], scratch[]);
    assert(x[0] == Sample(7, 0));
}

/++
Storage for a native real FFT, obtained from RealPlan.requirements or
GeneralRealPlan.requirements. A layout stores only sizes. Each operation
borrows disjoint slices for the duration of the call. Tables, scratch and
bins count Complex!T elements, while length counts real samples.
Params:
    T = float or double.
+/
struct RealLayout(T)
    if (scalar!T)
{
    private alias Z = Complex!T;
    private size_t n;
    private ComplexLayout!T inner;

    private this(size_t length, ComplexLayout!T transform) @safe pure nothrow @nogc
    {
        n = length;
        inner = transform;
    }

    /// Returns: Real sample count, or zero for an unsupported request.
    @property size_t length() const @safe pure nothrow @nogc { return n; }

    /// Returns: Number of nonnegative bins, zero for an unsupported request.
    @property size_t bins() const @safe pure nothrow @nogc { return n ? n/2 + 1 : 0; }

    /// Returns: Persistent complex elements including even-length packing factors.
    @property size_t tableLength() const @safe pure nothrow @nogc
    {
        return inner.tableLength + (n % 2 ? 0 : n/4);
    }

    /// Returns: Minimum forward scratch in complex elements.
    @property size_t forwardScratchLength() const @safe pure nothrow @nogc
    {
        return n == 1 ? 0 : n % 2 ? inner.realScratchLength : inner.scratchLength;
    }

    /// Returns: Minimum inverse scratch in complex elements, sufficient for both directions.
    @property size_t scratchLength() const @safe pure nothrow @nogc
    {
        return n == 1 ? 0 : inner.realScratchLength;
    }

    /++ Params:
            tables = At least tableLength writable elements for a supported length.
                The prefix is overwritten without reading its initial contents.
        Returns: No value. Keep the initialized prefix unchanged until the last use.
    +/
    void initialize(scope Z[] tables) const @safe pure nothrow @nogc
    in (n && tables.length >= tableLength)
    {
        inner.initialize(tables[0 .. inner.tableLength]);
        if (n % 2 == 0)
            RealPacking!T.initialize(n, tables[inner.tableLength .. tableLength]);
    }

    /++ Params:
            tables = At least tableLength elements initialized by this layout.
            input = Exactly length real samples, preserved.
            spectrum = Exactly bins unscaled outputs starting with DC.
            scratch = At least forwardScratchLength elements, optional when zero.
        Returns: No value. The last bin can be complex for odd lengths.
    +/
    void forward(scope const(Z)[] tables, scope const(T)[] input,
        scope Z[] spectrum, scope Z[] scratch = null) const @safe pure nothrow @nogc
    in (n && tables.length >= tableLength)
    in (disjoint(tables, spectrum) && disjoint(tables, scratch))
    in (disjoint(tables, input))
    {
        scope view = GeneralRealPlan!T(this, tables);
        view.forward(input, spectrum, scratch);
    }

    /++ Params:
            tables = At least tableLength elements initialized by this layout.
            spectrum = Exactly bins inputs, preserved. Imaginary DC and even-length
                Nyquist components are ignored.
            output = Exactly length normalized real samples.
            scratch = At least scratchLength complex elements, optional when zero.
        Returns: No value. The caller retains all storage.
    +/
    void inverse(scope const(Z)[] tables, scope const(Z)[] spectrum,
        scope T[] output, scope Z[] scratch = null) const @safe pure nothrow @nogc
    in (n && tables.length >= tableLength)
    in (disjoint(tables, spectrum) && disjoint(tables, scratch))
    in (disjoint(tables, output))
    {
        scope view = GeneralRealPlan!T(this, tables);
        view.inverse(spectrum, output, scratch);
    }
}

///
@safe pure nothrow @nogc unittest
{
    enum layout = RealPlan!double.requirements(4);
    Sample[layout.tableLength] tables;
    Sample[layout.scratchLength] scratch;
    Sample[layout.bins] bins;
    double[4] x = [1, 2, 3, 4];
    layout.initialize(tables[]);
    layout.forward(tables[], x[], bins[]);
    layout.inverse(tables[], bins[], x[], scratch[]);
    assert(x[] == [1.0, 2, 3, 4]);
}

/++
Reusable native plan for any positive length that fits the required arrays.
Copies share read-only tables. Each execution borrows disjoint caller buffers.
Params:
    T = float or double.
+/
struct GeneralPlan(T)
    if (scalar!T)
{
    private alias Z = Complex!T;
    private size_t n;
    private Radix2!T radix;
    private const(Z)[] roots; // Mixed-radix roots or Bluestein chirp.
    private const(Z)[] kernel; // Pretransformed convolution kernel.
    private const(Z)[] turns; // Outer stage for a convolution of length 3 * 2^k.
    @disable this();

    private static bool smooth(size_t length) @safe pure nothrow @nogc
    {
        static foreach (p; [2, 3, 5, 7])
            while (length % p == 0) length /= p;
        return length == 1;
    }

    // The two extreme offsets ±(n-1) need the same chirp value, so
    // they may share a slot. No other offsets collide at length 2n-2.
    private static size_t padding(size_t length) @safe pure nothrow @nogc
    {
        const required = 2 * (length - 1);
        size_t m = 1;
        while (m < required) m *= 2;
        if (required <= 3 * (m / 4)) m = 3 * (m / 4);
        return m;
    }

    /++ Params:
            length = Proposed complex sample count, including one.
        Returns: Allocation-free layout in complex elements. A zero length
            means the size or a required array is unrepresentable.
    +/
    static ComplexLayout!T requirements(size_t length) @safe pure nothrow @nogc
    {
        enum limit = size_t.max / Z.sizeof;
        if (!length || length > limit) return ComplexLayout!T.init;
        if (Radix2!T.supports(length)) return ComplexLayout!T(length, 0);
        if (smooth(length))
            return length <= limit / 2 ? ComplexLayout!T(length, length) : ComplexLayout!T.init;
        const m = padding(length);
        // A single table holds the chirp, kernel and all convolution roots.
        if (m + m/2 > limit - length) return ComplexLayout!T.init;
        return ComplexLayout!T(length, m);
    }

    /++ Params:
            length = Proposed number of time samples.
        Returns: Whether plan and scratch array lengths are representable,
            without checking available memory.
    +/
    static bool supports(size_t length) @safe pure nothrow @nogc
    {
        return requirements(length).length != 0;
    }

    /++ Params:
            length = Positive number of samples, including one.
        Returns: A fixed-length native plan with GC-owned tables.
        Throws: Exception for zero or an unrepresentable length.
    +/
    this(size_t length) @safe
    {
        const layout = requirements(length);
        enforce(layout.length, "Unsupported general FFT length");
        auto data = new Z[layout.tableLength];
        layout.initialize(data);
        this(layout, data);
    }

    // Only the owning constructor and the scoped layout operations can
    // create a view. A borrowed view never leaves this module.
    private this(ComplexLayout!T layout, return scope const(Z)[] data)
        @safe pure nothrow @nogc
    {
        n = layout.length;
        const m = layout.scratchLength;
        if (!m) radix.roots = data[0 .. n/2];
        else
        {
            roots = data[0 .. n];
            if (m == n) return;
            kernel = data[n .. n+m];
            const count = m % 3 == 0 ? m/3 : 0;
            turns = data[n+m .. n+m+count];
            radix.roots = data[n+m+count .. layout.tableLength];
        }
    }

    private void initialize(scope Z[] data) const @safe pure nothrow @nogc
    {
        if (!roots.length) return Radix2!T.initialize(n, data);
        auto chirp = data[0 .. n];
        if (!kernel.length)
        {
            foreach (i, ref z; chirp)
                z = i <= n / 2 ? phase!T(i, n) : conj(chirp[n-i]);
            return;
        }

        const m = kernel.length;
        foreach (i, ref w; data[n+m .. n+m+turns.length]) w = phase!T(i, m);
        Radix2!T.initialize(2 * radix.roots.length, data[n+m+turns.length .. $]);
        auto filter = data[n .. n+m];
        filter[] = Z(0, 0);
        // 2jk = j² + k² - (j-k)² turns the DFT into a convolution.
        // Accumulate i² mod 2n by odd differences, avoiding i*i overflow
        // and the loss of low phase bits in trigonometric reduction.
        size_t square;
        foreach (i, ref z; chirp)
        {
            z = square <= n ? phase!T(square, 2*n) : conj(phase!T(2*n-square, 2*n));
            filter[i] = conj(z);
            if (i) filter[m-i] = filter[i];
            square += 2*i + 1;
            if (square >= 2*n) square -= 2*n;
        }
        convolutionFft!false(filter);
        // Fold the convolution's normalization into the
        // cached filter. Delaying it until after the inverse can overflow
        // even for an isolated impulse with representable output bins.
        const scale = T(1) / cast(T)m;
        foreach (ref z; filter) z *= scale;
    }

    // A radix-three DIF stage puts bins 3k, 3k+1 and 3k+2 into
    // separate blocks. The inverse DIT consumes the same permutation.
    private void convolutionFft(bool inverse)(scope Z[] x) const @safe pure nothrow @nogc
    {
        const p = turns.length;
        if (!p) return radix.unordered!inverse(x);
        static if (inverse)
            foreach (j; 0 .. 3) radix.unordered!true(x[j*p .. (j+1)*p]);

        import std.math : sqrt;
        enum sine = cast(T)(sqrt(3.0) / 2);
        foreach (i, w; turns)
        {
            const a = x[i];
            auto b = x[i+p], c = x[i+2*p];
            const w2 = w * w;
            static if (inverse)
            {
                b *= conj(w);
                c *= conj(w2);
            }
            const sum = b + c, diff = b - c;
            const center = a - T(0.5) * sum;
            const turn = Z(diff.im, -diff.re) * sine;
            x[i] = a + sum;
            static if (inverse)
            {
                x[i+p] = center - turn;
                x[i+2*p] = center + turn;
            }
            else
            {
                x[i+p] = (center + turn) * w;
                x[i+2*p] = (center - turn) * w2;
            }
        }
        static if (!inverse)
            foreach (j; 0 .. 3) radix.unordered!false(x[j*p .. (j+1)*p]);
    }

    /// Returns: The number of complex or real time samples.
    @property size_t length() const @safe pure nothrow @nogc { return n; }

    /// Returns: Minimum complex scratch elements for forward or inverse.
    @property size_t scratchLength() const @safe pure nothrow @nogc
    {
        return kernel.length ? kernel.length : roots.length;
    }

    // Peel off factors of seven before handling the remaining radices.
    private void mixedSeven(scope const(Z)[] src, size_t stride, scope Z[] dst)
        scope const @safe pure nothrow @nogc
    {
        const m = dst.length / 7;
        foreach (j; 0 .. 7)
        {
            if (m == 1) dst[j] = src[j * stride];
            else if (m % 7 == 0)
                mixedSeven(src[j * stride .. $], stride * 7, dst[j*m .. (j+1)*m]);
            else mixedFour(src[j * stride .. $], stride * 7, dst[j*m .. (j+1)*m]);
        }
        foreach (k; 0 .. m)
        {
            const step = k * stride;
            const a = dst[k];
            const b = dst[k+m] * roots[step];
            const c = dst[k+2*m] * roots[2*step];
            const d = dst[k+3*m] * roots[3*step];
            const e = dst[k+4*m] * roots[4*step];
            const f = dst[k+5*m] * roots[5*step];
            const g = dst[k+6*m] * roots[6*step];
            dst[k] = a + (b + g) + (c + f) + (d + e);
            // Each conjugate root pair gives two outputs with opposite turns.
            static foreach (q; 1 .. 4)
            {{
                const u = roots[q * (n/7)];
                const v = roots[2*q * (n/7)];
                const w = roots[(3*q % 7) * (n/7)];
                const center = a + (b + g) * u.re + (c + f) * v.re + (d + e) * w.re;
                const delta = (b - g) * u.im + (c - f) * v.im + (d - e) * w.im;
                const turn = Z(-delta.im, delta.re);
                dst[k+q*m] = center + turn;
                dst[k+(7-q)*m] = center - turn;
            }}
        }
    }

    // Combine two binary stages in natural frequency order. Once the
    // length is no longer divisible by four, no child can use radix four.
    private void mixedFour(scope const(Z)[] src, size_t stride, scope Z[] dst)
        scope const @safe pure nothrow @nogc
    {
        if (dst.length % 4) return mixed(src, stride, dst);
        const m = dst.length / 4;
        foreach (j; 0 .. 4)
        {
            if (m == 1) dst[j] = src[j * stride];
            else mixedFour(src[j * stride .. $], stride * 4, dst[j*m .. (j+1)*m]);
        }
        foreach (k; 0 .. m)
        {
            const step = k * stride;
            const a = dst[k];
            const b = dst[k+m] * roots[step];
            const c = dst[k+2*m] * roots[2*step];
            const d = dst[k+3*m] * roots[3*step];
            const diff = b - d;
            const turn = Z(diff.im, -diff.re);
            dst[k] = (a + c) + (b + d);
            dst[k+m] = (a - c) + turn;
            dst[k+2*m] = (a + c) - (b + d);
            dst[k+3*m] = (a - c) - turn;
        }
    }

    // Split by sample index modulo r. Each child computes one strided
    // subsequence into a contiguous segment. Combine at fixed k in place.
    private void mixed(scope const(Z)[] src, size_t stride, scope Z[] dst)
        scope const @safe pure nothrow @nogc
    {
        const r = dst.length % 2 == 0 ? 2 : dst.length % 3 == 0 ? 3 : 5;
        const m = dst.length / r;
        foreach (j; 0 .. r)
        {
            if (m == 1) dst[j] = src[j * stride];
            else mixed(src[j * stride .. $], stride * r, dst[j*m .. (j+1)*m]);
        }
        foreach (k; 0 .. m)
        {
            const step = k * stride;
            const a = dst[k];
            const b = dst[k+m] * roots[step];
            if (r == 2)
            {
                dst[k] = a + b;
                dst[k+m] = a - b;
                continue;
            }
            const c = dst[k+2*m] * roots[2*step];
            if (r == 3)
            {
                const center = a - (b + c) * T(0.5);
                const delta = (b - c) * roots[n/3].im;
                const turn = Z(-delta.im, delta.re);
                dst[k] = a + (b + c);
                dst[k+m] = center + turn;
                dst[k+2*m] = center - turn;
                continue;
            }
            const d = dst[k+3*m] * roots[3*step];
            const e = dst[k+4*m] * roots[4*step];
            dst[k] = a + (b + e) + (c + d);
            // Pair conjugate fifth roots for output indices q and 5-q.
            static foreach (q; 1 .. 3)
            {{
                const w = roots[q * (n/5)], v = roots[2*q * (n/5)];
                const center = a + (b + e) * w.re + (c + d) * v.re;
                const delta = (b - e) * w.im + (c - d) * v.im;
                const turn = Z(-delta.im, delta.re);
                dst[k+q*m] = center + turn;
                dst[k+(5-q)*m] = center - turn;
            }}
        }
    }

    private void run(bool inverse)(scope Z[] x, scope Z[] work)
        const @safe pure nothrow @nogc
    {
        if (!roots.length)
            radix.execute!inverse(x, x);
        else
        {
            static if (inverse)
                foreach (ref z; x) z = conj(z);
            if (!kernel.length)
            {
                if (n % 7 == 0) mixedSeven(x, 1, work[0 .. n]);
                else mixedFour(x, 1, work[0 .. n]);
                x[] = work[0 .. n];
            }
            else
            {
                auto padded = work[0 .. kernel.length];
                foreach (i, z; x) padded[i] = z * roots[i];
                padded[n .. $] = Z(0, 0);
                convolutionFft!false(padded);
                foreach (i, ref z; padded) z *= kernel[i];
                convolutionFft!true(padded);
                foreach (i, ref z; x) z = padded[i] * roots[i];
            }
            static if (inverse)
                foreach (ref z; x) z = conj(z);
        }
        static if (inverse)
        {
            const scale = T(1) / cast(T)n;
            foreach (ref z; x) z *= scale;
        }
    }

    /++ Params:
            buffer = n complex samples overwritten with unscaled negative-exponent bins, DC first.
            scratch = At least scratchLength disjoint complex elements. Contents may change.
        Returns: No value. The caller retains both buffers.
    +/
    void forward(scope Z[] buffer, scope Z[] scratch) const @safe pure nothrow @nogc
    in (n && buffer.length == n && scratch.length >= scratchLength)
    in (disjoint(buffer, scratch))
    {
        run!false(buffer, scratch);
    }

    ///
    @safe unittest
    {
        auto plan = GeneralPlan!double(3);
        Sample[3] x, work;
        x[] = Sample(1, 0);
        plan.forward(x[], work[]);
        assert(x[0] == Sample(3, 0));
    }

    /++ Params:
            buffer = n natural-order bins overwritten with complex samples after 1/n scaling.
            scratch = At least scratchLength disjoint complex elements. Contents may change.
        Returns: No value. The caller retains both buffers.
    +/
    void inverse(scope Z[] buffer, scope Z[] scratch) const @safe pure nothrow @nogc
    in (n && buffer.length == n && scratch.length >= scratchLength)
    in (disjoint(buffer, scratch))
    {
        run!true(buffer, scratch);
    }

    /// Returns: Number of bins for forwardReal and inverseReal, floor(n/2) + 1.
    /// Complex forward and inverse use length elements, equal to ComplexLayout.bins.
    @property size_t bins() const @safe pure nothrow @nogc { return n / 2 + 1; }

    /// Returns: Minimum scratch in complex elements for either real operation.
    @property size_t realScratchLength() const @safe pure nothrow @nogc
    {
        return n + scratchLength;
    }

    /++ Params:
            input = Exactly n real samples, preserved.
            spectrum = Exactly bins complex outputs, unscaled, DC first.
            scratch = At least realScratchLength complex values, overwritten.
                All three slices must be disjoint.
        Returns: No value. For odd n the final bin can be complex.
    +/
    void forwardReal(scope const(T)[] input, scope Z[] spectrum, scope Z[] scratch)
        const @safe pure nothrow @nogc
    in (n && input.length == n && spectrum.length == bins)
    in (scratch.length >= realScratchLength && disjoint(spectrum, scratch))
    in (disjoint(input, spectrum) && disjoint(input, scratch))
    {
        auto x = scratch[0 .. n];
        foreach (i, v; input) x[i] = Z(v, 0);
        run!false(x, scratch[n .. $]);
        spectrum[] = x[0 .. bins];
        spectrum[0].im = 0;
        if (n % 2 == 0) spectrum[$-1].im = 0;
    }

    /++ Params:
            spectrum = Exactly bins complex values, preserved. Imaginary DC and
                the imaginary Nyquist component for even n are ignored.
            output = Exactly n reconstructed real samples with 1/n scaling.
            scratch = At least realScratchLength complex values, overwritten.
                All three slices must be disjoint.
        Returns: No value. For odd n the entire final bin contributes.
    +/
    void inverseReal(scope const(Z)[] spectrum, scope T[] output, scope Z[] scratch)
        const @safe pure nothrow @nogc
    in (n && spectrum.length == bins && output.length == n)
    in (scratch.length >= realScratchLength && disjoint(spectrum, scratch))
    in (disjoint(output, spectrum) && disjoint(output, scratch))
    {
        auto x = scratch[0 .. n];
        x[0 .. bins] = spectrum[];
        x[0].im = 0;
        if (n % 2 == 0) x[n/2].im = 0;
        foreach (i; bins .. n) x[i] = conj(x[n-i]);
        run!true(x, scratch[n .. $]);
        foreach (i, z; x) output[i] = z.re;
    }
}

/++
Fixed-length real transforms with caller-owned scratch. Even lengths use
a half-length complex transform. Odd lengths use a full complex transform.
Copies share read-only tables. Each call needs disjoint buffers.
Params:
    T = float or double.
+/
struct GeneralRealPlan(T)
    if (scalar!T)
{
    private alias Z = Complex!T;
    private GeneralPlan!T plan;
    private RealPacking!T packing;
    private size_t n;
    @disable this();

    /++ Params:
            length = Proposed real sample count, including one.
        Returns: Allocation-free layout in complex elements. A zero length
            means the size or a required array is unrepresentable.
    +/
    static RealLayout!T requirements(size_t length) @safe pure nothrow @nogc
    {
        enum limit = size_t.max / Z.sizeof;
        if (length / 2 >= limit) return RealLayout!T.init;
        const inner = GeneralPlan!T.requirements(length % 2 ? length : length / 2);
        if (!inner.length || (!(length % 2) && length / 4 > limit - inner.tableLength))
            return RealLayout!T.init;
        return RealLayout!T(length, inner);
    }

    /++ Params:
            length = Proposed number of real samples.
        Returns: Whether plan and scratch sizes are representable,
            without checking available memory.
    +/
    static bool supports(size_t length) @safe pure nothrow @nogc
    {
        return requirements(length).length != 0;
    }

    /++ Params:
            length = Positive number of real samples, including one.
        Returns: A reusable plan with GC-owned tables for exactly length samples.
        Throws: Exception for zero or an unrepresentable length.
    +/
    this(size_t length) @safe
    {
        const layout = requirements(length);
        enforce(layout.length, "Unsupported general real FFT length");
        auto data = new Z[layout.tableLength];
        layout.initialize(data);
        this(layout, data);
    }

    private this(RealLayout!T layout, return scope const(Z)[] data)
        @safe pure nothrow @nogc
    {
        n = layout.length;
        const offset = layout.inner.tableLength;
        plan = GeneralPlan!T(layout.inner, data[0 .. offset]);
        packing.factors = data[offset .. layout.tableLength];
    }

    /// Returns: The number of time samples.
    @property size_t length() const @safe pure nothrow @nogc { return n; }

    /// Returns: Number of nonnegative bins, floor(n/2) + 1.
    @property size_t bins() const @safe pure nothrow @nogc { return n / 2 + 1; }

    /// Returns: Minimum forward scratch in complex elements, zero for even powers of two.
    @property size_t forwardScratchLength() const @safe pure nothrow @nogc
    {
        return n == 1 ? 0 : n % 2 ? plan.realScratchLength : plan.scratchLength;
    }

    /// Returns: Minimum inverse scratch in complex elements, sufficient for both directions.
    @property size_t scratchLength() const @safe pure nothrow @nogc
    {
        return n == 1 ? 0 : plan.realScratchLength;
    }

    /++ Params:
            input = Exactly n real samples, preserved.
            spectrum = Exactly bins complex outputs, DC first, unscaled negative
                exponent. DC and the even-length Nyquist bin have zero imaginary part.
            scratch = At least forwardScratchLength complex values. The used prefix is overwritten.
        Returns: No value. For odd n the final bin can be complex.
    +/
    void forward(scope const(T)[] input, scope Z[] spectrum, scope Z[] scratch)
        const @safe pure nothrow @nogc
    in (n && input.length == n && spectrum.length == bins)
    in (scratch.length >= forwardScratchLength && disjoint(spectrum, scratch))
    in (disjoint(input, spectrum) && disjoint(input, scratch))
    {
        if (n == 1)
        {
            spectrum[0] = Z(input[0], 0);
            return;
        }
        if (n % 2) return plan.forwardReal(input, spectrum, scratch);
        auto pairs = spectrum[0 .. n / 2];
        foreach (i, ref z; pairs) z = Z(input[2*i], input[2*i+1]);
        plan.forward(pairs, scratch);
        packing.finish(spectrum);
    }

    /++ Params:
            spectrum = Exactly bins nonnegative frequencies, preserved. Imaginary
                parts at DC and even-length Nyquist are ignored.
            output = Exactly n real samples reconstructed with 1/n normalization.
            scratch = At least scratchLength complex values. The used prefix is overwritten.
        Returns: No value. All buffers remain caller-owned.
    +/
    void inverse(scope const(Z)[] spectrum, scope T[] output, scope Z[] scratch)
        const @safe pure nothrow @nogc
    in (n && spectrum.length == bins && output.length == n && scratch.length >= scratchLength)
    in (disjoint(spectrum, scratch))
    in (disjoint(output, spectrum) && disjoint(output, scratch))
    {
        if (n == 1)
        {
            output[0] = spectrum[0].re;
            return;
        }
        if (n % 2) return plan.inverseReal(spectrum, output, scratch);
        auto pairs = scratch[0 .. n/2];
        packing.prepare(spectrum, pairs);
        plan.inverse(pairs, scratch[n/2 .. $]);
        foreach (i, z; pairs)
        {
            output[2*i] = z.re;
            output[2*i+1] = z.im;
        }
    }
}

///
@safe unittest
{
    auto p = GeneralRealPlan!double(6);
    double[6] x = [1, 0, 1, 0, 1, 0];
    auto bins = new Sample[p.bins];
    auto work = new Sample[p.scratchLength];
    p.forward(x[], bins, work);
    assert(bins[3] == Sample(3, 0));
    p.inverse(bins, x[], work);
    assert(x[] == [1.0, 0, 1, 0, 1, 0]);
}

/++ Params:
        T = float or double.
        input = Nonempty slice of complex samples. Preserved.
    Returns: A new Complex!T array of n unscaled bins, DC first.
    Throws: Exception for unsupported sizes.
+/
Complex!T[] fft(T)(scope const(Complex!T)[] input) @safe
    if (scalar!T)
{
    if (!ComplexPlan!T.supports(input.length))
    {
        auto general = GeneralPlan!T(input.length);
        auto output = input.dup;
        general.forward(output, new Complex!T[general.scratchLength]);
        return output;
    }
    auto plan = ComplexPlan!T(input.length);
    auto result = new Complex!T[plan.length];
    plan.forward(input, result);
    return result;
}

/++ Params:
        T = float or double.
        input = Nonempty slice of natural-order complex bins. Preserved.
    Returns: A new Complex!T array of n samples after normalized inversion.
    Throws: Exception for unsupported sizes.
+/
Complex!T[] inverseFft(T)(scope const(Complex!T)[] input) @safe
    if (scalar!T)
{
    if (!ComplexPlan!T.supports(input.length))
    {
        auto general = GeneralPlan!T(input.length);
        auto output = input.dup;
        general.inverse(output, new Complex!T[general.scratchLength]);
        return output;
    }
    auto plan = ComplexPlan!T(input.length);
    auto result = new Complex!T[plan.length];
    plan.inverse(input, result);
    return result;
}

/++ Params:
        T = float or double.
        input = Nonempty slice of real samples. Preserved.
    Returns: A new Complex!T array of floor(n/2)+1 unscaled bins, DC first.
    Throws: Exception for unsupported sizes.
+/
Complex!T[] rfft(T)(scope const(T)[] input) @safe
    if (scalar!T)
{
    if (!ComplexPlan!T.supports(input.length))
    {
        auto general = GeneralRealPlan!T(input.length);
        auto output = new Complex!T[general.bins];
        general.forward(input, output, new Complex!T[general.forwardScratchLength]);
        return output;
    }
    auto plan = RealPlan!T(input.length);
    auto result = new Complex!T[plan.bins];
    plan.forward(input, result);
    return result;
}

/++ Params:
        T = float or double.
        input = Exactly floor(n/2)+1 nonnegative bins. Imaginary DC and Nyquist are ignored. Preserved.
        n = Original positive sample count. For odd n the final bin is complex.
    Returns: A new T array of n samples after normalized inversion.
    Throws: Exception for unsupported sizes or inconsistent bin count.
+/
T[] irfft(T)(scope const(Complex!T)[] input, size_t n) @safe
    if (scalar!T)
{
    enforce(input.length == n / 2 + 1, "Incorrect half-spectrum length");
    if (!ComplexPlan!T.supports(n))
    {
        auto general = GeneralRealPlan!T(n);
        auto output = new T[general.length];
        general.inverse(input, output, new Complex!T[general.scratchLength]);
        return output;
    }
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
