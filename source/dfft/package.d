/++
One-dimensional Fourier transforms for real and complex signals.

For real samples in a `double[]`, use `auto bins = rfft(samples);`
and recover the signal with `irfft(bins, samples.length)`. Keep the
original length. Both eight and nine samples produce five bins.

$(H2 Choosing a transform)
Choose a column for the signal and direction, then a row for the
result storage. Use a status row to handle validation failures
without catching $(LINK2 #FftException,`FftException`).

$(TABLE
    $(TR $(TH Result) $(TH Complex forward) $(TH Complex inverse)
        $(TH Real forward) $(TH Real inverse))
    $(TR $(TD Native array)
        $(TD $(LINK2 #fft.3,`fft`))
        $(TD $(LINK2 #ifft.3,`ifft`))
        $(TD $(LINK2 #rfft.3,`rfft`))
        $(TD $(LINK2 #irfft.3,`irfft`)))
    $(TR $(TD Native array (status))
        $(TD $(LINK2 #tryFft.3,`tryFft`))
        $(TD $(LINK2 #tryIfft.3,`tryIfft`))
        $(TD $(LINK2 #tryRfft.3,`tryRfft`))
        $(TD $(LINK2 #tryIrfft.3,`tryIrfft`)))
    $(TR $(TD Existing buffer)
        $(TD $(LINK2 #fftInto,`fftInto`))
        $(TD $(LINK2 #ifftInto,`ifftInto`))
        $(TD $(LINK2 #rfftInto,`rfftInto`))
        $(TD $(LINK2 #irfftInto,`irfftInto`)))
    $(TR $(TD Existing buffer (status))
        $(TD $(LINK2 #tryFftInto,`tryFftInto`))
        $(TD $(LINK2 #tryIfftInto,`tryIfftInto`))
        $(TD $(LINK2 #tryRfftInto,`tryRfftInto`))
        $(TD $(LINK2 #tryIrfftInto,`tryIrfftInto`)))
    $(TR $(TD Allocator)
        $(TD $(LINK2 #makeFft,`makeFft`))
        $(TD $(LINK2 #makeIfft,`makeIfft`))
        $(TD $(LINK2 #makeRfft,`makeRfft`))
        $(TD $(LINK2 #makeIrfft,`makeIrfft`)))
    $(TR $(TD Allocator (status))
        $(TD $(LINK2 #tryMakeFft,`tryMakeFft`))
        $(TD $(LINK2 #tryMakeIfft,`tryMakeIfft`))
        $(TD $(LINK2 #tryMakeRfft,`tryMakeRfft`))
        $(TD $(LINK2 #tryMakeIrfft,`tryMakeIrfft`)))
)

Each bin holds one complex frequency component. For `n` samples, a
complex transform returns `n` bins and a real transform returns
`n / 2 + 1` bins. Bin zero (DC) is the sum of the samples.
Inverse transforms divide by `n`. Use $(LINK2 #Sample,`Sample`) for
a double-precision complex value.

Fixed-size arrays can also produce fixed-size results. For example,
if `samples` is a `double[8]`, then `auto bins = rfft(samples);` gives
you a `Sample[5]`. Use `irfft!8(bins)` to recover a `double[8]`.

The `try` calls that write to an existing buffer return
$(LINK2 #FftStatus,`FftStatus`). The other `try` calls return an
$(LINK2 #FftResult,`FftResult`). Check the status before reading the
output. Validation failures leave the destination unchanged.
Exceptions from allocators and external kernels can still propagate.

$(H2 Reusing a plan)
For repeated transforms of the same length, create a plan once.
For example, use `auto plan = FftRealPlan!double(n);` and call
`plan.rfft(samples)` and `plan.irfft(bins)`. The plan supplies the
original length. Execution attributes are inferred from the plan.
Choose `float`, `double` or `real` for the component type `T`.

$(TABLE
    $(TR $(TH Signal) $(TH Native plan) $(TH Storage requirements) $(TH External kernel))
    $(TR $(TD Complex)
        $(TD $(LINK2 #FftComplexPlan.2,`FftComplexPlan!T`))
        $(TD $(LINK2 #FftComplexSpec,`FftComplexSpec`))
        $(TD $(LINK2 #FftComplexPlan,`FftComplexPlan!(T, Backend)`)))
    $(TR $(TD Real)
        $(TD $(LINK2 #FftRealPlan.2,`FftRealPlan!T`))
        $(TD $(LINK2 #FftRealSpec,`FftRealSpec`))
        $(TD $(LINK2 #FftRealPlan,`FftRealPlan!(T, Backend)`)))
)

To choose the owner of the coefficient tables, obtain a specification
from the native plan's `requirements(n)` and pass it to
$(LINK2 #prepareFft,`prepareFft`) or $(LINK2 #tryPrepareFft,`tryPrepareFft`).

$(H2 Sizing workspace)
For a one-off call, workspace holds both coefficients and scratch.
Use the original sample count `n` and count storage in `Complex!T`
elements, even for real signals.

$(TABLE
    $(TR $(TH Operation) $(TH Workspace length))
    $(TR $(TD Complex, either direction)
        $(TD $(LINK2 #fftWorkspaceLength,`fftWorkspaceLength!T(n)`)))
    $(TR $(TD Real forward)
        $(TD $(LINK2 #rfftWorkspaceLength,`rfftWorkspaceLength!T(n)`)))
    $(TR $(TD Real inverse)
        $(TD $(LINK2 #irfftWorkspaceLength,`irfftWorkspaceLength!T(n)`)))
)

A native plan already owns its coefficients. For the matching signal
type, use `plan.forwardScratchLength` for the forward transform or
`plan.scratchLength` for a buffer large enough for either direction.
+/
module dfft;

import std.complex : Complex, conj;
import core.attribute : mustuse;

/// Result of a checked FFT operation. Compare explicitly with
/// `FftStatus.success`. A status cannot be used as a boolean.
@mustuse struct FftStatus
{
    private enum Code : ubyte
    {
        uninitialized, success, invalidPlan, unsupportedLength,
        lengthMismatch, insufficientTables, insufficientWorkspace, overlap, insufficientStorage
    }

    private Code code;

    private this(Code code) @safe pure nothrow @nogc
    {
        this.code = code;
    }

    /// Default status, also set after orThrow transfers a move-only plan.
    enum uninitialized = FftStatus(Code.uninitialized);
    /// The operation completed successfully.
    enum success = FftStatus(Code.success);
    /// An invalid plan or specification was supplied.
    enum invalidPlan = FftStatus(Code.invalidPlan);
    /// The length is zero or the transform or combined workspace is too large.
    enum unsupportedLength = FftStatus(Code.unsupportedLength);
    /// The sample count or spectrum size does not match the transform.
    enum lengthMismatch = FftStatus(Code.lengthMismatch);
    /// The supplied coefficient buffer is too short.
    enum insufficientTables = FftStatus(Code.insufficientTables);
    /// The supplied workspace or scratch buffer is too short.
    enum insufficientWorkspace = FftStatus(Code.insufficientWorkspace);
    /// Buffers overlap in a way the operation does not support.
    enum overlap = FftStatus(Code.overlap);
    /// The allocator supplied too little storage for the result.
    enum insufficientStorage = FftStatus(Code.insufficientStorage);
}

/++ Result of a try operation. Check `status` before using `value`.
Params:
    R = Result type of the corresponding ordinary operation.
+/
@mustuse struct FftResult(R)
{
    /// FftStatus.success if the operation completed, otherwise the failure code.
    FftStatus status;
    /// Output on success. On failure this is R.init, including null for native slices.
    R value;

    /++
    Return the result or throw if the operation failed.

    Returns: A copy of the output of type R for copyable results. The
        safety of this operation depends on R's copy operation. For a
        move-only plan this transfers ownership and resets the status
        to FftStatus.uninitialized.
    Throws: FftException with this result's status if the operation failed.
        Exceptions from copying the result propagate.
    +/
    R orThrow()
    {
        import std.traits : isCopyable;
        checkStatus(status);
        static if (isCopyable!R)
            return value;
        else
        {
            import core.lifetime : move;
            status = FftStatus.uninitialized;
            return move(value);
        }
    }
}

/// Thrown by FFT operations on validation failure.
final class FftException : Exception
{
    /// The same failure code returned by the corresponding try operation.
    immutable FftStatus status;

    private this(FftStatus status, string message) @safe pure nothrow @nogc
    {
        super(message);
        this.status = status;
    }
}

// Infer @nogc when the compiler supports allocating exceptions without the GC.
private void checkStatus()(FftStatus status) @safe pure
{
    final switch (status.code)
    {
        case FftStatus.Code.success: return;
        case FftStatus.Code.uninitialized: throw new FftException(status, "Missing FFT status");
        case FftStatus.Code.invalidPlan: throw new FftException(status, "Invalid FFT plan or specification");
        case FftStatus.Code.unsupportedLength: throw new FftException(status, "Unsupported FFT length");
        case FftStatus.Code.lengthMismatch: throw new FftException(status, "Incorrect FFT input or output length");
        case FftStatus.Code.insufficientTables: throw new FftException(status, "FFT coefficient buffer is too short");
        case FftStatus.Code.insufficientWorkspace: throw new FftException(status, "FFT workspace is too short");
        case FftStatus.Code.overlap: throw new FftException(status, "FFT buffers overlap");
        case FftStatus.Code.insufficientStorage: throw new FftException(status, "FFT result allocation is too short");
    }
}

/// Double-precision complex sample.
alias Sample = Complex!double;

private enum scalar(T) = is(T == float) || is(T == double) || is(T == real);

// Use at least double precision for coefficients without narrowing real.
private template Coefficient(T)
{
    static if (is(T == real)) alias Coefficient = real;
    else alias Coefficient = double;
}

// Compute one quadrant and set the axes exactly.
private Complex!T phase(T)(size_t k, size_t n) @safe pure nothrow @nogc
{
    import std.math : PI, cos, sin;
    if (!k) return Complex!T(1, 0);
    if (2 * k == n) return Complex!T(-1, 0);
    if (4 * k == n) return Complex!T(0, -1);
    if (4 * k > n)
    {
        // Reflect the second quadrant without rounding an odd half period.
        const angle = cast(Coefficient!T) PI * (n - 2*k) / n;
        return Complex!T(cast(T) -cos(angle), cast(T) -sin(angle));
    }
    const angle = 2 * cast(Coefficient!T) PI * k / n;
    return Complex!T(cast(T) cos(angle), cast(T) -sin(angle));
}

private struct Radix2(T)
{
    alias Z = Complex!T;
    private const(Z)[] roots;

    static bool supports(size_t n) @safe pure nothrow @nogc
    {
        return n && !(n & (n - 1));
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

// When m is odd each interior bin has a distinct partner.
private struct RealPacking(T)
{
    private alias Z = Complex!T;
    private const(Z)[] factors;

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

// Check the caller's tables before creating a scoped view. The plan's
// checked execution path validates the other buffers before any writes.
private FftStatus withTables(alias execute, Plan, S, T, I, O)(S spec,
    scope const(Complex!T)[] tables, scope const(I)[] input, scope O[] output,
    scope Complex!T[] scratch) @safe pure nothrow @nogc
{
    if (!spec.length) return FftStatus.invalidPlan;
    if (tables.length < spec.tableLength) return FftStatus.insufficientTables;
    if (!disjoint(tables, input) || !disjoint(tables, output) ||
        !disjoint(tables, scratch)) return FftStatus.overlap;
    scope view = Plan(spec, tables);
    return execute(view, input, output, scratch);
}

/++
Storage for a native complex FFT, obtained from FftComplexPlan.requirements.
Counts are in Complex!T elements. A specification stores only sizes.
Initialize tables once and pass them unchanged to each
execution. Only complex input and output may coincide exactly.
In the signatures below, `Z` means `Complex!T`.
No call retains a slice.
Params:
    T = float, double or real.
+/
struct FftComplexSpec(T)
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

    /// Returns: Full complex spectrum length, equal to length. FftComplexPlan.realBins
    /// counts only the nonnegative bins used by its real operations.
    @property size_t bins() const @safe pure nothrow @nogc { return n; }

    /// Returns: Nonnegative bins for a real transform of the same length.
    @property size_t realBins() const @safe pure nothrow @nogc { return n ? n / 2 + 1 : 0; }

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

    /// Returns: Scratch for the full-length real operations on FftComplexPlan.
    @property size_t realScratchLength() const @safe pure nothrow @nogc { return n + work; }

    /++
    Fill the coefficient tables for this specification before the first
    transform.

    Params:
        tables = At least tableLength writable elements for a supported length.
            The prefix is overwritten without reading its initial contents.
    Returns: True on success. An invalid specification or short buffer
        returns false without writing. Keep the initialized prefix unchanged
        until the last use.
    +/
    bool initialize(scope Z[] tables) const @safe pure nothrow @nogc
    {
        if (!n || tables.length < tableLength) return false;
        initializeUnchecked(tables);
        return true;
    }

    private void initializeUnchecked(scope Z[] tables) const @safe pure nothrow @nogc
    {
        scope view = FftComplexPlan!T(this, tables);
        view.initialize(tables[0 .. tableLength]);
    }

    /++
    Write the complex spectrum into an existing buffer.

    Use the tables initialized by this specification. Supply the temporary
    storage explicitly.

    Params:
        tables = At least tableLength elements initialized by this specification.
            Keep separate from input, output and scratch.
        input = Exactly length complex samples.
        output = Exactly length unscaled complex bins, DC first.
            May equal input exactly for in-place execution.
        scratch = Disjoint buffer of at least scratchLength complex
            elements. Pass null for zero available elements.
    Returns: `fftInto` returns `void`. `tryFftInto` returns `FftStatus.success`
        after writing the output. On validation failure it returns a failure
        code and leaves the destination unchanged.
    Throws: `fftInto` throws `FftException` on validation failure.
    +/
    void fftInto(scope const(Z)[] tables, scope const(Z)[] input,
        scope Z[] output, scope Z[] scratch) const @safe pure
    {
        checkStatus(tryFftInto(tables, input, output, scratch));
    }

    /// ditto
    FftStatus tryFftInto(scope const(Z)[] tables, scope const(Z)[] input,
        scope Z[] output, scope Z[] scratch) const @safe pure nothrow @nogc
    {
        return withTables!(dfft.tryFftInto, FftComplexPlan!T)(this, tables, input, output, scratch);
    }

    /++
    Write the complex signal into an existing buffer.

    Use the tables initialized by this specification. Supply the temporary
    storage explicitly.

    Params:
        tables = At least tableLength elements initialized by this specification.
            Keep separate from input, output and scratch.
        input = Exactly length complex bins in natural order.
        output = Exactly length normalized complex samples.
            May equal input exactly for in-place execution.
        scratch = Disjoint buffer of at least scratchLength complex
            elements. Pass null for zero available elements.
    Returns: `ifftInto` returns `void`. `tryIfftInto` returns `FftStatus.success`
        after writing the output. On validation failure it returns a failure
        code and leaves the destination unchanged.
    Throws: `ifftInto` throws `FftException` on validation failure.
    +/
    void ifftInto(scope const(Z)[] tables, scope const(Z)[] input,
        scope Z[] output, scope Z[] scratch) const @safe pure
    {
        checkStatus(tryIfftInto(tables, input, output, scratch));
    }

    /// ditto
    FftStatus tryIfftInto(scope const(Z)[] tables, scope const(Z)[] input,
        scope Z[] output, scope Z[] scratch) const @safe pure nothrow @nogc
    {
        return withTables!(dfft.tryIfftInto, FftComplexPlan!T)(this, tables, input, output, scratch);
    }

    /++
    Write the half spectrum of a real signal into an existing buffer.

    Use the tables initialized by this specification. Supply the temporary
    storage explicitly.

    Params:
        tables = At least tableLength elements initialized by this specification.
            Keep separate from input, output and scratch.
        input = Exactly length real samples.
        output = Exactly realBins unscaled complex bins, DC first.
            Must be disjoint from input.
        scratch = Disjoint buffer of at least realScratchLength complex
            elements. Pass null for zero available elements.
    Returns: `rfftInto` returns `void`. `tryRfftInto` returns `FftStatus.success`
        after writing the output. On validation failure it returns a failure
        code and leaves the destination unchanged.
    Throws: `rfftInto` throws `FftException` on validation failure.
    +/
    void rfftInto(scope const(Z)[] tables, scope const(T)[] input,
        scope Z[] output, scope Z[] scratch) const @safe pure
    {
        checkStatus(tryRfftInto(tables, input, output, scratch));
    }

    /// ditto
    FftStatus tryRfftInto(scope const(Z)[] tables, scope const(T)[] input,
        scope Z[] output, scope Z[] scratch) const @safe pure nothrow @nogc
    {
        return withTables!(dfft.tryRfftInto, FftComplexPlan!T)(this, tables, input, output, scratch);
    }

    /++
    Reconstruct real samples in an existing buffer from the half spectrum.

    Use the tables initialized by this specification. Supply the temporary
    storage explicitly. The output length must match the specification's
    sample count.

    Params:
        tables = At least tableLength elements initialized by this specification.
            Keep separate from input, output and scratch.
        input = Exactly realBins complex bins. Imaginary DC and even-length
            Nyquist components are ignored.
        output = Exactly length normalized real samples.
            Must be disjoint from input.
        scratch = Disjoint buffer of at least realScratchLength complex
            elements. Pass null for zero available elements.
    Returns: `irfftInto` returns `void`. `tryIrfftInto` returns `FftStatus.success`
        after writing the output. On validation failure it returns a failure
        code and leaves the destination unchanged.
    Throws: `irfftInto` throws `FftException` on validation failure.
    +/
    void irfftInto(scope const(Z)[] tables, scope const(Z)[] input,
        scope T[] output, scope Z[] scratch) const @safe pure
    {
        checkStatus(tryIrfftInto(tables, input, output, scratch));
    }

    /// ditto
    FftStatus tryIrfftInto(scope const(Z)[] tables, scope const(Z)[] input,
        scope T[] output, scope Z[] scratch) const @safe pure nothrow @nogc
    {
        return withTables!(dfft.tryIrfftInto, FftComplexPlan!T)(this, tables, input, output, scratch);
    }
}

///
@safe pure nothrow @nogc unittest
{
    enum layout = FftComplexPlan!double.requirements(7);
    Sample[layout.tableLength] tables;
    Sample[layout.scratchLength] scratch;
    Sample[7] x;
    x[] = Sample(1, 0);
    assert(layout.initialize(tables[]));
    assert(layout.tryFftInto(tables, x, x, scratch) == FftStatus.success);
    assert(x[0] == Sample(7, 0));
}

/++
Storage for a native real FFT, obtained from FftRealPlan.requirements.
A specification stores only sizes. Each operation borrows disjoint slices
for the duration of the call. Tables, scratch and
bins count `Complex!T` elements, while length counts real samples.
In the signatures below, `Z` means `Complex!T`.
Params:
    T = float, double or real.
+/
struct FftRealSpec(T)
    if (scalar!T)
{
    private alias Z = Complex!T;
    private size_t n;
    private FftComplexSpec!T inner;

    private this(size_t length, FftComplexSpec!T transform) @safe pure nothrow @nogc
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

    /++
    Fill the coefficient tables for this specification before the first
    transform.

    Params:
        tables = At least tableLength writable elements for a supported length.
            The prefix is overwritten without reading its initial contents.
    Returns: True on success. An invalid specification or short buffer
        returns false without writing. Keep the initialized prefix unchanged
        until the last use.
    +/
    bool initialize(scope Z[] tables) const @safe pure nothrow @nogc
    {
        if (!n || tables.length < tableLength) return false;
        initializeUnchecked(tables);
        return true;
    }

    private void initializeUnchecked(scope Z[] tables) const @safe pure nothrow @nogc
    {
        inner.initializeUnchecked(tables[0 .. inner.tableLength]);
        if (n % 2 == 0)
            RealPacking!T.initialize(n, tables[inner.tableLength .. tableLength]);
    }

    /++
    Write the half spectrum of a real signal into an existing buffer.

    Use the tables initialized by this specification. Supply the temporary
    storage explicitly.

    Params:
        tables = At least tableLength elements initialized by this specification.
            Keep separate from input, output and scratch.
        input = Exactly length real samples.
        output = Exactly bins unscaled complex bins, DC first.
            Must be disjoint from input.
        scratch = Disjoint buffer of at least forwardScratchLength complex
            elements. Pass null for zero available elements.
    Returns: `rfftInto` returns `void`. `tryRfftInto` returns `FftStatus.success`
        after writing the output. On validation failure it returns a failure
        code and leaves the destination unchanged.
    Throws: `rfftInto` throws `FftException` on validation failure.
    +/
    void rfftInto(scope const(Z)[] tables, scope const(T)[] input,
        scope Z[] output, scope Z[] scratch) const @safe pure
    {
        checkStatus(tryRfftInto(tables, input, output, scratch));
    }

    /// ditto
    FftStatus tryRfftInto(scope const(Z)[] tables, scope const(T)[] input,
        scope Z[] output, scope Z[] scratch) const @safe pure nothrow @nogc
    {
        return withTables!(dfft.tryRfftInto, FftRealPlan!T)(this, tables, input, output, scratch);
    }

    /++
    Reconstruct real samples in an existing buffer from the half spectrum.

    Use the tables initialized by this specification. Supply the temporary
    storage explicitly. The output length must match the specification's
    sample count.

    Params:
        tables = At least tableLength elements initialized by this specification.
            Keep separate from input, output and scratch.
        input = Exactly bins complex bins. Imaginary DC and even-length
            Nyquist components are ignored.
        output = Exactly length normalized real samples.
            Must be disjoint from input.
        scratch = Disjoint buffer of at least scratchLength complex
            elements. Pass null for zero available elements.
    Returns: `irfftInto` returns `void`. `tryIrfftInto` returns `FftStatus.success`
        after writing the output. On validation failure it returns a failure
        code and leaves the destination unchanged.
    Throws: `irfftInto` throws `FftException` on validation failure.
    +/
    void irfftInto(scope const(Z)[] tables, scope const(Z)[] input,
        scope T[] output, scope Z[] scratch) const @safe pure
    {
        checkStatus(tryIrfftInto(tables, input, output, scratch));
    }

    /// ditto
    FftStatus tryIrfftInto(scope const(Z)[] tables, scope const(Z)[] input,
        scope T[] output, scope Z[] scratch) const @safe pure nothrow @nogc
    {
        return withTables!(dfft.tryIrfftInto, FftRealPlan!T)(this, tables, input, output, scratch);
    }
}

///
@safe pure nothrow @nogc unittest
{
    enum layout = FftRealPlan!double.requirements(4);
    Sample[layout.tableLength] tables;
    Sample[layout.scratchLength] scratch;
    Sample[layout.bins] bins;
    double[4] x = [1, 2, 3, 4];
    assert(layout.initialize(tables[]));
    assert(layout.tryRfftInto(tables, x, bins, null) == FftStatus.success);
    assert(layout.tryIrfftInto(tables, bins, x, scratch) == FftStatus.success);
    assert(x[] == [1.0, 2, 3, 4]);
}

/++
Select an external complex FFT implementation at compile time.

Params:
    T = float, double or real.
    Backend = Kernel implementing the dfft.backend.BackendPlan contract.
Returns:
    A prepared plan type using Backend for N complex samples. Construct
    with a supported positive length. Use length, bins and scratchLength
    as for a native plan. Exact input/output aliasing requires inPlace.
    Real transforms use the complex kernel even if Backend also defines
    RealKernel. Query realBins and realScratchLength. Backend setup
    owns its coefficients, so native specifications are unavailable.
Throws:
    Construction throws FftException for unsupported lengths. Exceptions
    from backend setup or execution propagate, including through try calls.
+/
template FftComplexPlan(T, Backend)
    if (scalar!T)
{
    alias FftComplexPlan = ExternalPlan!(T, Backend, false);
}

/++
Select an external kernel for real transforms at compile time.

Params:
    T = float, double or real.
    Backend = A type defining RealKernel, or a complex kernel implementing
        the dfft.backend.BackendPlan contract. The type name RealKernel
        is reserved for this opt-in. RealKernel must provide
        supports(n), a constructor taking n and const forward and inverse
        methods returning void. They transform N real samples to or from
        N / 2 + 1 natural-order complex bins without scaling or changing
        the input. The inverse ignores imaginary DC and Nyquist components.
Returns:
    A prepared plan type for N real samples and N / 2 + 1 complex bins.
    A dedicated RealKernel needs N / 2 + 1 complex scratch elements.
    Otherwise the full complex transform needs N complex scratch elements
    for in-place kernels or 2 * N for out-of-place kernels.
    Query forwardScratchLength or scratchLength on the plan.
Throws:
    Construction throws FftException for unsupported lengths. Exceptions
    from backend setup or execution propagate, including through try calls.
+/
template FftRealPlan(T, Backend)
    if (scalar!T)
{
    alias FftRealPlan = ExternalPlan!(T, Backend, true);
}

// Only explicit backend selection imports the adapter. The native module
// remains usable as a standalone file.
private struct ExternalPlan(T, Backend, bool realOnly)
{
    import dfft.backend : BackendPlan;

    private alias Z = Complex!T;
    private enum dedicated = realOnly && is(Backend.RealKernel);
    static if (dedicated)
    {
        private import std.traits : lvalueOf;
        private alias Adapter = Backend.RealKernel;
        private size_t sampleCount;
        private enum maxLength = size_t.max / Z.sizeof;

        // Check the same named slices used at execution, including ref overloads.
        static assert(is(typeof(lvalueOf!(const Adapter).forward(
            lvalueOf!(const(T)[]), lvalueOf!(Z[]))) == void),
            "RealKernel.forward must return void and handle backend errors");
        static assert(is(typeof(lvalueOf!(const Adapter).inverse(
            lvalueOf!(const(Z)[]), lvalueOf!(T[]))) == void),
            "RealKernel.inverse must return void and handle backend errors");
    }
    else
    {
        private alias Adapter = BackendPlan!(T, Backend);
        private enum buffers = Adapter.inPlace ? 1 : 2;
        private enum maxLength = size_t.max / Z.sizeof / buffers;
    }
    private Adapter adapter;
    @disable this();

    private static size_t realWorkspace(size_t n) @safe pure nothrow @nogc
    {
        static if (dedicated) return n ? n / 2 + 1 : 0;
        else return n * buffers;
    }

    /++
    Check whether a transform length is supported without allocating a plan.

    Params:
        n = Proposed positive sample count.
    Returns: Whether the backend supports n and its real workspace
        is representable. Available memory is not checked.
    +/
    static bool supports(size_t n) @safe pure nothrow @nogc
    {
        return n > 0 && n <= maxLength && Adapter.supports(n);
    }

    /++
    Create a reusable external transform plan.

    Params:
        n = Supported positive sample count.
    Returns: A plan owning a backend instance for n samples.
    Throws: FftException for unsupported lengths. Backend exceptions propagate.
    +/
    this(size_t n)
    {
        FftStatus status;
        this(n, status);
        checkStatus(status);
    }

    // Initialize the adapter directly. A kernel may own a unique handle
    // and disable both copying and assignment.
    private this(size_t n, out FftStatus status)
    {
        bool accepted;
        static if (dedicated)
        {
            accepted = supports(n);
            sampleCount = accepted ? n : 0;
            if (accepted) adapter = Adapter(n);
            else adapter = Adapter.init;
        }
        else if (n > maxLength)
        {
            adapter = Adapter.init;
            status = FftStatus.unsupportedLength;
            return;
        }
        else adapter = Adapter(n, accepted);
        status = accepted ? FftStatus.success : FftStatus.unsupportedLength;
    }

    /++
    Create a plan and report an unsupported length through the result
    status.

    Params:
        n = Proposed positive sample count.
    Returns: An FftResult containing the plan on success or a default
        plan and FftStatus.unsupportedLength for an invalid size.
    Throws: Exceptions from backend construction propagate.
    +/
    static FftResult!ExternalPlan tryCreate(size_t n)
    {
        import core.lifetime : move;
        FftStatus status;
        auto plan = ExternalPlan(n, status);
        return typeof(return)(status, move(plan));
    }

    /// Returns: Sample count or zero for a default plan.
    @property size_t length() const @safe pure nothrow @nogc
    {
        static if (dedicated) return sampleCount;
        else return adapter.length;
    }

    /// Returns: Full complex or nonnegative real bin count, zero for a default plan.
    @property size_t bins() const @safe pure nothrow @nogc
    {
        return realOnly && length ? length / 2 + 1 : length;
    }

    /// Returns: Complex scratch elements required for either direction.
    @property size_t scratchLength() const @safe pure nothrow @nogc
    {
        return realOnly ? realWorkspace(length) : 0;
    }

    /// Returns: Complex scratch elements required for the forward transform.
    @property size_t forwardScratchLength() const @safe pure nothrow @nogc
    {
        return scratchLength;
    }

    static if (!realOnly)
    {
        enum inPlace = Adapter.inPlace;

        /// Returns: Nonnegative bin count for a real transform.
        @property size_t realBins() const @safe pure nothrow @nogc
        {
            return length ? length / 2 + 1 : 0;
        }
        /// Returns: Complex scratch elements required for either real transform.
        @property size_t realScratchLength() const @safe pure nothrow @nogc
        {
            return realWorkspace(length);
        }

        /// Returns: Whether the plan offers matched unordered transforms.
        @property bool hasUnordered() const @safe pure nothrow @nogc
        {
            return Adapter.hasUnordered && length != 0;
        }

        /++
        Transform complex samples in place, keeping the kernel's bin order.

        Params:
            buffer = Exactly length complex samples replaced by unscaled
                bins in backend-specific order.
        Returns: True on success, false without writing for unsupported
            plans or incorrect lengths.
        Throws: Backend exceptions propagate.
        +/
        bool fftUnordered(scope Z[] buffer) const
        {
            if (!hasUnordered || buffer.length != length) return false;
            static if (Adapter.hasUnordered) adapter.forwardUnordered(buffer);
            return true;
        }

        /++
        Invert the spectrum produced by `fftUnordered` and normalize the
        samples.

        Params:
            buffer = Exactly length bins from fftUnordered replaced by
                normalized samples in natural order.
        Returns: True on success, false without writing for unsupported
            plans or incorrect lengths.
        Throws: Backend exceptions propagate.
        +/
        bool ifftUnordered(scope Z[] buffer) const
        {
            if (!hasUnordered || buffer.length != length) return false;
            static if (Adapter.hasUnordered) adapter.inverseUnordered(buffer);
            return true;
        }
    }

    private FftStatus execute(bool inverse)(scope const(Z)[] input, scope Z[] output) const
    {
        if (input.ptr is output.ptr)
        {
            static if (!Adapter.inPlace) return FftStatus.overlap;
            else static if (inverse) adapter.inverse(output);
            else adapter.forward(output);
        }
        else static if (inverse) adapter.inverse(input, output);
        else adapter.forward(input, output);
        return FftStatus.success;
    }

    // Stage both directions so a kernel exception leaves output untouched.
    // Give the kernel a copy of the slice descriptor. A ref parameter can
    // advance the slice without changing which elements we copy back.
    private void forwardReal(scope const(T)[] input, scope Z[] output, scope Z[] work) const
    {
        static if (dedicated)
        {
            auto spectrum = work[0 .. bins];
            auto destination = spectrum;
            adapter.forward(input, destination);
            output[] = spectrum[];
        }
        else
        {
            auto x = work[0 .. length];
            foreach (i, v; input) x[i] = Z(v, 0);
            static if (Adapter.inPlace)
            {
                adapter.forward(x);
                auto y = x;
            }
            else
            {
                auto y = work[length .. 2 * length];
                adapter.forward(x, y);
            }
            output[] = y[0 .. output.length];
        }
        output[0].im = 0;
        if (length % 2 == 0) output[$-1].im = 0;
    }

    private void inverseReal(scope const(Z)[] input, scope T[] output, scope Z[] work) const
    {
        static if (dedicated)
        {
            // The bin buffer holds at least N scalars, including for odd N.
            static assert(Z.sizeof == 2 * T.sizeof && Z.alignof == T.alignof);
            auto samples = (cast(T[]) work[0 .. bins])[0 .. length];
            auto destination = samples;
            adapter.inverse(input, destination);
            const scale = T(1) / cast(T) length;
            foreach (i, v; samples) output[i] = v * scale;
        }
        else
        {
            auto x = work[0 .. length];
            x[0 .. input.length] = input[];
            x[0].im = 0;
            if (length % 2 == 0) x[length / 2].im = 0;
            foreach (i; input.length .. length) x[i] = conj(x[length-i]);
            static if (Adapter.inPlace)
            {
                adapter.inverse(x);
                auto y = x;
            }
            else
            {
                auto y = work[length .. 2 * length];
                adapter.inverse(x, y);
            }
            foreach (i, z; y) output[i] = z.re;
        }
    }
}

/++
Reusable native plan for any positive length that fits the required arrays.
Copies share read-only tables. Complex input and output can be identical
for in-place execution. Keep all other buffers disjoint. In the signatures
below, `Z` means `Complex!T`.
Params:
    T = float, double or real.
+/
struct FftComplexPlan(T)
    if (scalar!T)
{
    /// Complex input and output may be the same buffer.
    enum inPlace = true;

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

    /++
    Calculate table and scratch sizes without allocating any storage.

    Params:
        length = Proposed complex sample count, including one.
    Returns: Allocation-free specification in complex elements. A zero length
        means the size or a required array is unrepresentable.
    +/
    static FftComplexSpec!T requirements(size_t length) @safe pure nothrow @nogc
    {
        enum limit = size_t.max / Z.sizeof;
        if (!length || length > limit) return FftComplexSpec!T.init;
        if (Radix2!T.supports(length)) return FftComplexSpec!T(length, 0);
        if (smooth(length))
            return length <= limit / 2 ? FftComplexSpec!T(length, length) : FftComplexSpec!T.init;
        const m = padding(length);
        // A single table holds the chirp, kernel and all convolution roots.
        if (m + m/2 > limit - length) return FftComplexSpec!T.init;
        return FftComplexSpec!T(length, m);
    }

    /++
    Check whether a transform length is supported without allocating a plan.

    Params:
        length = Proposed number of time samples.
    Returns: Whether plan and scratch array lengths are representable,
        without checking available memory.
    +/
    static bool supports(size_t length) @safe pure nothrow @nogc
    {
        return requirements(length).length != 0;
    }

    /++
    Create a reusable complex transform plan.

    Params:
        length = Positive number of samples, including one.
    Returns: A fixed-length native plan with GC-owned tables.
    Throws: FftException with FftStatus.unsupportedLength for zero or an
        unrepresentable length.
    +/
    this(size_t length) @safe
    {
        const layout = requirements(length);
        if (!layout.length) checkStatus(FftStatus.unsupportedLength);
        this(layout);
    }

    /++
    Create a plan and report an unsupported length through the result
    status.

    Params:
        length = Positive number of complex samples, including one.
    Returns: An FftResult containing a complex plan with GC-owned tables.
        Zero or unrepresentable lengths give FftStatus.unsupportedLength
        and a default plan without allocating tables.
    +/
    static FftResult!(FftComplexPlan!T) tryCreate(size_t length) @safe pure nothrow
    {
        const layout = requirements(length);
        if (!layout.length)
            return typeof(return)(FftStatus.unsupportedLength, FftComplexPlan!T.init);
        return typeof(return)(FftStatus.success, FftComplexPlan!T(layout));
    }

    ///
    @safe pure nothrow unittest
    {
        auto result = FftComplexPlan!double.tryCreate(7);
        assert(result.status == FftStatus.success && result.value.length == 7);
        assert(FftComplexPlan!double.tryCreate(0).status == FftStatus.unsupportedLength);
    }

    private this(FftComplexSpec!T layout) @safe pure nothrow
    {
        auto data = new Z[layout.tableLength];
        layout.initializeUnchecked(data);
        this(layout, data);
    }

    // Only the owning constructor and the scoped layout operations can
    // create a view. A borrowed view never leaves this module.
    private this(FftComplexSpec!T layout, return scope const(Z)[] data)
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
        enum sine = cast(T)(sqrt(Coefficient!T(3)) / 2);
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

    /// Returns: This plan's pointer-free specification, independent of its tables.
    @property FftComplexSpec!T spec() const @safe pure nothrow @nogc
    {
        return FftComplexSpec!T(n, scratchLength);
    }

    /// Returns: Minimum complex forward scratch, in complex elements.
    @property size_t forwardScratchLength() const @safe pure nothrow @nogc
    {
        return scratchLength;
    }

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
    in (n && x.length == n && work.length >= scratchLength)
    in (disjoint(x, work))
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

    /// Returns: Whether a permutation-free transform pair is available.
    @property bool hasUnordered() const @safe pure nothrow @nogc
    {
        return Radix2!T.supports(n);
    }

    /++
    Transform complex samples in place, keeping the kernel's bin order.

    Params:
        buffer = Exactly length samples, overwritten with unscaled bins in
            kernel-specific order. Only pair bins produced by the same plan.
    Returns: True on success. Unsupported plans and wrong lengths return
        false without writing. Use ifftUnordered for reconstruction.
    +/
    bool fftUnordered(scope Z[] buffer) const @safe pure nothrow @nogc
    {
        if (!hasUnordered || buffer.length != n) return false;
        radix.unordered!false(buffer);
        return true;
    }

    /++
    Invert the spectrum produced by `fftUnordered` and normalize the
    samples.

    Params:
        buffer = Exactly length bins in fftUnordered order, overwritten
            with normalized samples in natural order.
    Returns: True on success. Unsupported plans and wrong lengths return
        false without writing.
    +/
    bool ifftUnordered(scope Z[] buffer) const @safe pure nothrow @nogc
    {
        if (!hasUnordered || buffer.length != n) return false;
        radix.unordered!true(buffer);
        const scale = T(1) / cast(T) n;
        foreach (ref z; buffer) z *= scale;
        return true;
    }

    /// Returns: Number of bins for a full complex transform, equal to length.
    @property size_t bins() const @safe pure nothrow @nogc { return n; }

    /// Returns: Number of nonnegative bins for rfftInto and irfftInto.
    @property size_t realBins() const @safe pure nothrow @nogc { return n ? n / 2 + 1 : 0; }

    /// Returns: Minimum scratch in complex elements for either real operation.
    @property size_t realScratchLength() const @safe pure nothrow @nogc
    {
        return n + scratchLength;
    }

    /++ Params:
            input = Exactly n real samples, preserved.
            spectrum = Exactly realBins complex outputs, unscaled, DC first.
            scratch = At least realScratchLength complex values, overwritten.
                All three slices must be disjoint.
        Returns: No value. For odd n the final bin can be complex.
    +/
    private void forwardReal(scope const(T)[] input, scope Z[] spectrum, scope Z[] scratch)
        const @safe pure nothrow @nogc
    in (n && input.length == n && spectrum.length == realBins)
    in (scratch.length >= realScratchLength && disjoint(spectrum, scratch))
    in (disjoint(input, spectrum) && disjoint(input, scratch))
    {
        auto x = scratch[0 .. n];
        foreach (i, v; input) x[i] = Z(v, 0);
        run!false(x, scratch[n .. $]);
        spectrum[] = x[0 .. realBins];
        spectrum[0].im = 0;
        if (n % 2 == 0) spectrum[$-1].im = 0;
    }

    /++ Params:
            spectrum = Exactly realBins complex values, preserved. Imaginary DC and
                the imaginary Nyquist component for even n are ignored.
            output = Exactly n reconstructed real samples with 1/n scaling.
            scratch = At least realScratchLength complex values, overwritten.
                All three slices must be disjoint.
        Returns: No value. For odd n the entire final bin contributes.
    +/
    private void inverseReal(scope const(Z)[] spectrum, scope T[] output, scope Z[] scratch)
        const @safe pure nothrow @nogc
    in (n && spectrum.length == realBins && output.length == n)
    in (scratch.length >= realScratchLength && disjoint(spectrum, scratch))
    in (disjoint(output, spectrum) && disjoint(output, scratch))
    {
        auto x = scratch[0 .. n];
        x[0 .. realBins] = spectrum[];
        x[0].im = 0;
        if (n % 2 == 0) x[n/2].im = 0;
        foreach (i; realBins .. n) x[i] = conj(x[n-i]);
        run!true(x, scratch[n .. $]);
        foreach (i, z; x) output[i] = z.re;
    }
}

/++
Fixed-length real transforms with caller-owned scratch. Even lengths use
a half-length complex transform. Odd lengths use a full complex transform.
Copies share read-only tables. Each call needs disjoint buffers.
Params:
    T = float, double or real.
+/
struct FftRealPlan(T)
    if (scalar!T)
{
    private alias Z = Complex!T;
    private FftComplexPlan!T plan;
    private RealPacking!T packing;
    private size_t n;
    @disable this();

    /++
    Calculate table and scratch sizes without allocating any storage.

    Params:
        length = Proposed real sample count, including one.
    Returns: Allocation-free specification in complex elements. A zero length
        means the size or a required array is unrepresentable.
    +/
    static FftRealSpec!T requirements(size_t length) @safe pure nothrow @nogc
    {
        enum limit = size_t.max / Z.sizeof;
        if (length / 2 >= limit) return FftRealSpec!T.init;
        const inner = FftComplexPlan!T.requirements(length % 2 ? length : length / 2);
        if (!inner.length || (!(length % 2) && length / 4 > limit - inner.tableLength))
            return FftRealSpec!T.init;
        return FftRealSpec!T(length, inner);
    }

    /++
    Check whether a transform length is supported without allocating a plan.

    Params:
        length = Proposed number of real samples.
    Returns: Whether plan and scratch sizes are representable,
        without checking available memory.
    +/
    static bool supports(size_t length) @safe pure nothrow @nogc
    {
        return requirements(length).length != 0;
    }

    /++
    Create a reusable real transform plan.

    Params:
        length = Positive number of real samples, including one.
    Returns: A reusable plan with GC-owned tables for exactly length samples.
    Throws: FftException with FftStatus.unsupportedLength for zero or an
        unrepresentable length.
    +/
    this(size_t length) @safe
    {
        const layout = requirements(length);
        if (!layout.length) checkStatus(FftStatus.unsupportedLength);
        this(layout);
    }

    /++
    Create a plan and report an unsupported length through the result
    status.

    Params:
        length = Positive number of real samples, including one.
    Returns: An FftResult containing a real plan with GC-owned tables.
        Zero or unrepresentable lengths give FftStatus.unsupportedLength
        and a default plan without allocating tables.
    +/
    static FftResult!(FftRealPlan!T) tryCreate(size_t length) @safe pure nothrow
    {
        const layout = requirements(length);
        if (!layout.length)
            return typeof(return)(FftStatus.unsupportedLength, FftRealPlan!T.init);
        return typeof(return)(FftStatus.success, FftRealPlan!T(layout));
    }

    ///
    @safe pure nothrow unittest
    {
        auto result = FftRealPlan!double.tryCreate(7);
        assert(result.status == FftStatus.success && result.value.length == 7);
        assert(FftRealPlan!double.tryCreate(0).status == FftStatus.unsupportedLength);
    }

    private this(FftRealSpec!T layout) @safe pure nothrow
    {
        auto data = new Z[layout.tableLength];
        layout.initializeUnchecked(data);
        this(layout, data);
    }

    private this(FftRealSpec!T layout, return scope const(Z)[] data)
        @safe pure nothrow @nogc
    {
        n = layout.length;
        const offset = layout.inner.tableLength;
        plan = FftComplexPlan!T(layout.inner, data[0 .. offset]);
        packing.factors = data[offset .. layout.tableLength];
    }

    /// Returns: The number of time samples.
    @property size_t length() const @safe pure nothrow @nogc { return n; }

    /// Returns: This plan's pointer-free specification, independent of its tables.
    @property FftRealSpec!T spec() const @safe pure nothrow @nogc
    {
        return FftRealSpec!T(n, plan.spec);
    }

    /// Returns: Number of nonnegative bins, floor(n/2) + 1.
    @property size_t bins() const @safe pure nothrow @nogc { return n ? n / 2 + 1 : 0; }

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
    private void forward(scope const(T)[] input, scope Z[] spectrum, scope Z[] scratch)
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
        plan.run!false(pairs, scratch);
        packing.finish(spectrum);
    }

    /++ Params:
            spectrum = Exactly bins nonnegative frequencies, preserved. Imaginary
                parts at DC and even-length Nyquist are ignored.
            output = Exactly n real samples reconstructed with 1/n normalization.
            scratch = At least scratchLength complex values. The used prefix is overwritten.
        Returns: No value. All buffers remain caller-owned.
    +/
    private void inverse(scope const(Z)[] spectrum, scope T[] output, scope Z[] scratch)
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
        plan.run!true(pairs, scratch[n/2 .. $]);
        foreach (i, z; pairs)
        {
            output[2*i] = z.re;
            output[2*i+1] = z.im;
        }
    }
}

private template ScalarOf(S)
{
    static if (is(S == FftRealSpec!T, T) || is(S == FftComplexSpec!T, T))
        alias ScalarOf = T;
    else static assert(false, "Expected a native FFT layout");
}

// A table owner must provide the same backing storage for mutable setup
// and const execution. Construct it here so no existing slice is captured.
private struct Prepared(S, Owner, alias Factory = void)
{
    private alias Scalar = ScalarOf!S;
    private alias Z = Complex!Scalar;
    static if (is(S == FftComplexSpec!Scalar))
        private alias Plan = FftComplexPlan!Scalar;
    else
        private alias Plan = FftRealPlan!Scalar;

    /// Same length queries as the corresponding GC plan, independent of owner capacity.
    alias supports = Plan.supports;
    /// ditto
    alias requirements = Plan.requirements;

    private S description;
    private Owner tables;

    private FftStatus initialize(S spec)
    {
        import core.lifetime : move;
        static if (__traits(isTemplate, Factory))
            auto storage = Factory!Z(spec.tableLength);
        else
            auto storage = Owner(spec.tableLength);
        // End the borrow before moving the owner. Never cache a slice of
        // storage here: the plan borrows its own tables on each execution.
        {
            scope data = borrow(storage);
            if ((spec.tableLength && data.ptr is null) || !spec.initialize(data))
                return FftStatus.insufficientTables;
        }
        move(storage, tables);
        description = spec;
        return FftStatus.success;
    }

    /// Returns: A pointer-free copy of the layout.
    @property S spec() const @safe pure nothrow @nogc
    {
        return description;
    }

    /// Returns: Original sample count, or zero for a default plan.
    @property size_t length() const @safe pure nothrow @nogc { return description.length; }

    /// Returns: Number of bins in the result.
    @property size_t bins() const @safe pure nothrow @nogc { return description.bins; }

    /// Returns: Maximum scratch count in complex elements.
    @property size_t scratchLength() const @safe pure nothrow @nogc
    {
        return description.scratchLength;
    }

    /// Returns: Forward scratch count in complex elements.
    @property size_t forwardScratchLength() const @safe pure nothrow @nogc
    {
        return description.forwardScratchLength;
    }

    static if (is(S == FftComplexSpec!Scalar))
    {
        /// Complex input and output may be the same buffer.
        enum inPlace = true;

        /// Returns: Number of bins for a real input.
        @property size_t realBins() const @safe pure nothrow @nogc { return description.realBins; }

        /// Returns: Scratch count in complex elements for real transforms.
        @property size_t realScratchLength() const @safe pure nothrow @nogc
        {
            return description.realScratchLength;
        }

        /// Returns: Whether this plan supports a permutation-free transform pair.
        @property bool hasUnordered() const @safe pure nothrow @nogc
        {
            return Radix2!Scalar.supports(length);
        }

        /++
        Transform complex samples in place, keeping the kernel's bin order.

        Params:
            buffer = Exactly length samples overwritten with unscaled bins
                in kernel-specific order. Pair with ifftUnordered.
        Returns: True on success. Unsupported plans and wrong lengths
            return false without writing.
        +/
        bool fftUnordered(scope Z[] buffer) const @safe pure nothrow @nogc
        {
            if (!hasUnordered) return false;
            scope view = Plan(description, borrow(tables));
            return view.fftUnordered(buffer);
        }

        /++
        Invert the spectrum produced by `fftUnordered` and normalize the
        samples.

        Params:
            buffer = Exactly length bins in fftUnordered order overwritten
                with normalized samples in natural order.
        Returns: True on success. Unsupported plans and wrong lengths
            return false without writing.
        +/
        bool ifftUnordered(scope Z[] buffer) const @safe pure nothrow @nogc
        {
            if (!hasUnordered) return false;
            scope view = Plan(description, borrow(tables));
            return view.ifftUnordered(buffer);
        }
    }
}

private auto borrow(B)(return scope ref B b)
{
    import std.traits : isDynamicArray;
    static if (isDynamicArray!(typeof(b[]))) return b[];
    else
    {
        static assert(B.N == 1, "Expected a vector");
        return b.lightScope.field;
    }
}

private template PreparedType(alias Owner, Layout)
{
    import std.traits : isDynamicArray;
    alias Z = Complex!(ScalarOf!Layout);
    static if (is(Owner == void))
    {
        static if (is(Layout == FftRealSpec!(ScalarOf!Layout)))
            alias PreparedType = FftRealPlan!(ScalarOf!Layout);
        else alias PreparedType = FftComplexPlan!(ScalarOf!Layout);
    }
    else static if (__traits(isTemplate, Owner) && !is(Owner!Z))
    {
        alias Storage = typeof(Owner!Z(size_t.init));
        static assert(!isDynamicArray!Storage, "Expected an owning container");
        alias PreparedType = Prepared!(Layout, Storage, Owner);
    }
    else static if (__traits(isTemplate, Owner))
        alias PreparedType = Prepared!(Layout, Owner!Z);
    else
        alias PreparedType = Prepared!(Layout, Owner);
}

private FftStatus prepareInto(P, S)(ref P plan, S spec)
{
    if (!spec.length) return FftStatus.invalidPlan;
    static if (is(P == FftRealPlan!T, T) || is(P == FftComplexPlan!T, T))
    {
        plan = P(spec);
        return FftStatus.success;
    }
    else return plan.initialize(spec);
}

/++ Build a reusable plan with a chosen table owner.

Params:
    Owner = Storage type, type template, factory template or void (default GC array).
        For both real and complex transforms of precision T, a template
        receives Complex!T. The constructor or factory takes a complex
        element count. The owner must keep storage alive across moves and
        supported copies and expose mutable and const native slices via
        owner[] or a contiguous vector's owner.lightScope.field.
        Never use a borrowing adapter.
    S = Inferred native FftRealSpec or FftComplexSpec for float, double or real.
    spec = Transform requirements, including the requested length.
Returns: A real or complex plan matching spec. The default owner produces
    an FftRealPlan or FftComplexPlan. Custom owners retain the same operations
    and size queries. tryPrepareFft returns an FftResult with that plan on
    success, or a default plan and FftStatus.invalidPlan for a zero-length
    specification or FftStatus.insufficientTables for short storage.
    A valid specification may need zero table elements.
Throws: prepareFft throws FftException for an invalid specification or short
    storage. Both variants propagate exceptions from the owner.
+/
auto prepareFft(alias Owner = void, S)(S spec)
    if (is(Owner) || __traits(isTemplate, Owner))
{
    import std.traits : Unqual;
    alias Plan = PreparedType!(Owner, Unqual!S);
    auto plan = Plan.init;
    checkStatus(prepareInto(plan, spec));
    return plan;
}

/// ditto
auto tryPrepareFft(alias Owner = void, S)(S spec)
    if (is(Owner) || __traits(isTemplate, Owner))
{
    import std.traits : Unqual;
    alias Result = FftResult!(PreparedType!(Owner, Unqual!S));
    auto result = Result.init;
    result.status = prepareInto(result.value, spec);
    return result;
}

///
@safe pure nothrow unittest
{
    auto spec = FftRealPlan!double.requirements(8);
    auto result = tryPrepareFft(spec);
    assert(result.status == FftStatus.success);
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    auto bins = result.value.tryRfft(x);
    assert(bins.status == FftStatus.success && bins.value[0] == Sample(36, 0));
}

private size_t totalWorkspace(T)(size_t tables, size_t scratch) @safe pure nothrow @nogc
{
    return scratch > size_t.max / (Complex!T).sizeof - tables
        ? size_t.max : tables + scratch;
}

/++
Size the workspace for a one-off complex transform in either direction.

Params:
    T = float, double or real.
    n = Positive number of complex samples.
Returns: Combined table and scratch count in Complex!T elements
    for fftInto or ifftInto. A singleton needs zero. Invalid or overflowing
    lengths return size_t.max.
+/
size_t fftWorkspaceLength(T)(size_t n) @safe pure nothrow @nogc
    if (scalar!T)
{
    const spec = FftComplexPlan!T.requirements(n);
    if (!spec.length) return size_t.max;
    return totalWorkspace!T(spec.tableLength, spec.forwardScratchLength);
}

/++
Size the workspace for a one-off real forward transform.

Params:
    T = float, double or real.
    n = Original positive real sample count.
Returns: Combined table and scratch count in Complex!T elements
    for rfftInto. A singleton needs zero. Invalid or overflowing
    lengths return size_t.max.
+/
size_t rfftWorkspaceLength(T)(size_t n) @safe pure nothrow @nogc
    if (scalar!T)
{
    const spec = FftRealPlan!T.requirements(n);
    if (!spec.length) return size_t.max;
    return totalWorkspace!T(spec.tableLength, spec.forwardScratchLength);
}

/++
Size the workspace for a one-off real inverse using the original sample
count.

Params:
    T = float, double or real.
    n = Original positive real sample count.
Returns: Combined table and scratch count in Complex!T elements
    for irfftInto. A singleton needs zero. Invalid or overflowing
    lengths return size_t.max.
+/
size_t irfftWorkspaceLength(T)(size_t n) @safe pure nothrow @nogc
    if (scalar!T)
{
    const spec = FftRealPlan!T.requirements(n);
    if (!spec.length) return size_t.max;
    return totalWorkspace!T(spec.tableLength, spec.scratchLength);
}

private FftStatus oneOffComplex(bool inverse, T)(scope const(Complex!T)[] input,
    scope Complex!T[] output, scope Complex!T[] work) @safe pure nothrow @nogc
{
    const spec = FftComplexPlan!T.requirements(input.length);
    if (!spec.length) return FftStatus.unsupportedLength;
    if (output.length != input.length) return FftStatus.lengthMismatch;
    const count = totalWorkspace!T(spec.tableLength, spec.scratchLength);
    if (count == size_t.max) return FftStatus.unsupportedLength;
    if (work.length < count) return FftStatus.insufficientWorkspace;
    if (!disjoint(work, input) ||
        !disjoint(work, output) || (input.ptr !is output.ptr && !disjoint(input, output)))
        return FftStatus.overlap;
    auto tables = work[0 .. spec.tableLength];
    spec.initializeUnchecked(tables);
    if (input.ptr !is output.ptr) output[] = input[];
    scope view = FftComplexPlan!T(spec, tables);
    view.run!inverse(output, work[spec.tableLength .. count]);
    return FftStatus.success;
}

private FftStatus complexInto(bool inverse, T, P)(ref const P plan,
    scope const(Complex!T)[] input, scope Complex!T[] output, scope Complex!T[] scratch)
{
    if (!plan.length) return FftStatus.invalidPlan;
    if (input.length != plan.length || output.length != plan.length)
        return FftStatus.lengthMismatch;
    if (scratch.length < plan.scratchLength) return FftStatus.insufficientWorkspace;
    if (!disjoint(input, scratch) || !disjoint(output, scratch)) return FftStatus.overlap;
    if (input.ptr !is output.ptr && !disjoint(input, output)) return FftStatus.overlap;
    static if (externalPlan!(P, T))
        return plan.execute!inverse(input, output);
    else
    {
        if (input.ptr !is output.ptr) output[] = input[];
        static if (is(P == FftComplexPlan!T)) plan.run!inverse(output, scratch);
        else
        {
            scope view = FftComplexPlan!T(plan.spec, borrow(plan.tables));
            view.run!inverse(output, scratch);
        }
    }
    return FftStatus.success;
}

private enum externalPlan(P, T) = is(P : ExternalPlan!(T, B, R), B, bool R);
private enum complexCapable(P, T) = scalar!T && (is(P == FftComplexPlan!T) ||
    is(P : ExternalPlan!(T, B, false), B) ||
    is(P : Prepared!(FftComplexSpec!T, O, F), O, alias F));
private enum realCapable(P, T) = scalar!T && (complexCapable!(P, T) ||
    is(P : ExternalPlan!(T, B, true), B) ||
    is(P == FftRealPlan!T) || is(P : Prepared!(FftRealSpec!T, O, F), O, alias F));

private size_t realWork(bool inverse, P)(ref const P plan) @safe pure nothrow @nogc
{
    static if (__traits(hasMember, P, "realScratchLength")) return plan.realScratchLength;
    else static if (inverse) return plan.scratchLength;
    else return plan.forwardScratchLength;
}

private enum localWorkspaceBytes = 32 * 1024;

private FftResult!(O[]) dynamicResult(alias execute, O, P, I)(
    ref const P plan, scope const(I)[] input, size_t expected, size_t count)
{
    if (!plan.length) return typeof(return)(FftStatus.invalidPlan);
    if (input.length != expected) return typeof(return)(FftStatus.lengthMismatch);
    static if (is(I == O) && P.inPlace)
    {
        // Complex transforms can run in place on a single copy of the input.
        assert(expected == count);
        auto output = input.dup;
        const status = execute(plan, output, output);
    }
    else
    {
        auto output = new O[count];
        const status = execute(plan, input, output);
    }
    return typeof(return)(status, status == FftStatus.success ? output : null);
}

// Keep full-sized arrays in the caller's return slot. Returning a nested
// FftResult here can require additional copies of the entire transform.
private FftStatus preparedFixedInto(alias execute, T, size_t N, P, I, O)(
    ref const P plan, scope const(I)[] input, scope O[] output)
{
    if (!plan.length) return FftStatus.invalidPlan;
    if (plan.length != N) return FftStatus.lengthMismatch;
    static if (externalPlan!(P, T))
        enum count = is(I == O) ? 0 : P.realWorkspace(N);
    else
    {
        enum spec = P.requirements(N);
        static if (complexCapable!(P, T) && (is(I == T) || is(O == T)))
            enum count = spec.realScratchLength;
        else static if (is(I == T))
            enum count = spec.forwardScratchLength;
        else
            enum count = spec.scratchLength;
    }
    static if (count <= localWorkspaceBytes / Complex!T.sizeof)
        Complex!T[count] work;
    else
        auto work = new Complex!T[count];
    return execute(plan, input, output, work[]);
}

private FftStatus fixedInto(alias execute, T, size_t count, I, O)(
    scope const(I)[] input, scope O[] output) @safe pure nothrow
{
    static assert(count != size_t.max, "Unsupported FFT length");
    static if (count <= localWorkspaceBytes / Complex!T.sizeof)
        Complex!T[count] work;
    else
        auto work = new Complex!T[count];
    return execute(input, output, work[]);
}

private FftResult!(O[]) allocateTransform(alias execute, T, I, O, A)(ref A allocator,
    scope const(I)[] input, size_t length, size_t count)
{
    import std.experimental.allocator : makeArray, dispose;

    auto output = allocator.makeArray!O(length);
    bool keep;
    scope(exit) if (!keep && output.length) allocator.dispose(output);
    if (output.length != length) return typeof(return)(FftStatus.insufficientStorage);

    {
        Complex!T[] workspace;
        if (count) workspace = allocator.makeArray!(Complex!T)(count);
        scope(exit) if (workspace.length) allocator.dispose(workspace);
        if (workspace.length != count) return typeof(return)(FftStatus.insufficientWorkspace);

        const status = execute(input, output, workspace);
        if (status != FftStatus.success) return typeof(return)(status);
    }
    keep = true;
    return typeof(return)(FftStatus.success, output);
}

private auto workspace(T)(size_t count) @safe pure nothrow
{
    return count ? new Complex!T[count] : null;
}

/++
Write the complex spectrum into an existing buffer.

This one-off call computes its own coefficients. Supply the temporary
storage explicitly.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N complex samples, preserved unless used as output.
    output = Exactly N unscaled bins, DC first. May equal input exactly.
    W = Inferred mutable complex array type or typeof(null).
    workspace = Disjoint workspace of at least fftWorkspaceLength!T(N)
        complex elements. Holds temporary coefficients and scratch.
Returns: `fftInto` returns `void`. `tryFftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `fftInto` throws `FftException` on validation failure.
+/
void fftInto(T, W)(scope const(Complex!T)[] input, scope Complex!T[] output,
    scope auto ref W workspace) @safe pure
    if (scalar!T && is(W : Complex!T[]))
{
    checkStatus(tryFftInto(input, output, workspace));
}

/// ditto
FftStatus tryFftInto(T, W)(scope const(Complex!T)[] input, scope Complex!T[] output,
    scope auto ref W workspace) @safe pure nothrow @nogc
    if (scalar!T && is(W : Complex!T[]))
{
    scope Complex!T[] work = workspace;
    return oneOffComplex!false(input, output, work);
}

/++
Write the complex spectrum into an existing buffer.

This one-off call computes its own coefficients. The GC supplies temporary
storage when needed.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N complex samples, preserved unless used as output.
    output = Exactly N unscaled bins, DC first. May equal input exactly.
Returns: `fftInto` returns `void`. `tryFftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `fftInto` throws `FftException` on validation failure.
+/
void fftInto(T)(scope const(Complex!T)[] input, scope Complex!T[] output) @safe pure
    if (scalar!T)
{
    checkStatus(tryFftInto(input, output));
}

/// ditto
FftStatus tryFftInto(T)(scope const(Complex!T)[] input, scope Complex!T[] output) @safe pure nothrow
    if (scalar!T)
{
    const count = fftWorkspaceLength!T(input.length);
    if (count == size_t.max) return FftStatus.unsupportedLength;
    if (input.length != output.length) return FftStatus.lengthMismatch;
    return tryFftInto(input, output, workspace!T(count));
}

/++
Write the complex spectrum into an existing buffer.

Reuse the plan's coefficients. Supply the temporary storage explicitly.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N complex samples, preserved unless used as output.
    output = Destination for N unscaled bins, DC first. May equal input
        exactly when the plan supports inPlace.
    W = Inferred mutable complex array type or typeof(null).
    scratch = Disjoint complex workspace of at least scratchLength.
        Pass null for zero available elements.
Returns: `fftInto` returns `void`. `tryFftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `fftInto` throws `FftException` on validation failure.
    Both calls propagate external kernel exceptions. A failing kernel
    may already have written to the destination.
+/
void fftInto(T, W, P)(ref const P plan, scope const(Complex!T)[] input,
    scope Complex!T[] output, scope auto ref W scratch)
    if (complexCapable!(P, T) && is(W : Complex!T[]))
{
    checkStatus(tryFftInto(plan, input, output, scratch));
}

/// ditto
FftStatus tryFftInto(T, W, P)(ref const P plan, scope const(Complex!T)[] input,
    scope Complex!T[] output, scope auto ref W scratch)
    if (complexCapable!(P, T) && is(W : Complex!T[]))
{
    return complexInto!(false, T)(plan, input, output, scratch);
}

///
@safe unittest
{
    auto plan = FftComplexPlan!double(7);
    Sample[7] x, bins, scratch;
    x[] = Sample(0, 0);
    x[0] = Sample(1, 0);
    assert(plan.tryFftInto(x, bins, scratch) == FftStatus.success);
    foreach (v; bins) assert(v == Sample(1, 0));
    assert(plan.tryIfftInto(bins, bins, scratch) == FftStatus.success);
}

/++
Write the complex spectrum into an existing buffer.

Reuse the plan's coefficients. The GC supplies temporary storage when
needed.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N complex samples, preserved unless used as output.
    output = Destination for N unscaled bins, DC first. May equal input
        exactly when the plan supports inPlace.
Returns: `fftInto` returns `void`. `tryFftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `fftInto` throws `FftException` on validation failure.
    Both calls propagate external kernel exceptions. A failing kernel
    may already have written to the destination.
+/
void fftInto(T, P)(ref const P plan, scope const(Complex!T)[] input,
    scope Complex!T[] output)
    if (complexCapable!(P, T))
{
    checkStatus(tryFftInto(plan, input, output));
}

/// ditto
FftStatus tryFftInto(T, P)(ref const P plan, scope const(Complex!T)[] input,
    scope Complex!T[] output)
    if (complexCapable!(P, T))
{
    if (!plan.length) return FftStatus.invalidPlan;
    if (input.length != plan.length || output.length != plan.length)
        return FftStatus.lengthMismatch;
    return tryFftInto(plan, input, output, workspace!T(plan.scratchLength));
}

/++
Compute the complex spectrum with a prepared plan.

The result is a new garbage-collected array. The first bin is the sum of the
samples. Use `ifft` to recover the input.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N complex samples, preserved.
Returns: `Complex!T[]` containing N unscaled bins, DC first.
    tryFft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: fft throws FftException for an invalid plan or input length.
    Both calls propagate exceptions from an external kernel.
+/
Complex!T[] fft(T, P)(ref const P plan, scope const(Complex!T)[] input)
    if (complexCapable!(P, T))
{
    return tryFft(plan, input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryFft(T, P)(ref const P plan, scope const(Complex!T)[] input)
    if (complexCapable!(P, T))
{
    return dynamicResult!(tryFftInto, Complex!T)(plan, input, plan.length, plan.length);
}

/++
Compute the complex spectrum with a prepared plan.

The result has a fixed length known at compile time. The first bin is the
sum of the samples. Use `ifft` to recover the input.

Params:
    P = Prepared complex plan type.
    T = Sample component type (`float`, `double` or `real`).
    N = Positive transform length inferred from the input.
    plan = Reusable plan for exactly N samples.
    input = Preserved N complex samples.
Returns: `Complex!T[N]` containing N unscaled complex bins, DC first.
    Scratch above 32 KiB uses the GC.
    tryFft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: fft throws FftException if the plan length differs from N.
    Both calls propagate exceptions from an external kernel.
+/
auto fft(T, P, size_t N)(ref const P plan, scope auto ref const(Complex!T)[N] input)
    if (complexCapable!(P, T) && N > 0)
{
    Complex!T[N] result;
    checkStatus(preparedFixedInto!(tryFftInto, T, N)(plan, input[], result[]));
    return result;
}

/// ditto
FftResult!(Complex!T[N]) tryFft(T, P, size_t N)(ref const P plan, scope auto ref const(Complex!T)[N] input)
    if (complexCapable!(P, T) && N > 0)
{
    typeof(return) result;
    result.status = preparedFixedInto!(tryFftInto, T, N)(plan, input[], result.value[]);
    return result;
}

/++
Compute the complex spectrum.

The result is a new garbage-collected array. The first bin is the sum of the
samples. Use `ifft` to recover the input.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N complex samples, preserved. N must be positive.
Returns: `Complex!T[]` containing N unscaled bins, DC first.
    tryFft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: fft throws FftException for unsupported lengths.
+/
Complex!T[] fft(T)(scope const(Complex!T)[] input) @safe
    if (scalar!T)
{
    return tryFft(input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryFft(T)(scope const(Complex!T)[] input) @safe pure nothrow
    if (scalar!T)
{
    alias Plan = FftComplexPlan!T;
    const spec = Plan.requirements(input.length);
    if (!spec.length) return typeof(return)(FftStatus.unsupportedLength);
    auto plan = Plan(spec);
    return tryFft(plan, input);
}

/++
Compute the complex spectrum.

The result has a fixed length known at compile time. The first bin is the
sum of the samples. Use `ifft` to recover the input.

Params:
    T = Sample component type (`float`, `double` or `real`).
    N = Positive sample count inferred from the array.
    input = N complex samples, preserved.
Returns: `Complex!T[N]` containing N unscaled complex bins, DC first.
    Temporary storage above 32 KiB uses the GC.
    tryFft wraps the array in an FftResult with FftStatus.success.
    Unsupported lengths are rejected at compile time.
+/
auto fft(T, size_t N)(scope auto ref const(Complex!T)[N] input) @safe pure nothrow
    if (scalar!T && N > 0)
{
    Complex!T[N] result;
    const status = fixedInto!(tryFftInto, T, fftWorkspaceLength!T(N))(input[], result[]);
    assert(status == FftStatus.success);
    return result;
}

/// ditto
FftResult!(Complex!T[N]) tryFft(T, size_t N)(scope auto ref const(Complex!T)[N] input) @safe pure nothrow
    if (scalar!T && N > 0)
{
    typeof(return) result;
    result.status = fixedInto!(tryFftInto, T, fftWorkspaceLength!T(N))(input[], result.value[]);
    return result;
}

/++
Compute the complex spectrum.

The first bin is the sum of the samples. Use `ifft` to recover the input.

Params:
    A = Phobos-compatible allocator type.
    T = Sample component type (`float`, `double` or `real`).
    allocator = Supplies the result and temporary storage. Dispose the
        returned array with this allocator before it goes out of scope.
    input = N complex samples, preserved.
Returns: Native array of N unscaled complex bins. Dispose it with allocator.
    tryMakeFft returns an FftResult with that array or a failure status and null.
    Short result and workspace allocations report insufficientStorage and
    insufficientWorkspace respectively. Temporary storage is released before return.
Throws: makeFft throws FftException for invalid arguments or short allocations.
    Both variants propagate exceptions from allocator.
+/
Complex!T[] makeFft(A, T)(ref A allocator, scope const(Complex!T)[] input)
    if (scalar!T)
{
    return tryMakeFft(allocator, input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryMakeFft(A, T)(ref A allocator, scope const(Complex!T)[] input)
    if (scalar!T)
{
    const count = fftWorkspaceLength!T(input.length);
    if (count == size_t.max) return typeof(return)(FftStatus.unsupportedLength);
    alias Z = Complex!T;
    return allocateTransform!(tryFftInto, T, Z, Z)(allocator, input, input.length, count);
}

/++
Compute the complex spectrum with a prepared plan.

The first bin is the sum of the samples. Use `ifft` to recover the input.

Params:
    P = Prepared complex plan type.
    plan = Reusable plan for the original sample count.
    A = Phobos-compatible allocator type.
    T = Sample component type (`float`, `double` or `real`).
    allocator = Supplies the result and temporary storage. Dispose the
        returned array with this allocator before it goes out of scope.
    input = N complex samples, preserved.
Returns: Native array of N unscaled complex bins. Dispose it with allocator.
    tryMakeFft returns an FftResult with that array or a failure status and null.
    Short result and workspace allocations report insufficientStorage and
    insufficientWorkspace respectively. Temporary storage is released before return.
Throws: makeFft throws FftException for invalid arguments or short allocations.
    Both calls propagate exceptions from the allocator or external kernel.
+/
Complex!T[] makeFft(P, A, T)(ref const P plan, ref A allocator,
    scope const(Complex!T)[] input)
    if (complexCapable!(P, T))
{
    return tryMakeFft(plan, allocator, input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryMakeFft(P, A, T)(ref const P plan, ref A allocator,
    scope const(Complex!T)[] input)
    if (complexCapable!(P, T))
{
    const n = plan.length;
    if (!n) return typeof(return)(FftStatus.invalidPlan);
    if (input.length != n) return typeof(return)(FftStatus.lengthMismatch);
    FftStatus execute(scope const(Complex!T)[] x, scope Complex!T[] y, scope Complex!T[] w)
    {
        return tryFftInto(plan, x, y, w);
    }
    return allocateTransform!(execute, T, Complex!T, Complex!T)(allocator, input,
        n, plan.scratchLength);
}

/++
Write the complex signal into an existing buffer.

This one-off call computes its own coefficients. Supply the temporary
storage explicitly.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N bins in natural order, preserved unless used as output.
    output = Exactly N normalized complex samples. May equal input exactly.
    W = Inferred mutable complex array type or typeof(null).
    workspace = Disjoint workspace of at least fftWorkspaceLength!T(N)
        complex elements. Holds temporary coefficients and scratch.
Returns: `ifftInto` returns `void`. `tryIfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `ifftInto` throws `FftException` on validation failure.
+/
void ifftInto(T, W)(scope const(Complex!T)[] input, scope Complex!T[] output,
    scope auto ref W workspace) @safe pure
    if (scalar!T && is(W : Complex!T[]))
{
    checkStatus(tryIfftInto(input, output, workspace));
}

/// ditto
FftStatus tryIfftInto(T, W)(scope const(Complex!T)[] input, scope Complex!T[] output,
    scope auto ref W workspace) @safe pure nothrow @nogc
    if (scalar!T && is(W : Complex!T[]))
{
    scope Complex!T[] work = workspace;
    return oneOffComplex!true(input, output, work);
}

/++
Write the complex signal into an existing buffer.

This one-off call computes its own coefficients. The GC supplies temporary
storage when needed.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N bins in natural order, preserved unless used as output.
    output = Exactly N normalized complex samples. May equal input exactly.
Returns: `ifftInto` returns `void`. `tryIfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `ifftInto` throws `FftException` on validation failure.
+/
void ifftInto(T)(scope const(Complex!T)[] input, scope Complex!T[] output) @safe pure
    if (scalar!T)
{
    checkStatus(tryIfftInto(input, output));
}

/// ditto
FftStatus tryIfftInto(T)(scope const(Complex!T)[] input, scope Complex!T[] output) @safe pure nothrow
    if (scalar!T)
{
    const count = fftWorkspaceLength!T(input.length);
    if (count == size_t.max) return FftStatus.unsupportedLength;
    if (input.length != output.length) return FftStatus.lengthMismatch;
    return tryIfftInto(input, output, workspace!T(count));
}

/++
Write the complex signal into an existing buffer.

Reuse the plan's coefficients. Supply the temporary storage explicitly.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N bins in natural order, preserved unless used as output.
    output = Destination for N normalized complex samples. May equal input
        exactly when the plan supports inPlace.
    W = Inferred mutable complex array type or typeof(null).
    scratch = Disjoint complex workspace of at least scratchLength.
        Pass null for zero available elements.
Returns: `ifftInto` returns `void`. `tryIfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `ifftInto` throws `FftException` on validation failure.
    Both calls propagate external kernel exceptions. A failing kernel
    may already have written to the destination.
+/
void ifftInto(T, W, P)(ref const P plan, scope const(Complex!T)[] input,
    scope Complex!T[] output, scope auto ref W scratch)
    if (complexCapable!(P, T) && is(W : Complex!T[]))
{
    checkStatus(tryIfftInto(plan, input, output, scratch));
}

/// ditto
FftStatus tryIfftInto(T, W, P)(ref const P plan, scope const(Complex!T)[] input,
    scope Complex!T[] output, scope auto ref W scratch)
    if (complexCapable!(P, T) && is(W : Complex!T[]))
{
    return complexInto!(true, T)(plan, input, output, scratch);
}

/++
Write the complex signal into an existing buffer.

Reuse the plan's coefficients. The GC supplies temporary storage when
needed.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N bins in natural order, preserved unless used as output.
    output = Destination for N normalized complex samples. May equal input
        exactly when the plan supports inPlace.
Returns: `ifftInto` returns `void`. `tryIfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `ifftInto` throws `FftException` on validation failure.
    Both calls propagate external kernel exceptions. A failing kernel
    may already have written to the destination.
+/
void ifftInto(T, P)(ref const P plan, scope const(Complex!T)[] input,
    scope Complex!T[] output)
    if (complexCapable!(P, T))
{
    checkStatus(tryIfftInto(plan, input, output));
}

/// ditto
FftStatus tryIfftInto(T, P)(ref const P plan, scope const(Complex!T)[] input,
    scope Complex!T[] output)
    if (complexCapable!(P, T))
{
    if (!plan.length) return FftStatus.invalidPlan;
    if (input.length != plan.length || output.length != plan.length)
        return FftStatus.lengthMismatch;
    return tryIfftInto(plan, input, output, workspace!T(plan.scratchLength));
}

/++
Reconstruct the complex signal with a prepared plan.

The result is a new garbage-collected array. The inverse divides by the
sample count, so no further scaling is needed.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N bins in natural order, preserved.
Returns: `Complex!T[]` containing N normalized complex samples.
    tryIfft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: ifft throws FftException for an invalid plan or input length.
    Both calls propagate exceptions from an external kernel.
+/
Complex!T[] ifft(T, P)(ref const P plan, scope const(Complex!T)[] input)
    if (complexCapable!(P, T))
{
    return tryIfft(plan, input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryIfft(T, P)(ref const P plan, scope const(Complex!T)[] input)
    if (complexCapable!(P, T))
{
    return dynamicResult!(tryIfftInto, Complex!T)(plan, input, plan.length, plan.length);
}

/++
Reconstruct the complex signal with a prepared plan.

The result has a fixed length known at compile time. The inverse divides by
the sample count, so no further scaling is needed.

Params:
    P = Prepared complex plan type.
    T = Sample component type (`float`, `double` or `real`).
    N = Positive transform length inferred from the input.
    plan = Reusable plan for exactly N samples.
    input = Preserved N complex bins.
Returns: `Complex!T[N]` containing N normalized samples.
    Scratch above 32 KiB uses the GC.
    tryIfft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: ifft throws FftException if the plan length differs from N.
    Both calls propagate exceptions from an external kernel.
+/
auto ifft(T, P, size_t N)(ref const P plan, scope auto ref const(Complex!T)[N] input)
    if (complexCapable!(P, T) && N > 0)
{
    Complex!T[N] result;
    checkStatus(preparedFixedInto!(tryIfftInto, T, N)(plan, input[], result[]));
    return result;
}

/// ditto
FftResult!(Complex!T[N]) tryIfft(T, P, size_t N)(ref const P plan, scope auto ref const(Complex!T)[N] input)
    if (complexCapable!(P, T) && N > 0)
{
    typeof(return) result;
    result.status = preparedFixedInto!(tryIfftInto, T, N)(plan, input[], result.value[]);
    return result;
}

/++
Reconstruct the complex signal.

The result is a new garbage-collected array. The inverse divides by the
sample count, so no further scaling is needed.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N bins in natural order, preserved. N must be positive.
Returns: `Complex!T[]` containing N normalized complex samples.
    tryIfft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: ifft throws FftException for unsupported lengths.
+/
Complex!T[] ifft(T)(scope const(Complex!T)[] input) @safe
    if (scalar!T)
{
    return tryIfft(input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryIfft(T)(scope const(Complex!T)[] input) @safe pure nothrow
    if (scalar!T)
{
    alias Plan = FftComplexPlan!T;
    const spec = Plan.requirements(input.length);
    if (!spec.length) return typeof(return)(FftStatus.unsupportedLength);
    auto plan = Plan(spec);
    return tryIfft(plan, input);
}

/++
Reconstruct the complex signal.

The result has a fixed length known at compile time. The inverse divides by
the sample count, so no further scaling is needed.

Params:
    T = Sample component type (`float`, `double` or `real`).
    N = Positive bin count inferred from the array.
    input = N complex bins in natural order, preserved.
Returns: `Complex!T[N]` containing N normalized complex samples.
    Temporary storage above 32 KiB uses the GC.
    tryIfft wraps the array in an FftResult with FftStatus.success.
    Unsupported lengths are rejected at compile time.
+/
auto ifft(T, size_t N)(scope auto ref const(Complex!T)[N] input) @safe pure nothrow
    if (scalar!T && N > 0)
{
    Complex!T[N] result;
    const status = fixedInto!(tryIfftInto, T, fftWorkspaceLength!T(N))(input[], result[]);
    assert(status == FftStatus.success);
    return result;
}

/// ditto
FftResult!(Complex!T[N]) tryIfft(T, size_t N)(scope auto ref const(Complex!T)[N] input) @safe pure nothrow
    if (scalar!T && N > 0)
{
    typeof(return) result;
    result.status = fixedInto!(tryIfftInto, T, fftWorkspaceLength!T(N))(input[], result.value[]);
    return result;
}

/++
Reconstruct the complex signal.

The inverse divides by the sample count, so no further scaling is needed.

Params:
    A = Phobos-compatible allocator type.
    T = Sample component type (`float`, `double` or `real`).
    allocator = Supplies the result and temporary storage. Dispose the
        returned array with this allocator before it goes out of scope.
    input = N natural-order bins, preserved.
Returns: Native array of N normalized complex samples. Dispose it with allocator.
    tryMakeIfft returns an FftResult with that array or a failure status and null.
    Short result and workspace allocations report insufficientStorage and
    insufficientWorkspace respectively. Temporary storage is released before return.
Throws: makeIfft throws FftException for invalid arguments or short allocations.
    Both variants propagate exceptions from allocator.
+/
Complex!T[] makeIfft(A, T)(ref A allocator, scope const(Complex!T)[] input)
    if (scalar!T)
{
    return tryMakeIfft(allocator, input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryMakeIfft(A, T)(ref A allocator, scope const(Complex!T)[] input)
    if (scalar!T)
{
    const count = fftWorkspaceLength!T(input.length);
    if (count == size_t.max) return typeof(return)(FftStatus.unsupportedLength);
    alias Z = Complex!T;
    return allocateTransform!(tryIfftInto, T, Z, Z)(allocator, input, input.length, count);
}

/++
Reconstruct the complex signal with a prepared plan.

The inverse divides by the sample count, so no further scaling is needed.

Params:
    P = Prepared complex plan type.
    plan = Reusable plan for the original sample count.
    A = Phobos-compatible allocator type.
    T = Sample component type (`float`, `double` or `real`).
    allocator = Supplies the result and temporary storage. Dispose the
        returned array with this allocator before it goes out of scope.
    input = N natural-order bins, preserved.
Returns: Native array of N normalized complex samples. Dispose it with allocator.
    tryMakeIfft returns an FftResult with that array or a failure status and null.
    Short result and workspace allocations report insufficientStorage and
    insufficientWorkspace respectively. Temporary storage is released before return.
Throws: makeIfft throws FftException for invalid arguments or short allocations.
    Both calls propagate exceptions from the allocator or external kernel.
+/
Complex!T[] makeIfft(P, A, T)(ref const P plan, ref A allocator,
    scope const(Complex!T)[] input)
    if (complexCapable!(P, T))
{
    return tryMakeIfft(plan, allocator, input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryMakeIfft(P, A, T)(ref const P plan, ref A allocator,
    scope const(Complex!T)[] input)
    if (complexCapable!(P, T))
{
    const n = plan.length;
    if (!n) return typeof(return)(FftStatus.invalidPlan);
    if (input.length != n) return typeof(return)(FftStatus.lengthMismatch);
    FftStatus execute(scope const(Complex!T)[] x, scope Complex!T[] y, scope Complex!T[] w)
    {
        return tryIfftInto(plan, x, y, w);
    }
    return allocateTransform!(execute, T, Complex!T, Complex!T)(allocator, input,
        n, plan.scratchLength);
}

/++
Write the half spectrum of a real signal into an existing buffer.

This one-off call computes its own coefficients. Supply the temporary
storage explicitly.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N real samples, preserved.
    output = Exactly N / 2 + 1 unscaled complex bins. Disjoint from input.
    W = Inferred mutable complex array type or typeof(null).
    workspace = Disjoint workspace of at least rfftWorkspaceLength!T(N)
        complex elements. Holds temporary coefficients and scratch.
Returns: `rfftInto` returns `void`. `tryRfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `rfftInto` throws `FftException` on validation failure.
+/
void rfftInto(T, W)(scope const(T)[] input, scope Complex!T[] output,
    scope auto ref W workspace) @safe pure
    if (scalar!T && is(W : Complex!T[]))
{
    checkStatus(tryRfftInto(input, output, workspace));
}

/// ditto
FftStatus tryRfftInto(T, W)(scope const(T)[] input, scope Complex!T[] output,
    scope auto ref W workspace) @safe pure nothrow @nogc
    if (scalar!T && is(W : Complex!T[]))
{
    scope Complex!T[] work = workspace;
    const spec = FftRealPlan!T.requirements(input.length);
    if (!spec.length) return FftStatus.unsupportedLength;
    if (output.length != input.length / 2 + 1) return FftStatus.lengthMismatch;
    const count = totalWorkspace!T(spec.tableLength, spec.forwardScratchLength);
    if (count == size_t.max) return FftStatus.unsupportedLength;
    if (work.length < count) return FftStatus.insufficientWorkspace;
    if (!disjoint(input, output) ||
        !disjoint(work, input) || !disjoint(work, output)) return FftStatus.overlap;
    auto tables = work[0 .. spec.tableLength];
    spec.initializeUnchecked(tables);
    scope view = FftRealPlan!T(spec, tables);
    view.forward(input, output, work[spec.tableLength .. count]);
    return FftStatus.success;
}

///
@safe pure nothrow @nogc unittest
{
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    Sample[5] bins;
    Sample[rfftWorkspaceLength!double(8)] work;
    assert(tryRfftInto(x, bins, work) == FftStatus.success);
    assert(bins[0] == Sample(36, 0));
}

/++
Write the half spectrum of a real signal into an existing buffer.

This one-off call computes its own coefficients. The GC supplies temporary
storage when needed.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N real samples, preserved.
    output = Exactly N / 2 + 1 unscaled complex bins. Disjoint from input.
Returns: `rfftInto` returns `void`. `tryRfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `rfftInto` throws `FftException` on validation failure.
+/
void rfftInto(T)(scope const(T)[] input, scope Complex!T[] output) @safe pure
    if (scalar!T)
{
    checkStatus(tryRfftInto(input, output));
}

/// ditto
FftStatus tryRfftInto(T)(scope const(T)[] input, scope Complex!T[] output) @safe pure nothrow
    if (scalar!T)
{
    const count = rfftWorkspaceLength!T(input.length);
    if (count == size_t.max) return FftStatus.unsupportedLength;
    if (output.length != input.length / 2 + 1) return FftStatus.lengthMismatch;
    return tryRfftInto(input, output, workspace!T(count));
}

/++
Write the half spectrum of a real signal into an existing buffer.

Reuse the plan's coefficients. Supply the temporary storage explicitly.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared real or complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N real samples, preserved.
    output = Destination for N / 2 + 1 unscaled bins. Disjoint from input.
    W = Inferred mutable complex array type or typeof(null).
    scratch = Disjoint complex workspace of at least forwardScratchLength on
        a real plan or realScratchLength on a complex plan.
        Pass null for zero available elements.
Returns: `rfftInto` returns `void`. `tryRfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `rfftInto` throws `FftException` on validation failure.
    Both calls propagate external kernel exceptions. The real adapter
    runs the kernel in scratch and copies the result to the destination
    only after the kernel succeeds.
+/
void rfftInto(P, T, W)(ref const P plan, scope const(T)[] input,
    scope Complex!T[] output, scope auto ref W scratch)
    if (realCapable!(P, T) && is(W : Complex!T[]))
{
    checkStatus(tryRfftInto(plan, input, output, scratch));
}

/// ditto
FftStatus tryRfftInto(P, T, W)(ref const P plan, scope const(T)[] input,
    scope Complex!T[] output, scope auto ref W scratch)
    if (realCapable!(P, T) && is(W : Complex!T[]))
{
    scope Complex!T[] work = scratch;
    if (!plan.length) return FftStatus.invalidPlan;
    if (input.length != plan.length || output.length != plan.length / 2 + 1)
        return FftStatus.lengthMismatch;
    if (work.length < realWork!false(plan)) return FftStatus.insufficientWorkspace;
    if (!disjoint(input, output) || !disjoint(input, work) || !disjoint(output, work))
        return FftStatus.overlap;
    static if (is(P == FftComplexPlan!T) || externalPlan!(P, T)) plan.forwardReal(input, output, work);
    else static if (is(P == FftRealPlan!T)) plan.forward(input, output, work);
    else static if (complexCapable!(P, T))
    {
        scope view = FftComplexPlan!T(plan.spec, borrow(plan.tables));
        view.forwardReal(input, output, work);
    }
    else
    {
        scope view = FftRealPlan!T(plan.spec, borrow(plan.tables));
        view.forward(input, output, work);
    }
    return FftStatus.success;
}

///
@safe unittest
{
    auto plan = FftRealPlan!double(6);
    double[6] x = [1, 0, 1, 0, 1, 0];
    auto bins = new Sample[plan.bins];
    auto scratch = new Sample[plan.scratchLength];
    assert(plan.tryRfftInto(x, bins, scratch) == FftStatus.success);
    assert(bins[3] == Sample(3, 0));
    assert(plan.tryIrfftInto(bins, x, scratch) == FftStatus.success);
    assert(x[] == [1.0, 0, 1, 0, 1, 0]);
}

/++
Write the half spectrum of a real signal into an existing buffer.

Reuse the plan's coefficients. The GC supplies temporary storage when
needed.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared real or complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N real samples, preserved.
    output = Destination for N / 2 + 1 unscaled bins. Disjoint from input.
Returns: `rfftInto` returns `void`. `tryRfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `rfftInto` throws `FftException` on validation failure.
    Both calls propagate external kernel exceptions. The real adapter
    runs the kernel in scratch and copies the result to the destination
    only after the kernel succeeds.
+/
void rfftInto(P, T)(ref const P plan, scope const(T)[] input,
    scope Complex!T[] output)
    if (realCapable!(P, T))
{
    checkStatus(tryRfftInto(plan, input, output));
}

/// ditto
FftStatus tryRfftInto(P, T)(ref const P plan, scope const(T)[] input,
    scope Complex!T[] output)
    if (realCapable!(P, T))
{
    if (!plan.length) return FftStatus.invalidPlan;
    if (input.length != plan.length || output.length != plan.length / 2 + 1)
        return FftStatus.lengthMismatch;
    return tryRfftInto(plan, input, output, workspace!T(realWork!false(plan)));
}

/++
Compute the nonnegative frequencies of a real signal with a prepared plan.

The result is a new garbage-collected array. Bin zero contains the sum of
the samples. Keep the original length for `irfft`.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared real or complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N real samples, preserved.
Returns: `Complex!T[]` containing N / 2 + 1 unscaled bins.
    tryRfft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: rfft throws FftException for an invalid plan or input length.
    Both calls propagate exceptions from an external kernel.
+/
Complex!T[] rfft(P, T)(ref const P plan, scope const(T)[] input)
    if (realCapable!(P, T))
{
    return tryRfft(plan, input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryRfft(P, T)(ref const P plan, scope const(T)[] input)
    if (realCapable!(P, T))
{
    return dynamicResult!(tryRfftInto, Complex!T)(plan, input, plan.length, plan.length / 2 + 1);
}

/++
Compute the nonnegative frequencies of a real signal with a prepared plan.

The result has a fixed length known at compile time. Bin zero contains the
sum of the samples. Keep the original length for `irfft`.

Params:
    P = Prepared real or complex plan type.
    T = Sample component type (`float`, `double` or `real`).
    N = Positive transform length inferred from the input.
    plan = Reusable plan for exactly N samples.
    input = Preserved N real samples.
Returns: `Complex!T[N / 2 + 1]` containing N / 2 + 1 unscaled complex bins, DC first.
    Scratch above 32 KiB uses the GC.
    tryRfft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: rfft throws FftException if the plan length differs from N.
    Both calls propagate exceptions from an external kernel.
+/
auto rfft(P, T, size_t N)(ref const P plan, scope auto ref const(T)[N] input)
    if (realCapable!(P, T) && N > 0)
{
    Complex!T[N / 2 + 1] result;
    checkStatus(preparedFixedInto!(tryRfftInto, T, N)(plan, input[], result[]));
    return result;
}

/// ditto
FftResult!(Complex!T[N / 2 + 1]) tryRfft(P, T, size_t N)(ref const P plan, scope auto ref const(T)[N] input)
    if (realCapable!(P, T) && N > 0)
{
    typeof(return) result;
    result.status = preparedFixedInto!(tryRfftInto, T, N)(plan, input[], result.value[]);
    return result;
}

/++
Compute the nonnegative frequencies of a real signal.

The result is a new garbage-collected array. Bin zero contains the sum of
the samples. Keep the original length for `irfft`.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N real samples, preserved. N must be positive.
Returns: `Complex!T[]` containing N / 2 + 1 unscaled bins.
    tryRfft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: rfft throws FftException for unsupported lengths.
+/
Complex!T[] rfft(T)(scope const(T)[] input) @safe
    if (scalar!T)
{
    return tryRfft(input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryRfft(T)(scope const(T)[] input) @safe pure nothrow
    if (scalar!T)
{
    alias Plan = FftRealPlan!T;
    const spec = Plan.requirements(input.length);
    if (!spec.length) return typeof(return)(FftStatus.unsupportedLength);
    auto plan = Plan(spec);
    return tryRfft(plan, input);
}

///
@safe pure nothrow unittest
{
    double[] x = [1, 2, 3, 4];
    auto bins = tryRfft(x);
    assert(bins.status == FftStatus.success);
    assert(bins.value.length == 3 && bins.value[0] == Sample(10, 0));
    auto empty = tryRfft(x[0 .. 0]);
    assert(empty.status == FftStatus.unsupportedLength && empty.value is null);
}

/++
Compute the nonnegative frequencies of a real signal.

The result has a fixed length known at compile time. Bin zero contains the
sum of the samples. Keep the original length for `irfft`.

Params:
    T = Sample component type (`float`, `double` or `real`).
    N = Positive sample count inferred from the array.
    input = N real samples, preserved.
Returns: `Complex!T[N / 2 + 1]` containing N / 2 + 1 unscaled complex bins, DC first.
    Temporary storage above 32 KiB uses the GC.
    tryRfft wraps the array in an FftResult with FftStatus.success.
    Unsupported lengths are rejected at compile time.
+/
auto rfft(T, size_t N)(scope auto ref const(T)[N] input) @safe pure nothrow
    if (scalar!T && N > 0)
{
    Complex!T[N / 2 + 1] result;
    const status = fixedInto!(tryRfftInto, T, rfftWorkspaceLength!T(N))(input[], result[]);
    assert(status == FftStatus.success);
    return result;
}

/// ditto
FftResult!(Complex!T[N / 2 + 1]) tryRfft(T, size_t N)(scope auto ref const(T)[N] input) @safe pure nothrow
    if (scalar!T && N > 0)
{
    typeof(return) result;
    result.status = fixedInto!(tryRfftInto, T, rfftWorkspaceLength!T(N))(input[], result.value[]);
    return result;
}

///
@safe pure nothrow @nogc unittest
{
    double[8] signal = [1, 2, 3, 4, 5, 6, 7, 8];
    auto bins = rfft(signal);
    static assert(is(typeof(bins) == Complex!double[5]));
    assert(bins[0] == Complex!double(36, 0));
}

/++
Compute the nonnegative frequencies of a real signal.

Bin zero contains the sum of the samples. Keep the original length for
`irfft`.

Params:
    A = Phobos-compatible allocator type.
    T = Sample component type (`float`, `double` or `real`).
    allocator = Supplies both output and temporary storage. Keep it alive
        until the returned array has been disposed with the same allocator.
    input = Preserved N real samples.
Returns: Native array of N / 2 + 1 unscaled complex bins. Dispose it with allocator.
    tryMakeRfft returns an FftResult with that array or a failure status and null.
    Short result and workspace allocations report insufficientStorage and
    insufficientWorkspace respectively. Temporary storage is released before return.
Throws: makeRfft throws FftException for invalid arguments or short allocations.
    Both variants propagate exceptions from allocator.
+/
Complex!T[] makeRfft(A, T)(ref A allocator, scope const(T)[] input)
    if (scalar!T)
{
    return tryMakeRfft(allocator, input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryMakeRfft(A, T)(ref A allocator, scope const(T)[] input)
    if (scalar!T)
{
    const count = rfftWorkspaceLength!T(input.length);
    if (count == size_t.max) return typeof(return)(FftStatus.unsupportedLength);
    return allocateTransform!(tryRfftInto, T, T, Complex!T)(allocator, input, input.length / 2 + 1, count);
}

///
@system nothrow @nogc unittest
{
    import std.experimental.allocator : dispose;
    import std.experimental.allocator.mallocator : Mallocator;
    double[4] x = [1, 2, 3, 4];
    auto bins = tryMakeRfft(Mallocator.instance, x);
    assert(bins.status == FftStatus.success);
    scope(exit) Mallocator.instance.dispose(bins.value);
    assert(bins.value.length == 3 && bins.value[0] == Sample(10, 0));
}

/++
Compute the nonnegative frequencies of a real signal with a prepared plan.

Bin zero contains the sum of the samples. Keep the original length for
`irfft`.

Params:
    P = Prepared real or complex plan type.
    plan = Reusable plan for the original sample count.
    A = Phobos-compatible allocator type.
    T = Sample component type (`float`, `double` or `real`).
    allocator = Supplies both output and temporary storage. Keep it alive
        until the returned array has been disposed with the same allocator.
    input = Preserved N real samples.
Returns: Native array of N / 2 + 1 unscaled complex bins. Dispose it with allocator.
    tryMakeRfft returns an FftResult with that array or a failure status and null.
    Short result and workspace allocations report insufficientStorage and
    insufficientWorkspace respectively. Temporary storage is released before return.
Throws: makeRfft throws FftException for invalid arguments or short allocations.
    Both calls propagate exceptions from the allocator or external kernel.
+/
Complex!T[] makeRfft(P, A, T)(ref const P plan, ref A allocator,
    scope const(T)[] input)
    if (realCapable!(P, T))
{
    return tryMakeRfft(plan, allocator, input).orThrow();
}

/// ditto
FftResult!(Complex!T[]) tryMakeRfft(P, A, T)(ref const P plan, ref A allocator,
    scope const(T)[] input)
    if (realCapable!(P, T))
{
    const n = plan.length;
    if (!n) return typeof(return)(FftStatus.invalidPlan);
    if (input.length != n) return typeof(return)(FftStatus.lengthMismatch);
    FftStatus execute(scope const(T)[] x, scope Complex!T[] y, scope Complex!T[] w)
    {
        return tryRfftInto(plan, x, y, w);
    }
    return allocateTransform!(execute, T, T, Complex!T)(allocator, input,
        n / 2 + 1, realWork!false(plan));
}

/++
Reconstruct real samples in an existing buffer from the half spectrum.

This one-off call computes its own coefficients. Supply the temporary
storage explicitly. The output length determines the original sample count.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N / 2 + 1 nonnegative bins, preserved.
    output = Exactly N normalized real samples. Disjoint from input.
    W = Inferred mutable complex array type or typeof(null).
    workspace = Disjoint workspace of at least irfftWorkspaceLength!T(N)
        complex elements. Holds temporary coefficients and scratch.
Returns: `irfftInto` returns `void`. `tryIrfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `irfftInto` throws `FftException` on validation failure.
+/
void irfftInto(T, W)(scope const(Complex!T)[] input, scope T[] output,
    scope auto ref W workspace) @safe pure
    if (scalar!T && is(W : Complex!T[]))
{
    checkStatus(tryIrfftInto(input, output, workspace));
}

/// ditto
FftStatus tryIrfftInto(T, W)(scope const(Complex!T)[] input, scope T[] output,
    scope auto ref W workspace) @safe pure nothrow @nogc
    if (scalar!T && is(W : Complex!T[]))
{
    scope Complex!T[] work = workspace;
    const spec = FftRealPlan!T.requirements(output.length);
    if (!spec.length) return FftStatus.unsupportedLength;
    if (input.length != output.length / 2 + 1) return FftStatus.lengthMismatch;
    const count = totalWorkspace!T(spec.tableLength, spec.scratchLength);
    if (count == size_t.max) return FftStatus.unsupportedLength;
    if (work.length < count) return FftStatus.insufficientWorkspace;
    if (!disjoint(input, output) ||
        !disjoint(work, input) || !disjoint(work, output)) return FftStatus.overlap;
    auto tables = work[0 .. spec.tableLength];
    spec.initializeUnchecked(tables);
    scope view = FftRealPlan!T(spec, tables);
    view.inverse(input, output, work[spec.tableLength .. count]);
    return FftStatus.success;
}

/++
Reconstruct real samples in an existing buffer from the half spectrum.

This one-off call computes its own coefficients. The GC supplies temporary
storage when needed. The output length determines the
original sample count.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N / 2 + 1 nonnegative bins, preserved.
    output = Exactly N normalized real samples. Disjoint from input.
Returns: `irfftInto` returns `void`. `tryIrfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `irfftInto` throws `FftException` on validation failure.
+/
void irfftInto(T)(scope const(Complex!T)[] input, scope T[] output) @safe pure
    if (scalar!T)
{
    checkStatus(tryIrfftInto(input, output));
}

/// ditto
FftStatus tryIrfftInto(T)(scope const(Complex!T)[] input, scope T[] output) @safe pure nothrow
    if (scalar!T)
{
    const count = irfftWorkspaceLength!T(output.length);
    if (count == size_t.max) return FftStatus.unsupportedLength;
    if (input.length != output.length / 2 + 1) return FftStatus.lengthMismatch;
    return tryIrfftInto(input, output, workspace!T(count));
}

/++
Reconstruct real samples in an existing buffer from the half spectrum.

Reuse the plan's coefficients. Supply the temporary storage explicitly.
The output must contain exactly `plan.length` real samples.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared real or complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N / 2 + 1 nonnegative bins, preserved.
    output = Destination for N normalized real samples. Disjoint from input.
    W = Inferred mutable complex array type or typeof(null).
    scratch = Disjoint complex workspace of at least scratchLength on
        a real plan or realScratchLength on a complex plan.
        Pass null for zero available elements.
Returns: `irfftInto` returns `void`. `tryIrfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `irfftInto` throws `FftException` on validation failure.
    Both calls propagate external kernel exceptions. The real adapter
    runs the kernel in scratch and copies the result to the destination
    only after the kernel succeeds.
+/
void irfftInto(P, T, W)(ref const P plan, scope const(Complex!T)[] input,
    scope T[] output, scope auto ref W scratch)
    if (realCapable!(P, T) && is(W : Complex!T[]))
{
    checkStatus(tryIrfftInto(plan, input, output, scratch));
}

/// ditto
FftStatus tryIrfftInto(P, T, W)(ref const P plan, scope const(Complex!T)[] input,
    scope T[] output, scope auto ref W scratch)
    if (realCapable!(P, T) && is(W : Complex!T[]))
{
    scope Complex!T[] work = scratch;
    if (!plan.length) return FftStatus.invalidPlan;
    if (input.length != plan.length / 2 + 1 || output.length != plan.length)
        return FftStatus.lengthMismatch;
    if (work.length < realWork!true(plan)) return FftStatus.insufficientWorkspace;
    if (!disjoint(input, output) || !disjoint(input, work) || !disjoint(output, work))
        return FftStatus.overlap;
    static if (is(P == FftComplexPlan!T) || externalPlan!(P, T)) plan.inverseReal(input, output, work);
    else static if (is(P == FftRealPlan!T)) plan.inverse(input, output, work);
    else static if (complexCapable!(P, T))
    {
        scope view = FftComplexPlan!T(plan.spec, borrow(plan.tables));
        view.inverseReal(input, output, work);
    }
    else
    {
        scope view = FftRealPlan!T(plan.spec, borrow(plan.tables));
        view.inverse(input, output, work);
    }
    return FftStatus.success;
}

/++
Reconstruct real samples in an existing buffer from the half spectrum.

Reuse the plan's coefficients. The GC supplies temporary storage when
needed. The output must contain exactly `plan.length` real samples.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared real or complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N / 2 + 1 nonnegative bins, preserved.
    output = Destination for N normalized real samples. Disjoint from input.
Returns: `irfftInto` returns `void`. `tryIrfftInto` returns `FftStatus.success`
    after writing the output. On validation failure it returns a failure
    code and leaves the destination unchanged.
Throws: `irfftInto` throws `FftException` on validation failure.
    Both calls propagate external kernel exceptions. The real adapter
    runs the kernel in scratch and copies the result to the destination
    only after the kernel succeeds.
+/
void irfftInto(P, T)(ref const P plan, scope const(Complex!T)[] input,
    scope T[] output)
    if (realCapable!(P, T))
{
    checkStatus(tryIrfftInto(plan, input, output));
}

/// ditto
FftStatus tryIrfftInto(P, T)(ref const P plan, scope const(Complex!T)[] input,
    scope T[] output)
    if (realCapable!(P, T))
{
    if (!plan.length) return FftStatus.invalidPlan;
    if (input.length != plan.length / 2 + 1 || output.length != plan.length)
        return FftStatus.lengthMismatch;
    return tryIrfftInto(plan, input, output, workspace!T(realWork!true(plan)));
}

/++
Reconstruct the real signal from its nonnegative frequencies with a prepared
plan.

The result is a new garbage-collected array. The inverse divides by the
original sample count. It ignores the imaginary part of the DC bin and, for
even lengths, the Nyquist bin.

Params:
    T = Sample component type (`float`, `double` or `real`).
    P = Prepared real or complex plan type.
    plan = Plan for N samples. Its coefficients are reused.
    input = N / 2 + 1 nonnegative bins, preserved.
Returns: `T[]` containing N normalized real samples.
    tryIrfft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: irfft throws FftException for an invalid plan or input length.
    Both calls propagate exceptions from an external kernel.
+/
T[] irfft(P, T)(ref const P plan, scope const(Complex!T)[] input)
    if (realCapable!(P, T))
{
    return tryIrfft(plan, input).orThrow();
}

/// ditto
FftResult!(T[]) tryIrfft(P, T)(ref const P plan, scope const(Complex!T)[] input)
    if (realCapable!(P, T))
{
    return dynamicResult!(tryIrfftInto, T)(plan, input, plan.length / 2 + 1, plan.length);
}

/++
Reconstruct the real signal from its nonnegative frequencies with a prepared
plan.

The result has a fixed length known at compile time. The inverse divides by
the original sample count. It ignores the imaginary part of the DC bin and,
for even lengths, the Nyquist bin.

Params:
    P = Prepared real or complex plan type.
    T = Sample component type (`float`, `double` or `real`).
    N = Original positive sample count supplied explicitly to resolve parity.
    M = Inferred bin count, exactly N / 2 + 1.
    plan = Reusable plan for exactly N samples.
    input = Preserved half spectrum.
Returns: `T[N]` containing N normalized samples.
    Scratch above 32 KiB uses the GC.
    tryIrfft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: irfft throws FftException if the plan length differs from N.
    Both calls propagate exceptions from an external kernel.
+/
auto irfft(size_t N, P, T, size_t M)(ref const P plan, scope auto ref const(Complex!T)[M] input)
    if (realCapable!(P, T) && N > 0 && M == N / 2 + 1)
{
    T[N] result;
    checkStatus(preparedFixedInto!(tryIrfftInto, T, N)(plan, input[], result[]));
    return result;
}

/// ditto
FftResult!(T[N]) tryIrfft(size_t N, P, T, size_t M)(ref const P plan, scope auto ref const(Complex!T)[M] input)
    if (realCapable!(P, T) && N > 0 && M == N / 2 + 1)
{
    typeof(return) result;
    result.status = preparedFixedInto!(tryIrfftInto, T, N)(plan, input[], result.value[]);
    return result;
}

/++
Reconstruct the real signal from its nonnegative frequencies.

The result is a new garbage-collected array. The inverse divides by the
original sample count. It ignores the imaginary part of the DC bin and, for
even lengths, the Nyquist bin.

Params:
    T = Sample component type (`float`, `double` or `real`).
    input = N / 2 + 1 nonnegative bins, preserved.
    n = Original positive real sample count N.
Returns: `T[]` containing N normalized real samples.
    tryIrfft returns the same result in an FftResult, or a failure status
    with the default value for the result type.
Throws: irfft throws FftException for unsupported or inconsistent lengths.
+/
T[] irfft(T)(scope const(Complex!T)[] input, size_t n) @safe
    if (scalar!T)
{
    return tryIrfft(input, n).orThrow();
}

/// ditto
FftResult!(T[]) tryIrfft(T)(scope const(Complex!T)[] input, size_t n) @safe pure nothrow
    if (scalar!T)
{
    alias Plan = FftRealPlan!T;
    const spec = Plan.requirements(n);
    if (!spec.length) return typeof(return)(FftStatus.unsupportedLength);
    if (input.length != n / 2 + 1) return typeof(return)(FftStatus.lengthMismatch);
    auto plan = Plan(spec);
    return tryIrfft(plan, input);
}

/++
Reconstruct the real signal from its nonnegative frequencies.

The result has a fixed length known at compile time. The inverse divides by
the original sample count. It ignores the imaginary part of the DC bin and,
for even lengths, the Nyquist bin.

Params:
    N = Original positive real length, supplied explicitly to resolve parity.
    T = Sample component type (`float`, `double` or `real`).
    M = Inferred number of bins, exactly N / 2 + 1.
    input = Preserved half spectrum. Imaginary DC and even-length Nyquist
        components are ignored.
Returns: `T[N]` containing N normalized real samples.
    Temporary storage above 32 KiB uses the GC.
    tryIrfft wraps the array in an FftResult with FftStatus.success.
    Unsupported lengths are rejected at compile time.
+/
auto irfft(size_t N, T, size_t M)(scope auto ref const(Complex!T)[M] input) @safe pure nothrow
    if (scalar!T && N > 0 && M == N / 2 + 1)
{
    T[N] result;
    const status = fixedInto!(tryIrfftInto, T, irfftWorkspaceLength!T(N))(input[], result[]);
    assert(status == FftStatus.success);
    return result;
}

/// ditto
FftResult!(T[N]) tryIrfft(size_t N, T, size_t M)(scope auto ref const(Complex!T)[M] input) @safe pure nothrow
    if (scalar!T && N > 0 && M == N / 2 + 1)
{
    typeof(return) result;
    result.status = fixedInto!(tryIrfftInto, T, irfftWorkspaceLength!T(N))(input[], result.value[]);
    return result;
}

///
@safe pure nothrow @nogc unittest
{
    import std.math : abs;
    double[9] signal = [0, 0, 0, 0, 0, 0, 0, 0, 1];
    auto bins = rfft(signal);
    static assert(is(typeof(bins) == Complex!double[5]));
    auto back = irfft!9(bins);
    static assert(is(typeof(back) == double[9]));
    foreach (i, x; back) assert(abs(x - signal[i]) < 1e-12);
}

/++
Reconstruct the real signal from its nonnegative frequencies.

The inverse divides by the original sample count. It ignores the imaginary
part of the DC bin and, for even lengths, the Nyquist bin.

Params:
    A = Phobos-compatible allocator type.
    T = Sample component type (`float`, `double` or `real`).
    allocator = Supplies both output and temporary storage. Keep it alive
        until the returned array has been disposed with the same allocator.
    input = Preserved N / 2 + 1 nonnegative bins.
    n = Original positive real sample count N.
Returns: Native array of N normalized real samples. Dispose it with allocator.
    tryMakeIrfft returns an FftResult with that array or a failure status and null.
    Short result and workspace allocations report insufficientStorage and
    insufficientWorkspace respectively. Temporary storage is released before return.
Throws: makeIrfft throws FftException for invalid arguments or short allocations.
    Both variants propagate exceptions from allocator.
+/
T[] makeIrfft(A, T)(ref A allocator, scope const(Complex!T)[] input, size_t n)
    if (scalar!T)
{
    return tryMakeIrfft(allocator, input, n).orThrow();
}

/// ditto
FftResult!(T[]) tryMakeIrfft(A, T)(ref A allocator, scope const(Complex!T)[] input, size_t n)
    if (scalar!T)
{
    const count = irfftWorkspaceLength!T(n);
    if (count == size_t.max) return typeof(return)(FftStatus.unsupportedLength);
    if (input.length != n / 2 + 1) return typeof(return)(FftStatus.lengthMismatch);
    return allocateTransform!(tryIrfftInto, T, Complex!T, T)(allocator, input, n, count);
}

/++
Reconstruct the real signal from its nonnegative frequencies with a prepared
plan.

The inverse divides by the original sample count. It ignores the imaginary
part of the DC bin and, for even lengths, the Nyquist bin.

Params:
    P = Prepared real or complex plan type.
    plan = Reusable plan for the original sample count.
    A = Phobos-compatible allocator type.
    T = Sample component type (`float`, `double` or `real`).
    allocator = Supplies both output and temporary storage. Keep it alive
        until the returned array has been disposed with the same allocator.
    input = Preserved N / 2 + 1 nonnegative bins.
Returns: Native array of N normalized real samples. Dispose it with allocator.
    tryMakeIrfft returns an FftResult with that array or a failure status and null.
    Short result and workspace allocations report insufficientStorage and
    insufficientWorkspace respectively. Temporary storage is released before return.
Throws: makeIrfft throws FftException for invalid arguments or short allocations.
    Both calls propagate exceptions from the allocator or external kernel.
+/
T[] makeIrfft(P, A, T)(ref const P plan, ref A allocator,
    scope const(Complex!T)[] input)
    if (realCapable!(P, T))
{
    return tryMakeIrfft(plan, allocator, input).orThrow();
}

/// ditto
FftResult!(T[]) tryMakeIrfft(P, A, T)(ref const P plan, ref A allocator,
    scope const(Complex!T)[] input)
    if (realCapable!(P, T))
{
    const n = plan.length;
    if (!n) return typeof(return)(FftStatus.invalidPlan);
    if (input.length != n / 2 + 1) return typeof(return)(FftStatus.lengthMismatch);
    FftStatus execute(scope const(Complex!T)[] x, scope T[] y, scope Complex!T[] w)
    {
        return tryIrfftInto(plan, x, y, w);
    }
    return allocateTransform!(execute, T, Complex!T, T)(allocator, input,
        n, realWork!true(plan));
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

    assertThrown(FftComplexPlan!double(0));
    assert(!FftComplexPlan!double(6).hasUnordered);
    foreach (n; [1, 2, 4, 8, 32, 64])
    {
        auto plan = FftComplexPlan!double(n);
        auto x = new Sample[n];
        foreach (i, ref z; x) z = Sample(i % 5 - 2.0, i % 7 - 3.0);
        auto original = x.dup;
        assert(plan.tryFftInto(x, x, null) == FftStatus.success);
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
        assert(plan.tryIfftInto(x, x, null) == FftStatus.success);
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
    auto plan = FftComplexPlan!double(8);
    assert(plan.tryFftInto(x[], x[], null) == FftStatus.success);
    foreach (z; x) assert(abs(z.re * z.re + z.im * z.im - 1) < 1e-14);
}
