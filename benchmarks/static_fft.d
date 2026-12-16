// Experimental overload set. The released dynamic operations stay available.
module static_fft;

static import dfft;
import std.complex : Complex;

alias fft = dfft.fft;
alias inverseFft = dfft.inverseFft;
alias ifft = inverseFft;
alias rfft = dfft.rfft;
alias irfft = dfft.irfft;

private enum scalar(T) = is(T == float) || is(T == double);

// Limit only the additional tables and scratch, not the caller's arrays.
// This is an experimental budget, not a guarantee about total stack usage.
private enum temporaryBytes = 32 * 1024;

private struct Workspace(T, alias spec, bool inverse)
{
    alias Z = Complex!T;
    enum scratch = inverse ? spec.scratchLength : spec.forwardScratchLength;
    enum capacity = temporaryBytes / Z.sizeof;
    static if (spec.tableLength <= capacity && scratch <= capacity - spec.tableLength)
    {
        Z[spec.tableLength] tables;
        Z[scratch] work;
    }
    else
    {
        Z[] tables, work;
    }

    void initialize() @safe pure nothrow
    {
        static if (is(typeof(tables) == Z[]))
        {
            // Both regions have the same element type and lifetime.
            static assert(scratch <= size_t.max / Z.sizeof - spec.tableLength,
                "Combined FFT workspace is too large");
            auto storage = new Z[spec.tableLength + scratch];
            tables = storage[0 .. spec.tableLength];
            work = storage[spec.tableLength .. $];
        }
        spec.initialize(tables[]);
    }
}

/++ Params:
        T = float or double.
        N = Positive sample count inferred from the array.
        input = N real samples, preserved.
    Returns: A static array of N / 2 + 1 unscaled complex bins, DC first.
        Temporary storage above 32 KiB uses the GC.
+/
auto rfft(T, size_t N)(scope auto ref const(T)[N] input) @safe pure nothrow
    if (scalar!T && N > 0)
{
    enum spec = dfft.GeneralRealPlan!T.requirements(N);
    static assert(spec.length == N);
    Workspace!(T, spec, false) ws;
    ws.initialize();
    Complex!T[spec.bins] result;
    spec.forward(ws.tables[], input[], result[], ws.work[]);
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

/++ Params:
        N = Original positive real length, supplied explicitly to resolve parity.
        T = float or double.
        M = Inferred number of bins, exactly N / 2 + 1.
        input = Preserved half spectrum. Imaginary DC and even-length Nyquist
            components are ignored.
    Returns: A static array of N normalized real samples.
        Temporary storage above 32 KiB uses the GC.
+/
auto irfft(size_t N, T, size_t M)(scope auto ref const(Complex!T)[M] input) @safe pure nothrow
    if (scalar!T && N > 0 && M == N / 2 + 1)
{
    enum spec = dfft.GeneralRealPlan!T.requirements(N);
    static assert(spec.length == N);
    Workspace!(T, spec, true) ws;
    ws.initialize();
    T[N] result;
    spec.inverse(ws.tables[], input[], result[], ws.work[]);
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

/++ Params:
        T = float or double.
        N = Positive sample count inferred from the array.
        input = N complex samples, preserved.
    Returns: A static array of N unscaled complex bins, DC first.
        Temporary storage above 32 KiB uses the GC.
+/
auto fft(T, size_t N)(scope auto ref const(Complex!T)[N] input) @safe pure nothrow
    if (scalar!T && N > 0)
{
    return transform!false(input);
}

/++ Params:
        T = float or double.
        N = Positive bin count inferred from the array.
        input = N complex bins in natural order, preserved.
    Returns: A static array of N normalized complex samples.
        Temporary storage above 32 KiB uses the GC.
+/
auto inverseFft(T, size_t N)(scope auto ref const(Complex!T)[N] input) @safe pure nothrow
    if (scalar!T && N > 0)
{
    return transform!true(input);
}

private auto transform(bool inverse, T, size_t N)(scope ref const(Complex!T)[N] input)
    @safe pure nothrow
{
    enum spec = dfft.GeneralPlan!T.requirements(N);
    static assert(spec.length == N);
    Workspace!(T, spec, inverse) ws;
    ws.initialize();
    Complex!T[N] result;
    result[] = input[];
    static if (inverse)
        spec.inverse(ws.tables[], result[], ws.work[]);
    else
        spec.forward(ws.tables[], result[], ws.work[]);
    return result;
}
