/// Experimental PocketFFT adapter for the external kernel checks.
module pocket;

import std.complex : Complex;
import std.exception : enforce;

private extern(C) nothrow @nogc
{
    int dfft_pocket_float(size_t, int, const(void)*, void*);
    int dfft_pocket_double(size_t, int, const(void)*, void*);
}

/++ Single-threaded PocketFFT kernel with per-call C++ storage.
Params:
    T = float or double, matching the scalar type of the plan.
+/
struct Pocket(T)
    if (is(T == float) || is(T == double))
{
    private alias Z = Complex!T;
    static assert(Z.sizeof == 2 * T.sizeof && Z.re.offsetof == 0 && Z.im.offsetof == T.sizeof);
    static if (is(T == float)) private alias transform = dfft_pocket_float;
    else private alias transform = dfft_pocket_double;
    private size_t length;

    /// The bridge preserves the caller's exact aliasing mode.
    enum inPlace = true;

    /++ Params:
            n = Proposed complex sample count.
        Returns: True for lengths 1 through 2^^20 supported by this bridge.
    +/
    static bool supports(size_t n) @safe pure nothrow @nogc
    {
        return n > 0 && n <= 1 << 20;
    }

    /++ Params:
            n = Supported positive complex sample count.
        Returns: A kernel for exactly n samples.
        Throws: Exception for unsupported sizes.
    +/
    this(size_t n)
    {
        enforce(supports(n));
        length = n;
    }

    /++ Params:
            inverse = True for the positive exponent.
            input = Exactly length samples in natural order.
            output = Exactly length unscaled results. Must be disjoint from
                input or the same buffer.
        Returns: No value. The plan supplies inverse normalization.
        Throws: Exception on invalid lengths or a C++ bridge failure.
    +/
    void execute(bool inverse)(scope const(Z)[] input, scope Z[] output) const @system
    {
        enforce(input.length == length && output.length == length);
        enforce(transform(length, inverse, input.ptr, output.ptr) == 0,
            "PocketFFT transform failed");
    }
}
