/// Experimental adapter for external complex FFT kernels.
module dfft_backend;

import std.complex : Complex;
import std.exception : enforce;

/++
Fixed-length complex transforms in natural order. Execution borrows contiguous slices only for the call.
Params:
    T = float or double.
    Backend = Concrete kernel type with supports, inPlace and execute.
+/
struct BackendPlan(T, Backend)
    if (is(T == float) || is(T == double))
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
            length = Number of complex samples, positive and supported by Backend.
        Returns: A plan for exactly length samples.
        Throws: Exception for unsupported lengths or backend initialization failure.
    +/
    this(size_t length)
    {
        bool accepted;
        this(length, accepted);
        enforce(accepted, "Unsupported complex FFT length");
    }

    /++ Params:
            length = Proposed number of complex samples.
            accepted = Set to true if the backend supports length.
        Returns: A plan for length samples if accepted, otherwise a
            zero-length plan without invoking the kernel constructor.
        Throws: Exceptions from the backend constructor propagate.
    +/
    this(size_t length, out bool accepted)
    {
        accepted = supports(length);
        n = accepted ? length : 0;
        if (accepted) kernel = Backend(length);
        else kernel = Backend.init;
    }

    /// Returns: Number of samples and bins.
    @property size_t length() const @safe pure nothrow @nogc { return n; }

    private static bool overlaps(scope const(Z)[] input, scope const(Z)[] output)
        @safe pure nothrow @nogc
    {
        import std.array : overlap;
        return overlap(input, output).length != 0;
    }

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
    in (!overlaps(input, output))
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
    }

    /++ Params:
            input = Exactly n bins in natural order, preserved.
            output = Disjoint n-element destination for the positive-exponent inverse divided by n.
        Returns: No value. The caller retains both slices.
    +/
    auto inverse(scope const(Z)[] input, scope Z[] output) const
    in (n && input.length == n && output.length == n)
    in (!overlaps(input, output))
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
