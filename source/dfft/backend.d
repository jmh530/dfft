/++
Adapter for external complex FFT kernels.

Use $(LINK2 #BackendPlan,`BackendPlan`) to call a kernel directly.
Check $(LINK2 #BackendPlan.supports,`supports(n)`) before constructing
a plan for `n` complex samples.

$(H2 Buffer and ordering options)
$(TABLE
    $(TR $(TH Buffers) $(TH Bin order) $(TH Forward) $(TH Inverse))
    $(TR $(TD Separate) $(TD Natural)
        $(TD $(LINK2 #BackendPlan.forward,`forward(input, output)`))
        $(TD $(LINK2 #BackendPlan.inverse,`inverse(input, output)`)))
    $(TR $(TD In place) $(TD Natural)
        $(TD $(LINK2 #BackendPlan.forward.2,`forward(buffer)`))
        $(TD $(LINK2 #BackendPlan.inverse.2,`inverse(buffer)`)))
    $(TR $(TD In place) $(TD Kernel-specific)
        $(TD $(LINK2 #BackendPlan.forwardUnordered,`forwardUnordered(buffer)`))
        $(TD $(LINK2 #BackendPlan.inverseUnordered,`inverseUnordered(buffer)`)))
)

Forward transforms are unscaled. The adapter divides inverse results
by the plan length.

Separate buffers must be disjoint. The single-buffer operations in
natural order require $(LINK2 #BackendPlan.inPlace,`inPlace`).
The experimental unordered pair requires
$(LINK2 #BackendPlan.hasUnordered,`hasUnordered`). Keep those bins
in the same plan's order until the inverse transform.
+/
module dfft.backend;

import std.complex : Complex;
import std.exception : enforce;

/++
Fixed-length complex transforms in natural order. Execution borrows
contiguous slices only for the call. Both directions use unscaled sums.
The adapter applies inverse normalization. Kernels wrapping a fallible
library must check its result and throw on failure.

In the signatures below, `Z` means `Complex!T` and `n` is the plan length.
Buffer sizes and overlap are preconditions checked by D contracts. Use the
plans in `dfft` for validation that also runs in release builds.
Params:
    T = float, double or real.
    Backend = Kernel constructed with a supported length. Provide static
        supports(size_t), a boolean inPlace constant and a const
        execute!inverse method returning void. Optional unordered!inverse
        operations are experimental.
+/
struct BackendPlan(T, Backend)
    if (is(T == float) || is(T == double) || is(T == real))
{
    private alias Z = Complex!T;
    private Backend kernel;
    private size_t n;
    @disable this();

    /// True if the backend accepts a single mutable buffer.
    enum inPlace = Backend.inPlace;
    /// True if a matched pair of permutation-free operations is available.
    enum hasUnordered = __traits(hasMember, Backend, "unordered");

    // A discarded error code would make a failed transform look successful.
    // Use named-slice semantics so auto ref resolves as it does at execution.
    private import std.traits : lvalueOf;
    private alias Input = const(Z)[];
    private alias Output = Z[];
    static foreach (backward; [false, true])
    {
        static assert(is(typeof(lvalueOf!(const Backend).execute!backward(
            lvalueOf!Input, lvalueOf!Output)) == void),
            "Backend.execute must return void and handle backend errors");
        static if (hasUnordered)
            static assert(is(typeof(lvalueOf!(const Backend).unordered!backward(lvalueOf!Output)) == void),
                "Backend.unordered must return void and handle backend errors");
    }

    /++
    Check whether a transform length is supported without allocating a plan.

    Params:
        length = Proposed number of complex values.
    Returns: Whether the size is representable and supported, ignoring available memory.
    +/
    static bool supports(size_t length) @safe pure nothrow @nogc
    {
        return length > 0 && length <= size_t.max / Z.sizeof && Backend.supports(length);
    }

    /++
    Create a complex transform plan for a supported length.

    Params:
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

    /++
    Initialize a backend plan and report whether the kernel accepts the
    length.

    Params:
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

    /++
    Compute an unscaled complex spectrum in a separate buffer.

    Params:
        input = Exactly n samples in natural order, preserved.
        output = Disjoint n-element destination for the unscaled negative-exponent DFT.
    Returns: No value. The caller retains both slices.
    Throws: Kernel exceptions propagate. The output may be partially written.
    +/
    auto forward(scope const(Z)[] input, scope Z[] output) const
    in (n && input.length == n && output.length == n)
    in (!overlaps(input, output))
    {
        kernel.execute!false(input, output);
    }

    static if (inPlace)
    {
        /++
        Compute an unscaled complex spectrum in place.

        Params:
            buffer = Exactly n values overwritten by the unscaled negative-exponent DFT in natural order.
        Returns: No value. The caller retains the buffer.
        Throws: Kernel exceptions propagate. The output may be partially written.
        +/
        auto forward(scope Z[] buffer) const
        in (n && buffer.length == n)
        {
            const(Z)[] input = buffer;
            kernel.execute!false(input, buffer);
        }
    }

    /++
    Reconstruct the complex signal and divide by its length in a separate
    buffer.

    Params:
        input = Exactly n bins in natural order, preserved.
        output = Disjoint n-element destination for the positive-exponent inverse divided by n.
    Returns: No value. The caller retains both slices.
    Throws: Kernel exceptions propagate. The output may be partially written.
    +/
    auto inverse(scope const(Z)[] input, scope Z[] output) const
    in (n && input.length == n && output.length == n)
    in (!overlaps(input, output))
    {
        // A kernel may advance a ref slice. Normalize the original extent.
        auto destination = output;
        kernel.execute!true(input, destination);
        normalize(output);
    }

    static if (inPlace)
    {
        /++
        Reconstruct the complex signal and divide by its length in place.

        Params:
            buffer = Exactly n values overwritten by the positive-exponent inverse divided by n in natural order.
        Returns: No value. The caller retains the buffer.
        Throws: Kernel exceptions propagate. The output may be partially written.
        +/
        auto inverse(scope Z[] buffer) const
        in (n && buffer.length == n)
        {
            const(Z)[] input = buffer;
            auto destination = buffer;
            kernel.execute!true(input, destination);
            normalize(buffer);
        }
    }

    static if (hasUnordered)
    {
        /++
        Compute a complex spectrum in the kernel's private bin order.

        Params:
            buffer = n samples replaced by the unscaled DFT in plan-specific order.
                Only combine corresponding bins from the same plan.
        Returns: No value. Use inverseUnordered for reconstruction.
        Throws: Kernel exceptions propagate. The output may be partially written.
        +/
        auto forwardUnordered(scope Z[] buffer) const
        in (n && buffer.length == n)
        {
            kernel.unordered!false(buffer);
        }

        /++
        Reconstruct normalized samples from the kernel's private bin order.

        Params:
            buffer = n bins in forwardUnordered order, replaced by natural-order
                time samples scaled by 1/n after the inverse sum.
        Returns: No value.
        Throws: Kernel exceptions propagate. The output may be partially written.
        +/
        auto inverseUnordered(scope Z[] buffer) const
        in (n && buffer.length == n)
        {
            auto destination = buffer;
            kernel.unordered!true(destination);
            normalize(buffer);
        }
    }
}
