/++
Contiguous Mir buffers and reference-counted FFT results.

Import both dfft and dfft_mir. The overloads below accept a contiguous
one-dimensional Mir slice or RCArray. Destination calls can mix these
with native arrays. At least one of the input, output or workspace
buffers must be a Mir buffer to select a Mir overload. All buffers
use the same underlying precision, float, double or real.

$(H2 Transform calls)
$(TABLE
    $(TR $(TH Storage) $(TH Ordinary call) $(TH Status check))
    $(TR $(TD GC)
        $(TD $(DDOC_ANCHOR fft)`fft(input)`)
        $(TD $(DDOC_ANCHOR tryFft)`tryFft(input)`))
    $(TR $(TD Allocator)
        $(TD $(DDOC_ANCHOR makeFft)`makeFft(allocator, input)`)
        $(TD $(DDOC_ANCHOR tryMakeFft)`tryMakeFft(allocator, input)`))
    $(TR $(TD Destination)
        $(TD $(DDOC_ANCHOR fftInto)`fftInto(input, output, work)`)
        $(TD $(DDOC_ANCHOR tryFftInto)`tryFftInto(input, output, work)`))
    $(TR $(TD GC)
        $(TD $(DDOC_ANCHOR ifft)`ifft(input)`)
        $(TD $(DDOC_ANCHOR tryIfft)`tryIfft(input)`))
    $(TR $(TD Allocator)
        $(TD $(DDOC_ANCHOR makeIfft)`makeIfft(allocator, input)`)
        $(TD $(DDOC_ANCHOR tryMakeIfft)`tryMakeIfft(allocator, input)`))
    $(TR $(TD Destination)
        $(TD $(DDOC_ANCHOR ifftInto)`ifftInto(input, output, work)`)
        $(TD $(DDOC_ANCHOR tryIfftInto)`tryIfftInto(input, output, work)`))
    $(TR $(TD GC)
        $(TD $(DDOC_ANCHOR rfft)`rfft(input)`)
        $(TD $(DDOC_ANCHOR tryRfft)`tryRfft(input)`))
    $(TR $(TD Allocator)
        $(TD $(DDOC_ANCHOR makeRfft)`makeRfft(allocator, input)`)
        $(TD $(DDOC_ANCHOR tryMakeRfft)`tryMakeRfft(allocator, input)`))
    $(TR $(TD Destination)
        $(TD $(DDOC_ANCHOR rfftInto)`rfftInto(input, output, work)`)
        $(TD $(DDOC_ANCHOR tryRfftInto)`tryRfftInto(input, output, work)`))
    $(TR $(TD GC)
        $(TD $(DDOC_ANCHOR irfft)`irfft(input, n)`)
        $(TD $(DDOC_ANCHOR tryIrfft)`tryIrfft(input, n)`))
    $(TR $(TD Allocator)
        $(TD $(DDOC_ANCHOR makeIrfft)`makeIrfft(allocator, input, n)`)
        $(TD $(DDOC_ANCHOR tryMakeIrfft)`tryMakeIrfft(allocator, input, n)`))
    $(TR $(TD Destination)
        $(TD $(DDOC_ANCHOR irfftInto)`irfftInto(input, output, work)`)
        $(TD $(DDOC_ANCHOR tryIrfftInto)`tryIrfftInto(input, output, work)`))
)

Prefix a call with `plan.` to reuse initialized coefficients.
For the real inverse, omit the length when using a plan, as in
`plan.irfft(input)` or `plan.tryMakeIrfft(allocator, input)`.
Destination calls infer the length from the output for this inverse.

$(H2 Input and output shapes)
$(TABLE
    $(TR $(TH Transform) $(TH Input) $(TH Output))
    $(TR $(TD fft) $(TD N complex samples) $(TD N complex bins))
    $(TR $(TD ifft) $(TD N complex bins) $(TD N complex samples))
    $(TR $(TD rfft) $(TD N real samples) $(TD N / 2 + 1 complex bins))
    $(TR $(TD irfft) $(TD N / 2 + 1 complex bins) $(TD N real samples))
)

N is positive. Forward transforms produce unscaled bins in natural
order starting at DC. Inverse transforms divide by N. The real inverse
ignores imaginary components at DC and the even-length Nyquist bin.

$(H2 Reference-counted results)
All RC transforms return an RCArray, including calls on a prepared plan.
Use `bins.asSlice` for a Mir vector that shares ownership. A subview
such as `bins.asSlice[1 .. $]` retains the allocation. Both operations
share the original data without copying the elements.

`bins[]` borrows the native array. Keep an owner alive for every use
of that array. Returning `bins[]` from a function that owns the last
reference can leave the caller with a dangling slice, even in @safe code.
Return `bins` or `bins.asSlice` instead. Pass the owner directly to FFT
operations. Do not save a native slice of a temporary RC result.

Params:
    plan = Optional complex plan for N samples. Real transforms also
        accept a real plan.
    input = Samples or bins as shown above. Preserved unless used in place.
    n = Original sample count N for one-off allocating real inverses.
    allocator = Phobos allocator for the result and temporary storage.
    output = Mutable destination of the indicated shape. Keep it disjoint
        from input. Full complex transforms allow the same buffer for
        one-off calls and for prepared plans with inPlace enabled.
    work = Disjoint complex workspace. Omit to use the GC or pass null
        for zero available elements. For one-off calls use fftWorkspaceLength
        for both complex directions, rfftWorkspaceLength for real forward
        or irfftWorkspaceLength for real inverse. For a prepared plan use
        scratchLength, except for a real plan's forward transform
        (forwardScratchLength) or a complex plan's real transforms
        (realScratchLength). All counts are in complex elements.
Returns:
    GC and allocator calls return native arrays of the indicated shape.
    Dispose allocator results with the same allocator. Their try variants
    return an FftResult containing the array or a failure status and null.
    Destination calls return void. Their try variants return FftStatus.success
    or a failure code and leave the destination unchanged on validation failure.
Throws:
    Ordinary calls throw FftException on validation failure or short
    allocation. Allocator and external backend exceptions propagate
    through both forms. Execution attributes depend on the backend.
+/
module dfft_mir;

import dfft;
import std.complex : Complex;
import std.traits : Unqual, isArray, isDynamicArray;

private template Scalar(E : Complex!T, T) { alias Scalar = T; }

// Borrow only for the immediate operation. The input may own the last
// reference, even when the compiler would allow its native slice to escape.
private auto vector(A)(return scope ref A input)
{
    static if (is(A == typeof(null))) return null;
    else static if (isDynamicArray!(typeof(input[]))) return input[];
    else
    {
        import mir.ndslice.slice : Contiguous;
        static assert(A.N == 1 && A.kind == Contiguous, "Expected a contiguous vector");
        // https://github.com/dlang/dmd/issues/24145
        // Fixed upstream in https://github.com/dlang/dmd/pull/24150
        // With inlining, DMD can reuse the computed element count
        // as the constant 1 in the caller's subsequent status comparison.
        version (DigitalMars) pragma(inline, false);
        return input.lightScope.field;
    }
}

private auto transform(alias execute, O, T, I)(scope const(I)[] input,
    size_t expected, size_t length, size_t count)
{
    import mir.rc.array : RCArray;

    alias Result = FftResult!(RCArray!O);
    if (count == size_t.max) return Result(FftStatus.unsupportedLength);
    if (!length) return Result(FftStatus.invalidPlan);
    if (input.length != expected) return Result(FftStatus.lengthMismatch);
    auto output = RCArray!O(length);
    {
        scope work = RCArray!(Complex!T)(count);
        scope destination = output[];
        scope scratch = work[];
        const status = execute(input, destination, scratch);
        if (status != FftStatus.success) return Result(status);
    }
    return Result(FftStatus.success, output);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
        input = Preserved N samples.
    Returns: `RCArray!(Complex!T)` containing N unscaled bins.
        tryRcFft returns an FftResult with that owner or a failure status
        and an empty owner. Temporary storage is reference counted.
    Throws: rcFft throws FftException for invalid lengths or plans.
        Both variants propagate Mir allocation errors.
+/
auto rcFft(A)(scope auto ref A input) @safe
{
    return tryRcFft(input).orThrow();
}

/// ditto
auto tryRcFft(A)(scope auto ref A input) @safe nothrow @nogc
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    const count = fftWorkspaceLength!T(x.length);
    return transform!(dfft.tryFftInto, Complex!T, T)(x,
        x.length, x.length, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
        P = Prepared complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N samples.
    Returns: `RCArray!(Complex!T)` containing N unscaled bins.
        tryRcFft returns an FftResult with that owner or a failure status
        and an empty owner. Temporary storage is reference counted.
    Throws: rcFft throws FftException for invalid lengths or plans.
        Both variants propagate Mir allocation errors.
+/
auto rcFft(P, A)(ref const P plan, scope auto ref A input)
    if (__traits(hasMember, P, "scratchLength"))
{
    return tryRcFft(plan, input).orThrow();
}

/// ditto
auto tryRcFft(P, A)(ref const P plan, scope auto ref A input)
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    FftStatus execute(scope const(Complex!T)[] a, scope Complex!T[] b, scope Complex!T[] w)
    {
        return dfft.tryFftInto(plan, a, b, w);
    }
    const count = plan.scratchLength;
    return transform!(execute, Complex!T, T)(x,
        plan.length, plan.length, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
        input = Preserved N bins.
    Returns: `RCArray!(Complex!T)` containing N normalized samples.
        tryRcIfft returns an FftResult with that owner or a failure status
        and an empty owner. Temporary storage is reference counted.
    Throws: rcIfft throws FftException for invalid lengths or plans.
        Both variants propagate Mir allocation errors.
+/
auto rcIfft(A)(scope auto ref A input) @safe
{
    return tryRcIfft(input).orThrow();
}

/// ditto
auto tryRcIfft(A)(scope auto ref A input) @safe nothrow @nogc
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    const count = fftWorkspaceLength!T(x.length);
    return transform!(dfft.tryIfftInto, Complex!T, T)(x,
        x.length, x.length, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
        P = Prepared complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N bins.
    Returns: `RCArray!(Complex!T)` containing N normalized samples.
        tryRcIfft returns an FftResult with that owner or a failure status
        and an empty owner. Temporary storage is reference counted.
    Throws: rcIfft throws FftException for invalid lengths or plans.
        Both variants propagate Mir allocation errors.
+/
auto rcIfft(P, A)(ref const P plan, scope auto ref A input)
    if (__traits(hasMember, P, "scratchLength"))
{
    return tryRcIfft(plan, input).orThrow();
}

/// ditto
auto tryRcIfft(P, A)(ref const P plan, scope auto ref A input)
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    FftStatus execute(scope const(Complex!T)[] a, scope Complex!T[] b, scope Complex!T[] w)
    {
        return dfft.tryIfftInto(plan, a, b, w);
    }
    const count = plan.scratchLength;
    return transform!(execute, Complex!T, T)(x,
        plan.length, plan.length, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of T, T float, double or real.
        input = Preserved N samples.
    Returns: `RCArray!(Complex!T)` containing N / 2 + 1 unscaled bins.
        tryRcRfft returns an FftResult with that owner or a failure status
        and an empty owner. Temporary storage is reference counted.
    Throws: rcRfft throws FftException for invalid lengths or plans.
        Both variants propagate Mir allocation errors.
+/
auto rcRfft(A)(scope auto ref A input) @safe
{
    return tryRcRfft(input).orThrow();
}

/// ditto
auto tryRcRfft(A)(scope auto ref A input) @safe nothrow @nogc
{
    scope x = vector(input);
    alias T = Unqual!(typeof(x[0]));
    const count = rfftWorkspaceLength!T(x.length);
    return transform!(dfft.tryRfftInto, Complex!T, T)(x,
        x.length, x.length / 2 + 1, count);
}

///
version (dfft_mir_test)
@safe nothrow @nogc unittest
{
    double[4] x = [1, 2, 3, 4];
    auto bins = tryRcRfft(x);
    assert(bins.status == FftStatus.success);
    assert(bins.value.length == 3 && bins.value[0] == Sample(10, 0));
    auto back = tryRcIrfft(bins.value, x.length);
    assert(back.status == FftStatus.success && back.value[] == x[]);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of T, T float, double or real.
        P = Prepared real or complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N samples.
    Returns: `RCArray!(Complex!T)` containing N / 2 + 1 unscaled bins.
        tryRcRfft returns an FftResult with that owner or a failure status
        and an empty owner. Temporary storage is reference counted.
    Throws: rcRfft throws FftException for invalid lengths or plans.
        Both variants propagate Mir allocation errors.
+/
auto rcRfft(P, A)(ref const P plan, scope auto ref A input)
    if (__traits(hasMember, P, "scratchLength"))
{
    return tryRcRfft(plan, input).orThrow();
}

/// ditto
auto tryRcRfft(P, A)(ref const P plan, scope auto ref A input)
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Unqual!(typeof(x[0]));
    FftStatus execute(scope const(T)[] a, scope Complex!T[] b, scope Complex!T[] w)
    {
        return dfft.tryRfftInto(plan, a, b, w);
    }
    static if (__traits(hasMember, P, "realScratchLength")) const count = plan.realScratchLength;
    else const count = plan.forwardScratchLength;
    return transform!(execute, Complex!T, T)(x,
        plan.length, plan.length ? plan.length / 2 + 1 : 0, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
        input = Preserved N / 2 + 1 bins.
        n = Original positive sample count N.
    Returns: `RCArray!T` containing N normalized samples.
        tryRcIrfft returns an FftResult with that owner or a failure status
        and an empty owner. Temporary storage is reference counted.
    Throws: rcIrfft throws FftException for invalid lengths or plans.
        Both variants propagate Mir allocation errors.
+/
auto rcIrfft(A)(scope auto ref A input, size_t n) @safe
{
    return tryRcIrfft(input, n).orThrow();
}

/// ditto
auto tryRcIrfft(A)(scope auto ref A input, size_t n) @safe nothrow @nogc
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    const count = irfftWorkspaceLength!T(n);
    return transform!(dfft.tryIrfftInto, T, T)(x,
        n / 2 + 1, n, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
        P = Prepared real or complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N / 2 + 1 bins.
    Returns: `RCArray!T` containing N normalized samples.
        tryRcIrfft returns an FftResult with that owner or a failure status
        and an empty owner. Temporary storage is reference counted.
    Throws: rcIrfft throws FftException for invalid lengths or plans.
        Both variants propagate Mir allocation errors.
+/
auto rcIrfft(P, A)(ref const P plan, scope auto ref A input)
    if (__traits(hasMember, P, "scratchLength"))
{
    return tryRcIrfft(plan, input).orThrow();
}

/// ditto
auto tryRcIrfft(P, A)(ref const P plan, scope auto ref A input)
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    FftStatus execute(scope const(Complex!T)[] a, scope T[] b, scope Complex!T[] w)
    {
        return dfft.tryIrfftInto(plan, a, b, w);
    }
    static if (__traits(hasMember, P, "realScratchLength")) const count = plan.realScratchLength;
    else const count = plan.scratchLength;
    return transform!(execute, T, T)(x,
        plan.length / 2 + 1, plan.length, count);
}

// Slice.field is available only for contiguous views. Check rank and
// layout before asking Mir to instantiate it.
private template isVector(A)
{
    static if (!is(A == struct) || !is(typeof(A.init[])))
        enum isVector = false;
    else static if (isDynamicArray!(typeof(A.init[])))
        enum isVector = true;
    else static if (is(typeof(A.N)) && is(typeof(A.kind)))
        enum isVector = A.N == 1 && A.kind == typeof(A.kind).contiguous &&
            is(typeof(A.init.lightScope.field) : E[], E);
    else enum isVector = false;
}

private enum buffer(A) = isArray!A || isVector!A;

private template Operations(alias operation, alias tryOperation, alias allocate, alias tryAllocate,
    alias execute, alias attempt,
    bool inverseReal = false)
{
    static if (inverseReal)
    {
        /++ Params:
                A = Contiguous Mir vector or RCArray of complex bins.
                input = Preserved half spectrum of n / 2 + 1 bins.
                n = Original positive real sample count.
            Returns: GC array of n normalized samples.
                The try variant returns FftResult with this array or a failure status and null.
            Throws: The ordinary transform throws FftException for unsupported or inconsistent lengths.
        +/
        auto result(A)(scope auto ref A input, size_t n)
            if (isVector!A)
        {
            return operation(vector(input), n);
        }

        /// ditto
        auto tryResult(A)(scope auto ref A input, size_t n)
            if (isVector!A)
        {
            return tryOperation(vector(input), n);
        }

        /++ Params:
                B = Phobos allocator type.
                A = Contiguous Mir vector or RCArray of complex bins.
                allocator = Supplies the result and temporary storage.
                input = Preserved half spectrum of n / 2 + 1 bins.
                n = Original positive real sample count.
            Returns: Native array of n normalized samples.
                The try variant returns FftResult with this array or a failure status and null.
                Dispose successful results with allocator.
            Throws: The ordinary call throws FftException on validation or short allocation.
                Both variants propagate allocator exceptions.
        +/
        auto make(B, A)(ref B allocator, scope auto ref A input, size_t n)
            if (isVector!A)
        {
            return allocate(allocator, vector(input), n);
        }

        /// ditto
        auto tryMake(B, A)(ref B allocator, scope auto ref A input, size_t n)
            if (isVector!A)
        {
            return tryAllocate(allocator, vector(input), n);
        }
    }
    else
    {
        /++ Params:
                A = Contiguous Mir vector or RCArray of float, double, real or their complex counterparts.
                input = N samples or complex bins, preserved. N must be positive.
            Returns: GC array of N elements, or N / 2 + 1 complex bins for rfft.
                The try variant returns FftResult with this array or a failure status and null.
            Throws: The ordinary transform throws FftException for unsupported lengths.
        +/
        auto result(A)(scope auto ref A input)
            if (isVector!A)
        {
            return operation(vector(input));
        }

        /// ditto
        auto tryResult(A)(scope auto ref A input)
            if (isVector!A)
        {
            return tryOperation(vector(input));
        }

        /++ Params:
                B = Phobos allocator type.
                A = Contiguous Mir vector or RCArray.
                allocator = Supplies the result and temporary storage.
                input = N samples or complex bins, preserved.
            Returns: Native array of N elements or N / 2 + 1 bins for makeRfft.
                The try variant returns FftResult with this array or a failure status and null.
                Dispose successful results with allocator.
            Throws: The ordinary call throws FftException on validation or short allocation.
                Both variants propagate allocator exceptions.
        +/
        auto make(B, A)(ref B allocator, scope auto ref A input)
            if (isVector!A)
        {
            return allocate(allocator, vector(input));
        }

        /// ditto
        auto tryMake(B, A)(ref B allocator, scope auto ref A input)
            if (isVector!A)
        {
            return tryAllocate(allocator, vector(input));
        }
    }

    /++ Params:
            P = Compatible prepared plan type.
            A = Contiguous Mir vector or RCArray.
            plan = Plan for N samples.
            input = N samples or bins, or N / 2 + 1 bins for irfft. Preserved.
        Returns: GC array of N elements, or N / 2 + 1 complex bins for rfft.
            The try variant returns FftResult with this array or a failure status and null.
        Throws: The ordinary transform throws FftException for an invalid plan or inconsistent lengths.
    +/
    auto preparedResult(P, A)(ref const P plan, scope auto ref A input)
        if (__traits(hasMember, P, "scratchLength") && isVector!A)
    {
        return operation(plan, vector(input));
    }

    /// ditto
    auto tryPreparedResult(P, A)(ref const P plan, scope auto ref A input)
        if (__traits(hasMember, P, "scratchLength") && isVector!A)
    {
        return tryOperation(plan, vector(input));
    }

    /++ Params:
            P = Compatible prepared plan type.
            B = Phobos allocator type.
            A = Contiguous Mir vector or RCArray.
            plan = Plan for N samples.
            allocator = Supplies the result and scratch.
            input = N samples or bins, or N / 2 + 1 bins for makeIrfft. Preserved.
        Returns: Native array of N elements or N / 2 + 1 bins for makeRfft.
            The try variant returns FftResult with this array or a failure status and null.
            Dispose successful results with allocator.
        Throws: The ordinary call throws FftException on validation or short allocation.
            Both variants propagate allocator exceptions.
    +/
    auto preparedMake(P, B, A)(ref const P plan, ref B allocator, scope auto ref A input)
        if (__traits(hasMember, P, "scratchLength") && isVector!A)
    {
        return allocate(plan, allocator, vector(input));
    }

    /// ditto
    auto tryPreparedMake(P, B, A)(ref const P plan, ref B allocator, scope auto ref A input)
        if (__traits(hasMember, P, "scratchLength") && isVector!A)
    {
        return tryAllocate(plan, allocator, vector(input));
    }

    /++ Params:
            A, B = Native array, contiguous Mir vector or RCArray types.
            W = Optional workspace buffer type or typeof(null).
            input = N samples or bins, or N / 2 + 1 bins for irfftInto.
            output = Mutable destination of N elements or N / 2 + 1 bins for
                rfftInto. Only full complex transforms allow identical input and output.
            work = Disjoint complex workspace for tables and scratch. Omit to
                use the GC, or pass null for zero available elements.
        Returns: The ordinary call returns void. The try variant returns
            FftStatus.success or a failure code without writing.
        Throws: The ordinary call throws FftException for invalid buffers.
    +/
    void into(A, B, W...)(scope auto ref A input, scope auto ref B output,
        scope auto ref W work)
        if (accepts!(A, B, W))
    {
        static if (!W.length) return execute(vector(input), vector(output));
        else return execute(vector(input), vector(output), vector(work[0]));
    }

    /// ditto
    FftStatus tryInto(A, B, W...)(scope auto ref A input, scope auto ref B output,
        scope auto ref W work)
        if (accepts!(A, B, W))
    {
        static if (!W.length) return attempt(vector(input), vector(output));
        else return attempt(vector(input), vector(output), vector(work[0]));
    }

    /++ Params:
            P = Compatible prepared plan type.
            plan = Plan for N samples.
            A, B = Native array, contiguous Mir vector or RCArray types.
            W = Optional scratch buffer type or typeof(null).
            input = N samples or bins, or N / 2 + 1 bins for irfftInto.
            output = Mutable destination of N elements or N / 2 + 1 bins for
                rfftInto. Only full complex transforms allow identical input and output.
            work = Disjoint complex scratch. Omit to use the GC, or pass null
                for zero available elements.
        Returns: The ordinary call returns void. The try variant returns
            FftStatus.success or a failure code without writing.
        Throws: The ordinary call throws FftException for invalid buffers.
    +/
    void preparedInto(P, A, B, W...)(ref const P plan, scope auto ref A input,
        scope auto ref B output, scope auto ref W work)
        if (__traits(hasMember, P, "scratchLength") && accepts!(A, B, W))
    {
        static if (!W.length) return execute(plan, vector(input), vector(output));
        else return execute(plan, vector(input), vector(output), vector(work[0]));
    }

    /// ditto
    FftStatus tryPreparedInto(P, A, B, W...)(ref const P plan, scope auto ref A input,
        scope auto ref B output, scope auto ref W work)
        if (__traits(hasMember, P, "scratchLength") && accepts!(A, B, W))
    {
        static if (!W.length) return attempt(plan, vector(input), vector(output));
        else return attempt(plan, vector(input), vector(output), vector(work[0]));
    }

    private enum accepts(A, B, W...) = buffer!A && buffer!B &&
        (W.length == 0 || W.length == 1 && (buffer!(W[0]) || is(W[0] == typeof(null)))) &&
        (isVector!A || isVector!B || W.length == 1 && isVector!(W[0]));
}

// Alias each overload separately so imports of dfft and dfft_mir merge
// without hiding or duplicating the native operations.
private alias FftOps = Operations!(dfft.fft, dfft.tryFft, dfft.makeFft,
    dfft.tryMakeFft, dfft.fftInto, dfft.tryFftInto);
alias fft = FftOps.result;
alias fft = FftOps.preparedResult;
alias tryFft = FftOps.tryResult;
alias tryFft = FftOps.tryPreparedResult;
alias makeFft = FftOps.make;
alias makeFft = FftOps.preparedMake;
alias tryMakeFft = FftOps.tryMake;
alias tryMakeFft = FftOps.tryPreparedMake;
alias fftInto = FftOps.into;
alias fftInto = FftOps.preparedInto;
alias tryFftInto = FftOps.tryInto;
alias tryFftInto = FftOps.tryPreparedInto;

private alias IfftOps = Operations!(dfft.ifft, dfft.tryIfft, dfft.makeIfft,
    dfft.tryMakeIfft, dfft.ifftInto, dfft.tryIfftInto);
alias ifft = IfftOps.result;
alias ifft = IfftOps.preparedResult;
alias tryIfft = IfftOps.tryResult;
alias tryIfft = IfftOps.tryPreparedResult;
alias makeIfft = IfftOps.make;
alias makeIfft = IfftOps.preparedMake;
alias tryMakeIfft = IfftOps.tryMake;
alias tryMakeIfft = IfftOps.tryPreparedMake;
alias ifftInto = IfftOps.into;
alias ifftInto = IfftOps.preparedInto;
alias tryIfftInto = IfftOps.tryInto;
alias tryIfftInto = IfftOps.tryPreparedInto;

private alias RfftOps = Operations!(dfft.rfft, dfft.tryRfft, dfft.makeRfft,
    dfft.tryMakeRfft, dfft.rfftInto, dfft.tryRfftInto);
alias rfft = RfftOps.result;
alias rfft = RfftOps.preparedResult;
alias tryRfft = RfftOps.tryResult;
alias tryRfft = RfftOps.tryPreparedResult;
alias makeRfft = RfftOps.make;
alias makeRfft = RfftOps.preparedMake;
alias tryMakeRfft = RfftOps.tryMake;
alias tryMakeRfft = RfftOps.tryPreparedMake;
alias rfftInto = RfftOps.into;
alias rfftInto = RfftOps.preparedInto;
alias tryRfftInto = RfftOps.tryInto;
alias tryRfftInto = RfftOps.tryPreparedInto;

private alias IrfftOps = Operations!(dfft.irfft, dfft.tryIrfft, dfft.makeIrfft,
    dfft.tryMakeIrfft, dfft.irfftInto, dfft.tryIrfftInto, true);
alias irfft = IrfftOps.result;
alias irfft = IrfftOps.preparedResult;
alias tryIrfft = IrfftOps.tryResult;
alias tryIrfft = IrfftOps.tryPreparedResult;
alias makeIrfft = IrfftOps.make;
alias makeIrfft = IrfftOps.preparedMake;
alias tryMakeIrfft = IrfftOps.tryMake;
alias tryMakeIrfft = IrfftOps.tryPreparedMake;
alias irfftInto = IrfftOps.into;
alias irfftInto = IrfftOps.preparedInto;
alias tryIrfftInto = IrfftOps.tryInto;
alias tryIrfftInto = IrfftOps.tryPreparedInto;
