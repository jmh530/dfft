/++
Contiguous Mir buffers and reference-counted FFT results.

All RC transforms return an RCArray, including calls on a prepared plan.
Use `bins.asSlice` for a Mir vector that shares ownership. A subview
such as `bins.asSlice[1 .. $]` retains the allocation. Both operations
share the original data without copying the elements.

`bins[]` borrows the native array. Keep an owner alive for every use
of that array. Returning `bins[]` from a function that owns the last
reference can leave the caller with a dangling slice, even in @safe code.
Return `bins` or `bins.asSlice` instead.
+/
module dfft_mir;

import dfft;
import std.complex : Complex;
import std.traits : Unqual, isArray, isDynamicArray;

private template Scalar(E : Complex!T, T) { alias Scalar = T; }

private auto vector(A)(return scope ref A input)
{
    static if (is(A == typeof(null))) return null;
    else static if (isDynamicArray!(typeof(input[]))) return input[];
    else
    {
        import mir.ndslice.slice : Contiguous;
        static assert(A.N == 1 && A.kind == Contiguous, "Expected a contiguous vector");
        return input.lightScope.field;
    }
}

private auto transform(alias execute, O, T, I)(scope const(I)[] input,
    size_t length, size_t count) @safe @nogc
{
    import mir.rc.array : RCArray;

    RCArray!O output;
    if (length && count != size_t.max)
    {
        output = RCArray!O(length);
        auto work = RCArray!(Complex!T)(count);
        if (execute(input, output[], work[]) != FftStatus.success)
            output = typeof(output).init;
    }
    return output;
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        input = Preserved N samples.
    Returns: `RCArray!(Complex!T)` containing N unscaled bins.
        Invalid lengths give an empty owner. Temporary storage is reference counted.
    Throws: Propagates Mir allocation errors.
+/
auto rcFft(A)(scope auto ref A input) @safe @nogc
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    const count = fftWorkspaceLength!T(x.length);
    return transform!(dfft.tryFftInto, Complex!T, T)(x,
        x.length, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        P = Prepared complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N samples.
    Returns: `RCArray!(Complex!T)` containing N unscaled bins.
        Invalid lengths give an empty owner. Temporary storage is reference counted.
    Throws: Propagates Mir allocation errors.
+/
auto rcFft(P, A)(ref const P plan, scope auto ref A input) @safe @nogc
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    FftStatus execute(scope const(Complex!T)[] a, scope Complex!T[] b, scope Complex!T[] w)
        @safe @nogc
    {
        return dfft.tryFftInto(plan, a, b, w);
    }
    const count = plan.scratchLength;
    return transform!(execute, Complex!T, T)(x,
        x.length == plan.length ? plan.length : 0, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        input = Preserved N bins.
    Returns: `RCArray!(Complex!T)` containing N normalized samples.
        Invalid lengths give an empty owner. Temporary storage is reference counted.
    Throws: Propagates Mir allocation errors.
+/
auto rcIfft(A)(scope auto ref A input) @safe @nogc
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    const count = fftWorkspaceLength!T(x.length);
    return transform!(dfft.tryIfftInto, Complex!T, T)(x,
        x.length, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        P = Prepared complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N bins.
    Returns: `RCArray!(Complex!T)` containing N normalized samples.
        Invalid lengths give an empty owner. Temporary storage is reference counted.
    Throws: Propagates Mir allocation errors.
+/
auto rcIfft(P, A)(ref const P plan, scope auto ref A input) @safe @nogc
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    FftStatus execute(scope const(Complex!T)[] a, scope Complex!T[] b, scope Complex!T[] w)
        @safe @nogc
    {
        return dfft.tryIfftInto(plan, a, b, w);
    }
    const count = plan.scratchLength;
    return transform!(execute, Complex!T, T)(x,
        x.length == plan.length ? plan.length : 0, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of T, T float or double.
        input = Preserved N samples.
    Returns: `RCArray!(Complex!T)` containing N / 2 + 1 unscaled bins.
        Invalid lengths give an empty owner. Temporary storage is reference counted.
    Throws: Propagates Mir allocation errors.
+/
auto rcRfft(A)(scope auto ref A input) @safe @nogc
{
    scope x = vector(input);
    alias T = Unqual!(typeof(x[0]));
    const count = rfftWorkspaceLength!T(x.length);
    return transform!(dfft.tryRfftInto, Complex!T, T)(x,
        x.length / 2 + 1, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of T, T float or double.
        P = Prepared real or complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N samples.
    Returns: `RCArray!(Complex!T)` containing N / 2 + 1 unscaled bins.
        Invalid lengths give an empty owner. Temporary storage is reference counted.
    Throws: Propagates Mir allocation errors.
+/
auto rcRfft(P, A)(ref const P plan, scope auto ref A input) @safe @nogc
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Unqual!(typeof(x[0]));
    FftStatus execute(scope const(T)[] a, scope Complex!T[] b, scope Complex!T[] w)
        @safe @nogc
    {
        return dfft.tryRfftInto(plan, a, b, w);
    }
    static if (__traits(hasMember, P, "realScratchLength")) const count = plan.realScratchLength;
    else const count = plan.forwardScratchLength;
    return transform!(execute, Complex!T, T)(x,
        x.length == plan.length ? plan.length / 2 + 1 : 0, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        input = Preserved N / 2 + 1 bins.
        n = Original positive sample count N.
    Returns: `RCArray!T` containing N normalized samples.
        Invalid lengths give an empty owner. Temporary storage is reference counted.
    Throws: Propagates Mir allocation errors.
+/
auto rcIrfft(A)(scope auto ref A input, size_t n) @safe @nogc
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    const count = irfftWorkspaceLength!T(n);
    return transform!(dfft.tryIrfftInto, T, T)(x,
        x.length == n / 2 + 1 ? n : 0, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        P = Prepared real or complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N / 2 + 1 bins.
    Returns: `RCArray!T` containing N normalized samples.
        Invalid lengths give an empty owner. Temporary storage is reference counted.
    Throws: Propagates Mir allocation errors.
+/
auto rcIrfft(P, A)(ref const P plan, scope auto ref A input) @safe @nogc
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    FftStatus execute(scope const(Complex!T)[] a, scope T[] b, scope Complex!T[] w)
        @safe @nogc
    {
        return dfft.tryIrfftInto(plan, a, b, w);
    }
    static if (__traits(hasMember, P, "realScratchLength")) const count = plan.realScratchLength;
    else const count = plan.scratchLength;
    return transform!(execute, T, T)(x,
        x.length == plan.length / 2 + 1 ? plan.length : 0, count);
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

private template Operations(alias operation, alias allocate, alias execute, alias attempt,
    bool inverseReal = false)
{
    static if (inverseReal)
    {
        /++ Params:
                A = Contiguous Mir vector or RCArray of complex bins.
                input = Preserved half spectrum of n / 2 + 1 bins.
                n = Original positive real sample count.
            Returns: GC array of n normalized samples.
            Throws: Exception for unsupported or inconsistent lengths.
        +/
        auto result(A)(scope auto ref A input, size_t n)
            if (isVector!A)
        {
            return operation(vector(input), n);
        }

        /++ Params:
                B = Phobos allocator type.
                A = Contiguous Mir vector or RCArray of complex bins.
                allocator = Supplies the result and temporary storage.
                input = Preserved half spectrum of n / 2 + 1 bins.
                n = Original positive real sample count.
            Returns: Native array of n normalized samples to dispose with allocator,
                or null for invalid lengths or short allocations.
            Throws: Propagates allocator exceptions.
        +/
        auto make(B, A)(ref B allocator, scope auto ref A input, size_t n)
            if (isVector!A)
        {
            return allocate(allocator, vector(input), n);
        }
    }
    else
    {
        /++ Params:
                A = Contiguous Mir vector or RCArray of float, double or complex values.
                input = N samples or complex bins, preserved. N must be positive.
            Returns: GC array of N elements, or N / 2 + 1 complex bins for rfft.
            Throws: Exception for unsupported lengths.
        +/
        auto result(A)(scope auto ref A input)
            if (isVector!A)
        {
            return operation(vector(input));
        }

        /++ Params:
                B = Phobos allocator type.
                A = Contiguous Mir vector or RCArray.
                allocator = Supplies the result and temporary storage.
                input = N samples or complex bins, preserved.
            Returns: Native array of N elements or N / 2 + 1 bins for makeRfft.
                Dispose with allocator. Invalid lengths and short allocations return null.
            Throws: Propagates allocator exceptions.
        +/
        auto make(B, A)(ref B allocator, scope auto ref A input)
            if (isVector!A)
        {
            return allocate(allocator, vector(input));
        }
    }

    /++ Params:
            P = Compatible prepared plan type.
            A = Contiguous Mir vector or RCArray.
            plan = Plan for N samples.
            input = N samples or bins, or N / 2 + 1 bins for irfft. Preserved.
        Returns: GC array of N elements, or N / 2 + 1 complex bins for rfft.
        Throws: Exception for an invalid plan or inconsistent lengths.
    +/
    auto preparedResult(P, A)(ref const P plan, scope auto ref A input)
        if (__traits(hasMember, P, "scratchLength") && isVector!A)
    {
        return operation(plan, vector(input));
    }

    /++ Params:
            P = Compatible prepared plan type.
            B = Phobos allocator type.
            A = Contiguous Mir vector or RCArray.
            plan = Plan for N samples.
            allocator = Supplies the result and scratch.
            input = N samples or bins, or N / 2 + 1 bins for makeIrfft. Preserved.
        Returns: Native array of N elements or N / 2 + 1 bins for makeRfft.
            Dispose with allocator. Invalid lengths and short allocations return null.
        Throws: Propagates allocator exceptions.
    +/
    auto preparedMake(P, B, A)(ref const P plan, ref B allocator, scope auto ref A input)
        if (__traits(hasMember, P, "scratchLength") && isVector!A)
    {
        return allocate(plan, allocator, vector(input));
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
private alias FftOps = Operations!(dfft.fft, dfft.makeFft, dfft.fftInto, dfft.tryFftInto);
alias fft = FftOps.result;
alias fft = FftOps.preparedResult;
alias makeFft = FftOps.make;
alias makeFft = FftOps.preparedMake;
alias fftInto = FftOps.into;
alias fftInto = FftOps.preparedInto;
alias tryFftInto = FftOps.tryInto;
alias tryFftInto = FftOps.tryPreparedInto;

private alias IfftOps = Operations!(dfft.ifft, dfft.makeIfft, dfft.ifftInto, dfft.tryIfftInto);
alias ifft = IfftOps.result;
alias ifft = IfftOps.preparedResult;
alias makeIfft = IfftOps.make;
alias makeIfft = IfftOps.preparedMake;
alias ifftInto = IfftOps.into;
alias ifftInto = IfftOps.preparedInto;
alias tryIfftInto = IfftOps.tryInto;
alias tryIfftInto = IfftOps.tryPreparedInto;

private alias RfftOps = Operations!(dfft.rfft, dfft.makeRfft, dfft.rfftInto, dfft.tryRfftInto);
alias rfft = RfftOps.result;
alias rfft = RfftOps.preparedResult;
alias makeRfft = RfftOps.make;
alias makeRfft = RfftOps.preparedMake;
alias rfftInto = RfftOps.into;
alias rfftInto = RfftOps.preparedInto;
alias tryRfftInto = RfftOps.tryInto;
alias tryRfftInto = RfftOps.tryPreparedInto;

private alias IrfftOps = Operations!(dfft.irfft, dfft.makeIrfft, dfft.irfftInto, dfft.tryIrfftInto, true);
alias irfft = IrfftOps.result;
alias irfft = IrfftOps.preparedResult;
alias makeIrfft = IrfftOps.make;
alias makeIrfft = IrfftOps.preparedMake;
alias irfftInto = IrfftOps.into;
alias irfftInto = IrfftOps.preparedInto;
alias tryIrfftInto = IrfftOps.tryInto;
alias tryIrfftInto = IrfftOps.tryPreparedInto;
