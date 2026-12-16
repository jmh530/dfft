/// Optional reference-counted results. Instantiating these functions requires mir-algorithm.
module dfft_mir;

import dfft;
import std.complex : Complex;
import std.traits : Unqual, isDynamicArray;

private template Scalar(E : Complex!T, T) { alias Scalar = T; }

private auto vector(A)(return scope ref A input)
{
    static if (isDynamicArray!(typeof(input[]))) return input[];
    else
    {
        import mir.ndslice.slice : Contiguous;
        static assert(A.N == 1 && A.kind == Contiguous, "Expected a contiguous vector");
        return input.lightScope.field;
    }
}

private auto transform(alias execute, O, T, A, I)(scope const(I)[] input,
    size_t length, size_t count) @safe @nogc
{
    import mir.rc.array : RCArray;

    RCArray!O output;
    if (length && count != size_t.max)
    {
        output = RCArray!O(length);
        auto work = RCArray!(Complex!T)(count);
        if (!execute(input, output[], work[])) output = typeof(output).init;
    }
    static if (isDynamicArray!(typeof(A.init[]))) return output;
    else return output.asSlice;
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        input = Preserved N samples.
    Returns: N unscaled bins in an RCArray for arrays or an RC slice
        for Mir vectors. Invalid lengths give an empty result. Temporary storage is RC.
    Throws: Propagates Mir allocation errors.
+/
auto rcFft(A)(scope auto ref A input) @safe @nogc
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    const count = fftWorkspaceLength!T(x.length);
    return transform!(fftInto, Complex!T, T, A)(x,
        x.length, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        P = Prepared complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N samples.
    Returns: N unscaled bins in an RCArray for arrays or an RC slice
        for Mir vectors. Invalid lengths give an empty result. Temporary storage is RC.
    Throws: Propagates Mir allocation errors.
+/
auto rcFft(P, A)(ref const P plan, scope auto ref A input) @safe @nogc
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    bool execute(scope const(Complex!T)[] a, scope Complex!T[] b, scope Complex!T[] w)
        @safe @nogc
    {
        return fftInto(plan, a, b, w);
    }
    const count = plan.scratchLength;
    return transform!(execute, Complex!T, T, A)(x,
        x.length == plan.length ? plan.length : 0, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        input = Preserved N bins.
    Returns: N normalized samples in an RCArray for arrays or an RC slice
        for Mir vectors. Invalid lengths give an empty result. Temporary storage is RC.
    Throws: Propagates Mir allocation errors.
+/
auto rcIfft(A)(scope auto ref A input) @safe @nogc
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    const count = fftWorkspaceLength!T(x.length);
    return transform!(ifftInto, Complex!T, T, A)(x,
        x.length, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        P = Prepared complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N bins.
    Returns: N normalized samples in an RCArray for arrays or an RC slice
        for Mir vectors. Invalid lengths give an empty result. Temporary storage is RC.
    Throws: Propagates Mir allocation errors.
+/
auto rcIfft(P, A)(ref const P plan, scope auto ref A input) @safe @nogc
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    bool execute(scope const(Complex!T)[] a, scope Complex!T[] b, scope Complex!T[] w)
        @safe @nogc
    {
        return ifftInto(plan, a, b, w);
    }
    const count = plan.scratchLength;
    return transform!(execute, Complex!T, T, A)(x,
        x.length == plan.length ? plan.length : 0, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of T, T float or double.
        input = Preserved N samples.
    Returns: N / 2 + 1 unscaled bins in an RCArray for arrays or an RC slice
        for Mir vectors. Invalid lengths give an empty result. Temporary storage is RC.
    Throws: Propagates Mir allocation errors.
+/
auto rcRfft(A)(scope auto ref A input) @safe @nogc
{
    scope x = vector(input);
    alias T = Unqual!(typeof(x[0]));
    const count = rfftWorkspaceLength!T(x.length);
    return transform!(rfftInto, Complex!T, T, A)(x,
        x.length / 2 + 1, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of T, T float or double.
        P = Prepared real or complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N samples.
    Returns: N / 2 + 1 unscaled bins in an RCArray for arrays or an RC slice
        for Mir vectors. Invalid lengths give an empty result. Temporary storage is RC.
    Throws: Propagates Mir allocation errors.
+/
auto rcRfft(P, A)(ref const P plan, scope auto ref A input) @safe @nogc
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Unqual!(typeof(x[0]));
    bool execute(scope const(T)[] a, scope Complex!T[] b, scope Complex!T[] w)
        @safe @nogc
    {
        return rfftInto(plan, a, b, w);
    }
    static if (__traits(hasMember, P, "realScratchLength")) const count = plan.realScratchLength;
    else const count = plan.forwardScratchLength;
    return transform!(execute, Complex!T, T, A)(x,
        x.length == plan.length ? plan.length / 2 + 1 : 0, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        input = Preserved N / 2 + 1 bins.
        n = Original positive sample count N.
    Returns: N normalized samples in an RCArray for arrays or an RC slice
        for Mir vectors. Invalid lengths give an empty result. Temporary storage is RC.
    Throws: Propagates Mir allocation errors.
+/
auto rcIrfft(A)(scope auto ref A input, size_t n) @safe @nogc
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    const count = irfftWorkspaceLength!T(n);
    return transform!(irfftInto, T, T, A)(x,
        x.length == n / 2 + 1 ? n : 0, count);
}

/++ Params:
        A = Native array, RCArray or contiguous Mir vector of Complex!T, T float or double.
        P = Prepared real or complex plan type.
        plan = Reusable plan for N samples.
        input = Preserved N / 2 + 1 bins.
    Returns: N normalized samples in an RCArray for arrays or an RC slice
        for Mir vectors. Invalid lengths give an empty result. Temporary storage is RC.
    Throws: Propagates Mir allocation errors.
+/
auto rcIrfft(P, A)(ref const P plan, scope auto ref A input) @safe @nogc
    if (__traits(hasMember, P, "scratchLength"))
{
    scope x = vector(input);
    alias T = Scalar!(Unqual!(typeof(x[0])));
    bool execute(scope const(Complex!T)[] a, scope T[] b, scope Complex!T[] w)
        @safe @nogc
    {
        return irfftInto(plan, a, b, w);
    }
    static if (__traits(hasMember, P, "realScratchLength")) const count = plan.realScratchLength;
    else const count = plan.scratchLength;
    return transform!(execute, T, T, A)(x,
        x.length == plan.length / 2 + 1 ? plan.length : 0, count);
}
