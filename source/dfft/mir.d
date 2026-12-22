/++
Contiguous Mir buffers and reference-counted FFT results.

Import both dfft and dfft.mir. The overloads below accept a contiguous
one-dimensional Mir slice or RCArray. Destination calls can mix these
with native arrays. All buffers use the same underlying precision,
float, double or real.

$(H2 Transform calls)
For the calls in this table, at least one input, output or workspace
buffer must be a Mir buffer to select a Mir overload. A Mir input alone
does not give the result reference-counted storage.

$(TABLE
    $(TR $(TH Storage) $(TH Ordinary call) $(TH Status check))
    $(TR $(TD GC)
        $(TD $(LINK2 #fft,`fft(input)`))
        $(TD $(LINK2 #tryFft,`tryFft(input)`)))
    $(TR $(TD Allocator)
        $(TD $(LINK2 #makeFft,`makeFft(allocator, input)`))
        $(TD $(LINK2 #tryMakeFft,`tryMakeFft(allocator, input)`)))
    $(TR $(TD Destination)
        $(TD $(LINK2 #fftInto,`fftInto(input, output, work)`))
        $(TD $(LINK2 #tryFftInto,`tryFftInto(input, output, work)`)))
    $(TR $(TD GC)
        $(TD $(LINK2 #ifft,`ifft(input)`))
        $(TD $(LINK2 #tryIfft,`tryIfft(input)`)))
    $(TR $(TD Allocator)
        $(TD $(LINK2 #makeIfft,`makeIfft(allocator, input)`))
        $(TD $(LINK2 #tryMakeIfft,`tryMakeIfft(allocator, input)`)))
    $(TR $(TD Destination)
        $(TD $(LINK2 #ifftInto,`ifftInto(input, output, work)`))
        $(TD $(LINK2 #tryIfftInto,`tryIfftInto(input, output, work)`)))
    $(TR $(TD GC)
        $(TD $(LINK2 #rfft,`rfft(input)`))
        $(TD $(LINK2 #tryRfft,`tryRfft(input)`)))
    $(TR $(TD Allocator)
        $(TD $(LINK2 #makeRfft,`makeRfft(allocator, input)`))
        $(TD $(LINK2 #tryMakeRfft,`tryMakeRfft(allocator, input)`)))
    $(TR $(TD Destination)
        $(TD $(LINK2 #rfftInto,`rfftInto(input, output, work)`))
        $(TD $(LINK2 #tryRfftInto,`tryRfftInto(input, output, work)`)))
    $(TR $(TD GC)
        $(TD $(LINK2 #irfft,`irfft(input, n)`))
        $(TD $(LINK2 #tryIrfft,`tryIrfft(input, n)`)))
    $(TR $(TD Allocator)
        $(TD $(LINK2 #makeIrfft,`makeIrfft(allocator, input, n)`))
        $(TD $(LINK2 #tryMakeIrfft,`tryMakeIrfft(allocator, input, n)`)))
    $(TR $(TD Destination)
        $(TD $(LINK2 #irfftInto,`irfftInto(input, output, work)`))
        $(TD $(LINK2 #tryIrfftInto,`tryIrfftInto(input, output, work)`)))
)

Prefix a call with `plan.` to reuse initialized coefficients.
For the real inverse, omit the length when using a plan, as in
`plan.irfft(input)` or `plan.tryMakeIrfft(allocator, input)`.
One-off `irfftInto` calls infer the sample count from the output length.
With a plan, the output length must match `plan.length`.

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
Use these calls with either native or Mir input to get an `RCArray`.
The `try` variants return an `FftResult` containing the owner on success.

$(TABLE
    $(TR $(TH Transform) $(TH Ordinary call) $(TH Status check))
    $(TR $(TD Complex forward)
        $(TD $(LINK2 #rcFft,`rcFft(input)`))
        $(TD $(LINK2 #tryRcFft,`tryRcFft(input)`)))
    $(TR $(TD Complex inverse)
        $(TD $(LINK2 #rcIfft,`rcIfft(input)`))
        $(TD $(LINK2 #tryRcIfft,`tryRcIfft(input)`)))
    $(TR $(TD Real forward)
        $(TD $(LINK2 #rcRfft,`rcRfft(input)`))
        $(TD $(LINK2 #tryRcRfft,`tryRcRfft(input)`)))
    $(TR $(TD Real inverse)
        $(TD $(LINK2 #rcIrfft,`rcIrfft(input, n)`))
        $(TD $(LINK2 #tryRcIrfft,`tryRcIrfft(input, n)`)))
)

With a prepared plan, use `plan.rcRfft(input)` and `plan.rcIrfft(bins)`.
Use `bins.asSlice` for a Mir vector that shares ownership. A subview
such as `bins.asSlice[1 .. $]` retains the allocation. Both operations
share the original data without copying the elements.

`bins[]` borrows the native array. Keep an owner alive for every use
of that array. Returning `bins[]` from a function that owns the last
reference can leave the caller with a dangling slice, even in @safe code.
Return `bins` or `bins.asSlice` instead. Pass the owner directly to FFT
operations. Do not save a native slice of a temporary RC result.

$(H2 Calling the overloads)
The GC, allocator and destination overloads use aliases to share code.
Their summaries show how to call them. Each transform accepts a one-off call or
a prepared plan. In the signatures, `T` is the sample component type
(`float`, `double` or `real`) and `N` is the positive signal length.

When supplying buffers, keep the workspace disjoint from input and output.
Omit it to let dfft allocate temporary storage, or pass `null` for zero
available elements. A backend may allocate or throw even in a `try` call.
Only validation failures guarantee that the destination is unchanged.
+/
module dfft.mir;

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

/++
Transform complex samples into frequency bins.

The returned reference-counted array owns its data. Keep it alive while
using a borrowed slice.

Params:
    A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
    input = Preserved N samples.
Returns: `RCArray!(Complex!T)` containing N unscaled bins.
    tryRcFft returns an FftResult with that owner or a failure status
    and an empty owner. Temporary storage is reference counted.
Throws: rcFft throws FftException for invalid lengths.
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

/++
Transform complex samples into frequency bins with a plan.

The returned reference-counted array owns its data. Keep it alive while
using a borrowed slice.

Params:
    A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
    P = Prepared complex plan type.
    plan = Reusable plan for N samples.
    input = Preserved N samples.
Returns: `RCArray!(Complex!T)` containing N unscaled bins.
    tryRcFft returns an FftResult with that owner or a failure status
    and an empty owner. Temporary storage is reference counted.
Throws: rcFft throws FftException for invalid lengths or plans.
    Both variants propagate Mir allocation errors.
    Both calls also propagate exceptions from an external kernel.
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

/++
Recover complex samples from the full spectrum.

The returned reference-counted array owns its data. Keep it alive while
using a borrowed slice.

Params:
    A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
    input = Preserved N bins.
Returns: `RCArray!(Complex!T)` containing N normalized samples.
    tryRcIfft returns an FftResult with that owner or a failure status
    and an empty owner. Temporary storage is reference counted.
Throws: rcIfft throws FftException for invalid lengths.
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

/++
Recover complex samples from the full spectrum with a plan.

The returned reference-counted array owns its data. Keep it alive while
using a borrowed slice.

Params:
    A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
    P = Prepared complex plan type.
    plan = Reusable plan for N samples.
    input = Preserved N bins.
Returns: `RCArray!(Complex!T)` containing N normalized samples.
    tryRcIfft returns an FftResult with that owner or a failure status
    and an empty owner. Temporary storage is reference counted.
Throws: rcIfft throws FftException for invalid lengths or plans.
    Both variants propagate Mir allocation errors.
    Both calls also propagate exceptions from an external kernel.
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

/++
Compute the nonnegative frequencies of a real signal.

The returned reference-counted array owns its data. Keep it alive while
using a borrowed slice.

Params:
    A = Native array, RCArray or contiguous Mir vector of T, T float, double or real.
    input = Preserved N samples.
Returns: `RCArray!(Complex!T)` containing N / 2 + 1 unscaled bins.
    tryRcRfft returns an FftResult with that owner or a failure status
    and an empty owner. Temporary storage is reference counted.
Throws: rcRfft throws FftException for invalid lengths.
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

/++
Compute the nonnegative frequencies of a real signal with a plan.

The returned reference-counted array owns its data. Keep it alive while
using a borrowed slice.

Params:
    A = Native array, RCArray or contiguous Mir vector of T, T float, double or real.
    P = Prepared real or complex plan type.
    plan = Reusable plan for N samples.
    input = Preserved N samples.
Returns: `RCArray!(Complex!T)` containing N / 2 + 1 unscaled bins.
    tryRcRfft returns an FftResult with that owner or a failure status
    and an empty owner. Temporary storage is reference counted.
Throws: rcRfft throws FftException for invalid lengths or plans.
    Both variants propagate Mir allocation errors.
    Both calls also propagate exceptions from an external kernel.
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

/++
Reconstruct a real signal from its nonnegative frequencies.

The returned reference-counted array owns its data. Keep it alive while
using a borrowed slice.

Params:
    A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
    input = Preserved N / 2 + 1 bins.
    n = Original positive sample count N.
Returns: `RCArray!T` containing N normalized samples.
    tryRcIrfft returns an FftResult with that owner or a failure status
    and an empty owner. Temporary storage is reference counted.
Throws: rcIrfft throws FftException for invalid lengths.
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

/++
Reconstruct a real signal from its nonnegative frequencies with a plan.

The returned reference-counted array owns its data. Keep it alive while
using a borrowed slice.

Params:
    A = Native array, RCArray or contiguous Mir vector of Complex!T, T float, double or real.
    P = Prepared real or complex plan type.
    plan = Reusable plan for N samples.
    input = Preserved N / 2 + 1 bins.
Returns: `RCArray!T` containing N normalized samples.
    tryRcIrfft returns an FftResult with that owner or a failure status
    and an empty owner. Temporary storage is reference counted.
Throws: rcIrfft throws FftException for invalid lengths or plans.
    Both variants propagate Mir allocation errors.
    Both calls also propagate exceptions from an external kernel.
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
        auto result(A)(scope auto ref A input, size_t n)
            if (isVector!A)
        {
            return operation(vector(input), n);
        }

        auto tryResult(A)(scope auto ref A input, size_t n)
            if (isVector!A)
        {
            return tryOperation(vector(input), n);
        }

        auto make(B, A)(ref B allocator, scope auto ref A input, size_t n)
            if (isVector!A)
        {
            return allocate(allocator, vector(input), n);
        }

        auto tryMake(B, A)(ref B allocator, scope auto ref A input, size_t n)
            if (isVector!A)
        {
            return tryAllocate(allocator, vector(input), n);
        }
    }
    else
    {
        auto result(A)(scope auto ref A input)
            if (isVector!A)
        {
            return operation(vector(input));
        }

        auto tryResult(A)(scope auto ref A input)
            if (isVector!A)
        {
            return tryOperation(vector(input));
        }

        auto make(B, A)(ref B allocator, scope auto ref A input)
            if (isVector!A)
        {
            return allocate(allocator, vector(input));
        }

        auto tryMake(B, A)(ref B allocator, scope auto ref A input)
            if (isVector!A)
        {
            return tryAllocate(allocator, vector(input));
        }
    }

    auto preparedResult(P, A)(ref const P plan, scope auto ref A input)
        if (__traits(hasMember, P, "scratchLength") && isVector!A)
    {
        return operation(plan, vector(input));
    }

    auto tryPreparedResult(P, A)(ref const P plan, scope auto ref A input)
        if (__traits(hasMember, P, "scratchLength") && isVector!A)
    {
        return tryOperation(plan, vector(input));
    }

    auto preparedMake(P, B, A)(ref const P plan, ref B allocator, scope auto ref A input)
        if (__traits(hasMember, P, "scratchLength") && isVector!A)
    {
        return allocate(plan, allocator, vector(input));
    }

    auto tryPreparedMake(P, B, A)(ref const P plan, ref B allocator, scope auto ref A input)
        if (__traits(hasMember, P, "scratchLength") && isVector!A)
    {
        return tryAllocate(plan, allocator, vector(input));
    }

    void into(A, B, W...)(scope auto ref A input, scope auto ref B output,
        scope auto ref W work)
        if (accepts!(A, B, W))
    {
        static if (!W.length) return execute(vector(input), vector(output));
        else return execute(vector(input), vector(output), vector(work[0]));
    }

    FftStatus tryInto(A, B, W...)(scope auto ref A input, scope auto ref B output,
        scope auto ref W work)
        if (accepts!(A, B, W))
    {
        static if (!W.length) return attempt(vector(input), vector(output));
        else return attempt(vector(input), vector(output), vector(work[0]));
    }

    void preparedInto(P, A, B, W...)(ref const P plan, scope auto ref A input,
        scope auto ref B output, scope auto ref W work)
        if (__traits(hasMember, P, "scratchLength") && accepts!(A, B, W))
    {
        static if (!W.length) return execute(plan, vector(input), vector(output));
        else return execute(plan, vector(input), vector(output), vector(work[0]));
    }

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

// Ddoc validates Params against the alias itself, which has no parameters.
// Use explicit parameter tables here to keep documentation builds warning-free.
// Alias each overload separately so imports of dfft and dfft.mir merge
// without hiding or duplicating the native operations.
private alias FftOps = Operations!(dfft.fft, dfft.tryFft, dfft.makeFft,
    dfft.tryMakeFft, dfft.fftInto, dfft.tryFftInto);

/++
`fft(input)` computes the full complex spectrum.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `input`) $(TD N complex samples, preserved.))
)
Returns:
    A garbage-collected `Complex!T[]` containing N unscaled complex bins.
Throws:
    `FftException` on validation failure.
+/
alias fft = FftOps.result;

/++
`plan.fft(input)` computes the full complex spectrum.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `input`) $(TD N complex samples, preserved.))
)
Returns:
    A garbage-collected `Complex!T[]` containing N unscaled complex bins.
Throws:
    `FftException` on validation failure. External kernel exceptions propagate.
+/
alias fft = FftOps.preparedResult;

/++
`tryFft(input)` computes the full complex spectrum.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `input`) $(TD N complex samples, preserved.))
)
Returns:
    An `FftResult` with a garbage-collected `Complex!T[]` containing N
    unscaled complex bins. On failure, the status identifies the error and the
    array is null.
+/
alias tryFft = FftOps.tryResult;

/++
`plan.tryFft(input)` computes the full complex spectrum.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `input`) $(TD N complex samples, preserved.))
)
Returns:
    An `FftResult` with a garbage-collected `Complex!T[]` containing N
    unscaled complex bins. On failure, the status identifies the error and the
    array is null.
Throws:
    External kernel exceptions propagate.
+/
alias tryFft = FftOps.tryPreparedResult;

/++
`makeFft(allocator, input)` computes the full complex spectrum.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N complex samples, preserved.))
)
Returns:
    An allocator-backed `Complex!T[]` containing N unscaled complex bins.
Throws:
    `FftException` on validation failure or short allocation. Allocator
    exceptions propagate.
+/
alias makeFft = FftOps.make;

/++
`plan.makeFft(allocator, input)` computes the full complex spectrum.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N complex samples, preserved.))
)
Returns:
    An allocator-backed `Complex!T[]` containing N unscaled complex bins.
Throws:
    `FftException` on validation failure or short allocation. Allocator
    exceptions propagate. External kernel exceptions propagate.
+/
alias makeFft = FftOps.preparedMake;

/++
`tryMakeFft(allocator, input)` computes the full complex spectrum.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N complex samples, preserved.))
)
Returns:
    An `FftResult` with an allocator-backed `Complex!T[]` containing N
    unscaled complex bins. On failure, the status identifies the error and the
    array is null.
Throws:
    Allocator exceptions propagate.
+/
alias tryMakeFft = FftOps.tryMake;

/++
`plan.tryMakeFft(allocator, input)` computes the full complex spectrum.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N complex samples, preserved.))
)
Returns:
    An `FftResult` with an allocator-backed `Complex!T[]` containing N
    unscaled complex bins. On failure, the status identifies the error and the
    array is null.
Throws:
    Allocator exceptions propagate. External kernel exceptions propagate.
+/
alias tryMakeFft = FftOps.tryPreparedMake;

/++
`fftInto(input, output, work)` computes the full complex spectrum.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `input`) $(TD N complex samples, preserved unless used in place.))
    $(TR $(TD `output`) $(TD Destination for N unscaled complex bins. May equal input exactly.
        Partial overlap is invalid.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `fftWorkspaceLength!T(N)`
        complex elements.))
)
Returns:
    `void`. The transform writes the result to `output`.
Throws:
    `FftException` on validation failure.
+/
alias fftInto = FftOps.into;

/++
`plan.fftInto(input, output, work)` computes the full complex spectrum.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `input`) $(TD N complex samples, preserved unless used in place.))
    $(TR $(TD `output`) $(TD Destination for N unscaled complex bins. May equal input exactly if
        `plan.inPlace` is true.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `plan.scratchLength` complex
        elements.))
)
Returns:
    `void`. The transform writes the result to `output`.
Throws:
    `FftException` on validation failure. External kernel exceptions propagate.
    The output may be partially written.
+/
alias fftInto = FftOps.preparedInto;

/++
`tryFftInto(input, output, work)` computes the full complex spectrum.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `input`) $(TD N complex samples, preserved unless used in place.))
    $(TR $(TD `output`) $(TD Destination for N unscaled complex bins. May equal input exactly.
        Partial overlap is invalid.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `fftWorkspaceLength!T(N)`
        complex elements.))
)
Returns:
    `FftStatus.success` after writing the output. On validation failure, returns
    a failure status and leaves the destination unchanged.
+/
alias tryFftInto = FftOps.tryInto;

/++
`plan.tryFftInto(input, output, work)` computes the full complex spectrum.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `input`) $(TD N complex samples, preserved unless used in place.))
    $(TR $(TD `output`) $(TD Destination for N unscaled complex bins. May equal input exactly if
        `plan.inPlace` is true.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `plan.scratchLength` complex
        elements.))
)
Returns:
    `FftStatus.success` after writing the output. On validation failure, returns
    a failure status and leaves the destination unchanged.
Throws:
    External kernel exceptions propagate. The output may be partially written.
+/
alias tryFftInto = FftOps.tryPreparedInto;

private alias IfftOps = Operations!(dfft.ifft, dfft.tryIfft, dfft.makeIfft,
    dfft.tryMakeIfft, dfft.ifftInto, dfft.tryIfftInto);

/++
`ifft(input)` reconstructs a complex signal.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `input`) $(TD N complex bins, preserved.))
)
Returns:
    A garbage-collected `Complex!T[]` containing N normalized complex samples.
Throws:
    `FftException` on validation failure.
+/
alias ifft = IfftOps.result;

/++
`plan.ifft(input)` reconstructs a complex signal.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `input`) $(TD N complex bins, preserved.))
)
Returns:
    A garbage-collected `Complex!T[]` containing N normalized complex samples.
Throws:
    `FftException` on validation failure. External kernel exceptions propagate.
+/
alias ifft = IfftOps.preparedResult;

/++
`tryIfft(input)` reconstructs a complex signal.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `input`) $(TD N complex bins, preserved.))
)
Returns:
    An `FftResult` with a garbage-collected `Complex!T[]` containing N
    normalized complex samples. On failure, the status identifies the error and
    the array is null.
+/
alias tryIfft = IfftOps.tryResult;

/++
`plan.tryIfft(input)` reconstructs a complex signal.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `input`) $(TD N complex bins, preserved.))
)
Returns:
    An `FftResult` with a garbage-collected `Complex!T[]` containing N
    normalized complex samples. On failure, the status identifies the error and
    the array is null.
Throws:
    External kernel exceptions propagate.
+/
alias tryIfft = IfftOps.tryPreparedResult;

/++
`makeIfft(allocator, input)` reconstructs a complex signal.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N complex bins, preserved.))
)
Returns:
    An allocator-backed `Complex!T[]` containing N normalized complex samples.
Throws:
    `FftException` on validation failure or short allocation. Allocator
    exceptions propagate.
+/
alias makeIfft = IfftOps.make;

/++
`plan.makeIfft(allocator, input)` reconstructs a complex signal.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N complex bins, preserved.))
)
Returns:
    An allocator-backed `Complex!T[]` containing N normalized complex samples.
Throws:
    `FftException` on validation failure or short allocation. Allocator
    exceptions propagate. External kernel exceptions propagate.
+/
alias makeIfft = IfftOps.preparedMake;

/++
`tryMakeIfft(allocator, input)` reconstructs a complex signal.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N complex bins, preserved.))
)
Returns:
    An `FftResult` with an allocator-backed `Complex!T[]` containing N
    normalized complex samples. On failure, the status identifies the error and
    the array is null.
Throws:
    Allocator exceptions propagate.
+/
alias tryMakeIfft = IfftOps.tryMake;

/++
`plan.tryMakeIfft(allocator, input)` reconstructs a complex signal.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N complex bins, preserved.))
)
Returns:
    An `FftResult` with an allocator-backed `Complex!T[]` containing N
    normalized complex samples. On failure, the status identifies the error and
    the array is null.
Throws:
    Allocator exceptions propagate. External kernel exceptions propagate.
+/
alias tryMakeIfft = IfftOps.tryPreparedMake;

/++
`ifftInto(input, output, work)` reconstructs a complex signal.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `input`) $(TD N complex bins, preserved unless used in place.))
    $(TR $(TD `output`) $(TD Destination for N normalized complex samples. May equal input
        exactly. Partial overlap is invalid.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `fftWorkspaceLength!T(N)`
        complex elements.))
)
Returns:
    `void`. The transform writes the result to `output`.
Throws:
    `FftException` on validation failure.
+/
alias ifftInto = IfftOps.into;

/++
`plan.ifftInto(input, output, work)` reconstructs a complex signal.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `input`) $(TD N complex bins, preserved unless used in place.))
    $(TR $(TD `output`) $(TD Destination for N normalized complex samples. May equal input
        exactly if `plan.inPlace` is true.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `plan.scratchLength` complex
        elements.))
)
Returns:
    `void`. The transform writes the result to `output`.
Throws:
    `FftException` on validation failure. External kernel exceptions propagate.
    The output may be partially written.
+/
alias ifftInto = IfftOps.preparedInto;

/++
`tryIfftInto(input, output, work)` reconstructs a complex signal.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `input`) $(TD N complex bins, preserved unless used in place.))
    $(TR $(TD `output`) $(TD Destination for N normalized complex samples. May equal input
        exactly. Partial overlap is invalid.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `fftWorkspaceLength!T(N)`
        complex elements.))
)
Returns:
    `FftStatus.success` after writing the output. On validation failure, returns
    a failure status and leaves the destination unchanged.
+/
alias tryIfftInto = IfftOps.tryInto;

/++
`plan.tryIfftInto(input, output, work)` reconstructs a complex signal.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `plan`) $(TD Complex plan for N samples.))
    $(TR $(TD `input`) $(TD N complex bins, preserved unless used in place.))
    $(TR $(TD `output`) $(TD Destination for N normalized complex samples. May equal input
        exactly if `plan.inPlace` is true.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `plan.scratchLength` complex
        elements.))
)
Returns:
    `FftStatus.success` after writing the output. On validation failure, returns
    a failure status and leaves the destination unchanged.
Throws:
    External kernel exceptions propagate. The output may be partially written.
+/
alias tryIfftInto = IfftOps.tryPreparedInto;

private alias RfftOps = Operations!(dfft.rfft, dfft.tryRfft, dfft.makeRfft,
    dfft.tryMakeRfft, dfft.rfftInto, dfft.tryRfftInto);

/++
`rfft(input)` computes the nonnegative frequencies of a real signal.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
)
Returns:
    A garbage-collected `Complex!T[]` containing N / 2 + 1 unscaled complex
    bins.
Throws:
    `FftException` on validation failure.
+/
alias rfft = RfftOps.result;

/++
`plan.rfft(input)` computes the nonnegative frequencies of a real signal.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
)
Returns:
    A garbage-collected `Complex!T[]` containing N / 2 + 1 unscaled complex
    bins.
Throws:
    `FftException` on validation failure. External kernel exceptions propagate.
+/
alias rfft = RfftOps.preparedResult;

/++
`tryRfft(input)` computes the nonnegative frequencies of a real signal.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
)
Returns:
    An `FftResult` with a garbage-collected `Complex!T[]` containing N / 2
    + 1 unscaled complex bins. On failure, the status identifies the error and
    the array is null.
+/
alias tryRfft = RfftOps.tryResult;

/++
`plan.tryRfft(input)` computes the nonnegative frequencies of a real signal.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
)
Returns:
    An `FftResult` with a garbage-collected `Complex!T[]` containing N / 2
    + 1 unscaled complex bins. On failure, the status identifies the error and
    the array is null.
Throws:
    External kernel exceptions propagate.
+/
alias tryRfft = RfftOps.tryPreparedResult;

/++
`makeRfft(allocator, input)` computes the nonnegative frequencies of a real
signal.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
)
Returns:
    An allocator-backed `Complex!T[]` containing N / 2 + 1 unscaled complex
    bins.
Throws:
    `FftException` on validation failure or short allocation. Allocator
    exceptions propagate.
+/
alias makeRfft = RfftOps.make;

/++
`plan.makeRfft(allocator, input)` computes the nonnegative frequencies of a
real signal.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
)
Returns:
    An allocator-backed `Complex!T[]` containing N / 2 + 1 unscaled complex
    bins.
Throws:
    `FftException` on validation failure or short allocation. Allocator
    exceptions propagate. External kernel exceptions propagate.
+/
alias makeRfft = RfftOps.preparedMake;

/++
`tryMakeRfft(allocator, input)` computes the nonnegative frequencies of a real
signal.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
)
Returns:
    An `FftResult` with an allocator-backed `Complex!T[]` containing N / 2
    + 1 unscaled complex bins. On failure, the status identifies the error and
    the array is null.
Throws:
    Allocator exceptions propagate.
+/
alias tryMakeRfft = RfftOps.tryMake;

/++
`plan.tryMakeRfft(allocator, input)` computes the nonnegative frequencies of a
real signal.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
)
Returns:
    An `FftResult` with an allocator-backed `Complex!T[]` containing N / 2
    + 1 unscaled complex bins. On failure, the status identifies the error and
    the array is null.
Throws:
    Allocator exceptions propagate. External kernel exceptions propagate.
+/
alias tryMakeRfft = RfftOps.tryPreparedMake;

/++
`rfftInto(input, output, work)` computes the nonnegative frequencies of a real
signal.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
    $(TR $(TD `output`) $(TD Destination for N / 2 + 1 unscaled complex bins. Keep disjoint from
        input.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `rfftWorkspaceLength!T(N)`
        complex elements.))
)
Returns:
    `void`. The transform writes the result to `output`.
Throws:
    `FftException` on validation failure.
+/
alias rfftInto = RfftOps.into;

/++
`plan.rfftInto(input, output, work)` computes the nonnegative frequencies of a
real signal.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
    $(TR $(TD `output`) $(TD Destination for N / 2 + 1 unscaled complex bins. Keep disjoint from
        input.))
    $(TR $(TD `work`) $(TD Optional disjoint scratch in complex elements. Use
        `plan.forwardScratchLength` for a real plan or `plan.realScratchLength`
        for a complex plan.))
)
Returns:
    `void`. The transform writes the result to `output`.
Throws:
    `FftException` on validation failure. External kernel exceptions propagate.
    The real adapter runs the kernel in scratch and copies the result to
    the destination only after success.
+/
alias rfftInto = RfftOps.preparedInto;

/++
`tryRfftInto(input, output, work)` computes the nonnegative frequencies of a
real signal.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
    $(TR $(TD `output`) $(TD Destination for N / 2 + 1 unscaled complex bins. Keep disjoint from
        input.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `rfftWorkspaceLength!T(N)`
        complex elements.))
)
Returns:
    `FftStatus.success` after writing the output. On validation failure, returns
    a failure status and leaves the destination unchanged.
+/
alias tryRfftInto = RfftOps.tryInto;

/++
`plan.tryRfftInto(input, output, work)` computes the nonnegative frequencies
of a real signal.

At least one buffer must be a contiguous Mir vector or `RCArray`.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `input`) $(TD N real samples, preserved.))
    $(TR $(TD `output`) $(TD Destination for N / 2 + 1 unscaled complex bins. Keep disjoint from
        input.))
    $(TR $(TD `work`) $(TD Optional disjoint scratch in complex elements. Use
        `plan.forwardScratchLength` for a real plan or `plan.realScratchLength`
        for a complex plan.))
)
Returns:
    `FftStatus.success` after writing the output. On validation failure, returns
    a failure status and leaves the destination unchanged.
Throws:
    External kernel exceptions propagate. The real adapter runs the kernel in
    scratch and copies the result to the destination only after success.
+/
alias tryRfftInto = RfftOps.tryPreparedInto;

private alias IrfftOps = Operations!(dfft.irfft, dfft.tryIrfft, dfft.makeIrfft,
    dfft.tryMakeIrfft, dfft.irfftInto, dfft.tryIrfftInto, true);

/++
`irfft(input, n)` reconstructs a real signal from its half spectrum.

Pass the original sample count to distinguish odd and even lengths.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
    $(TR $(TD `n`) $(TD Original positive real sample count N.))
)
Returns:
    A garbage-collected `T[]` containing N normalized real samples.
Throws:
    `FftException` on validation failure.
+/
alias irfft = IrfftOps.result;

/++
`plan.irfft(input)` reconstructs a real signal from its half spectrum.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
)
Returns:
    A garbage-collected `T[]` containing N normalized real samples.
Throws:
    `FftException` on validation failure. External kernel exceptions propagate.
+/
alias irfft = IrfftOps.preparedResult;

/++
`tryIrfft(input, n)` reconstructs a real signal from its half spectrum.

Pass the original sample count to distinguish odd and even lengths.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
    $(TR $(TD `n`) $(TD Original positive real sample count N.))
)
Returns:
    An `FftResult` with a garbage-collected `T[]` containing N normalized
    real samples. On failure, the status identifies the error and the array is
    null.
+/
alias tryIrfft = IrfftOps.tryResult;

/++
`plan.tryIrfft(input)` reconstructs a real signal from its half spectrum.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
)
Returns:
    An `FftResult` with a garbage-collected `T[]` containing N normalized
    real samples. On failure, the status identifies the error and the array is
    null.
Throws:
    External kernel exceptions propagate.
+/
alias tryIrfft = IrfftOps.tryPreparedResult;

/++
`makeIrfft(allocator, input, n)` reconstructs a real signal from its half
spectrum.

Dispose of a successful result with the same allocator.

Pass the original sample count to distinguish odd and even lengths.

Parameters:
$(TABLE
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
    $(TR $(TD `n`) $(TD Original positive real sample count N.))
)
Returns:
    An allocator-backed `T[]` containing N normalized real samples.
Throws:
    `FftException` on validation failure or short allocation. Allocator
    exceptions propagate.
+/
alias makeIrfft = IrfftOps.make;

/++
`plan.makeIrfft(allocator, input)` reconstructs a real signal from its half
spectrum.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
)
Returns:
    An allocator-backed `T[]` containing N normalized real samples.
Throws:
    `FftException` on validation failure or short allocation. Allocator
    exceptions propagate. External kernel exceptions propagate.
+/
alias makeIrfft = IrfftOps.preparedMake;

/++
`tryMakeIrfft(allocator, input, n)` reconstructs a real signal from its half
spectrum.

Dispose of a successful result with the same allocator.

Pass the original sample count to distinguish odd and even lengths.

Parameters:
$(TABLE
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
    $(TR $(TD `n`) $(TD Original positive real sample count N.))
)
Returns:
    An `FftResult` with an allocator-backed `T[]` containing N normalized
    real samples. On failure, the status identifies the error and the array is
    null.
Throws:
    Allocator exceptions propagate.
+/
alias tryMakeIrfft = IrfftOps.tryMake;

/++
`plan.tryMakeIrfft(allocator, input)` reconstructs a real signal from its half
spectrum.

Dispose of a successful result with the same allocator.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `B`) $(TD Phobos allocator type.))
    $(TR $(TD `A`) $(TD Contiguous Mir vector or `RCArray` type.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `allocator`) $(TD Supplies the result and any temporary storage.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
)
Returns:
    An `FftResult` with an allocator-backed `T[]` containing N normalized
    real samples. On failure, the status identifies the error and the array is
    null.
Throws:
    Allocator exceptions propagate. External kernel exceptions propagate.
+/
alias tryMakeIrfft = IrfftOps.tryPreparedMake;

/++
`irfftInto(input, output, work)` reconstructs a real signal from its half
spectrum.

At least one buffer must be a contiguous Mir vector or `RCArray`.
The output length determines N.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
    $(TR $(TD `output`) $(TD Destination for N normalized real samples. Keep disjoint from
        input.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `irfftWorkspaceLength!T(N)`
        complex elements.))
)
Returns:
    `void`. The transform writes the result to `output`.
Throws:
    `FftException` on validation failure.
+/
alias irfftInto = IrfftOps.into;

/++
`plan.irfftInto(input, output, work)` reconstructs a real signal from its half
spectrum.

At least one buffer must be a contiguous Mir vector or `RCArray`.
The output must contain exactly `plan.length` real samples.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
    $(TR $(TD `output`) $(TD Destination for N normalized real samples. Keep disjoint from
        input.))
    $(TR $(TD `work`) $(TD Optional disjoint scratch in complex elements. Use
        `plan.scratchLength` for a real plan or `plan.realScratchLength` for a
        complex plan.))
)
Returns:
    `void`. The transform writes the result to `output`.
Throws:
    `FftException` on validation failure. External kernel exceptions propagate.
    The real adapter runs the kernel in scratch and copies the result to
    the destination only after success.
+/
alias irfftInto = IrfftOps.preparedInto;

/++
`tryIrfftInto(input, output, work)` reconstructs a real signal from its half
spectrum.

At least one buffer must be a contiguous Mir vector or `RCArray`.
The output length determines N.

Parameters:
$(TABLE
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
    $(TR $(TD `output`) $(TD Destination for N normalized real samples. Keep disjoint from
        input.))
    $(TR $(TD `work`) $(TD Optional disjoint workspace of at least `irfftWorkspaceLength!T(N)`
        complex elements.))
)
Returns:
    `FftStatus.success` after writing the output. On validation failure, returns
    a failure status and leaves the destination unchanged.
+/
alias tryIrfftInto = IrfftOps.tryInto;

/++
`plan.tryIrfftInto(input, output, work)` reconstructs a real signal from its
half spectrum.

At least one buffer must be a contiguous Mir vector or `RCArray`.
The output must contain exactly `plan.length` real samples.

Parameters:
$(TABLE
    $(TR $(TD `P`) $(TD Type of the prepared plan.))
    $(TR $(TD `A`) $(TD Input buffer type.))
    $(TR $(TD `B`) $(TD Mutable output buffer type.))
    $(TR $(TD `W`) $(TD Optional complex buffer type or `typeof(null)`.))
    $(TR $(TD `plan`) $(TD Real or complex plan for N samples.))
    $(TR $(TD `input`) $(TD N / 2 + 1 complex bins, preserved.))
    $(TR $(TD `output`) $(TD Destination for N normalized real samples. Keep disjoint from
        input.))
    $(TR $(TD `work`) $(TD Optional disjoint scratch in complex elements. Use
        `plan.scratchLength` for a real plan or `plan.realScratchLength` for a
        complex plan.))
)
Returns:
    `FftStatus.success` after writing the output. On validation failure, returns
    a failure status and leaves the destination unchanged.
Throws:
    External kernel exceptions propagate. The real adapter runs the kernel in
    scratch and copies the result to the destination only after success.
+/
alias tryIrfftInto = IrfftOps.tryPreparedInto;
