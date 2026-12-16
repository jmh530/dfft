// Experimental one-off real transforms with explicit storage policies.
module real_storage;

import fft_allocation : allocateTransform;
import dfft : GeneralRealPlan, RealLayout;
import std.complex : Complex;

private enum scalar(T) = is(T == float) || is(T == double);

private size_t required(bool inverse, T)(RealLayout!T spec) @safe pure nothrow @nogc
{
    const scratch = inverse ? spec.scratchLength : spec.forwardScratchLength;
    if (!spec.length || scratch > size_t.max / (Complex!T).sizeof - spec.tableLength)
        return size_t.max;
    return spec.tableLength + scratch;
}

/++ Params:
        T = float or double.
        n = Original positive real sample count.
    Returns: Number of Complex!T elements for rfftInto, including tables
        and forward scratch. A singleton needs zero. Invalid or overflowing
        sizes return size_t.max.
+/
size_t rfftWorkspaceLength(T)(size_t n) @safe pure nothrow @nogc
    if (scalar!T)
{
    return required!false(GeneralRealPlan!T.requirements(n));
}

/++ Params:
        T = float or double.
        input = Preserved N real samples.
        output = Disjoint destination for exactly N / 2 + 1 unscaled complex bins.
        workspace = Disjoint buffer of at least rfftWorkspaceLength!T(N)
            complex elements. Its contents are overwritten.
    Returns: True on success. False for invalid lengths or insufficient
        workspace, leaving output unchanged. No allocation.
+/
bool rfftInto(T)(scope const(T)[] input, scope Complex!T[] output,
    scope Complex!T[] workspace) @safe pure nothrow @nogc
    if (scalar!T)
{
    const spec = GeneralRealPlan!T.requirements(input.length);
    const count = required!false(spec);
    if (count == size_t.max || output.length != spec.bins || workspace.length < count)
        return false;
    auto tables = workspace[0 .. spec.tableLength];
    spec.initialize(tables);
    spec.forward(tables, input, output, workspace[spec.tableLength .. count]);
    return true;
}

/++ Params:
        T = float or double.
        input = Preserved N real samples.
        output = Disjoint destination for exactly N / 2 + 1 unscaled complex bins.
    Returns: True on success, false for invalid lengths with output unchanged.
        Uses GC storage for nonempty temporary tables and scratch.
+/
bool rfftInto(T)(scope const(T)[] input, scope Complex!T[] output) @safe pure nothrow
    if (scalar!T)
{
    const count = rfftWorkspaceLength!T(input.length);
    if (count == size_t.max || output.length != input.length / 2 + 1) return false;
    return rfftInto(input, output, new Complex!T[count]);
}

/++ Params:
        A = Phobos-compatible allocator type.
        T = float or double.
        allocator = Supplies both output and temporary storage. Keep it alive
            until the returned array has been disposed with the same allocator.
        input = Preserved N real samples.
    Returns: Native array of N / 2 + 1 unscaled complex bins, or null on invalid lengths
        or a short allocation. Temporary storage is disposed before return.
    Throws: Propagates allocator exceptions.
+/
Complex!T[] makeRfft(A, T)(ref A allocator, scope const(T)[] input)
    if (scalar!T)
{
    const count = rfftWorkspaceLength!T(input.length);
    if (count == size_t.max) return null;
    return allocateTransform!(rfftInto, T, T, Complex!T)(allocator, input, input.length / 2 + 1, count);
}

/++ Params:
        T = float or double.
        n = Original positive real sample count.
    Returns: Number of Complex!T elements for irfftInto, including tables
        and inverse scratch. A singleton needs zero. Invalid or overflowing
        sizes return size_t.max.
+/
size_t irfftWorkspaceLength(T)(size_t n) @safe pure nothrow @nogc
    if (scalar!T)
{
    return required!true(GeneralRealPlan!T.requirements(n));
}

/++ Params:
        T = float or double.
        input = Preserved N / 2 + 1 nonnegative bins.
        output = Disjoint destination for exactly N normalized real samples.
        workspace = Disjoint buffer of at least irfftWorkspaceLength!T(N)
            complex elements. Its contents are overwritten.
    Returns: True on success. False for invalid lengths or insufficient
        workspace, leaving output unchanged. No allocation.
+/
bool irfftInto(T)(scope const(Complex!T)[] input, scope T[] output,
    scope Complex!T[] workspace) @safe pure nothrow @nogc
    if (scalar!T)
{
    const spec = GeneralRealPlan!T.requirements(output.length);
    const count = required!true(spec);
    if (count == size_t.max || input.length != spec.bins || workspace.length < count)
        return false;
    auto tables = workspace[0 .. spec.tableLength];
    spec.initialize(tables);
    spec.inverse(tables, input, output, workspace[spec.tableLength .. count]);
    return true;
}

/++ Params:
        T = float or double.
        input = Preserved N / 2 + 1 nonnegative bins.
        output = Disjoint destination for exactly N normalized real samples.
    Returns: True on success, false for invalid lengths with output unchanged.
        Uses GC storage for nonempty temporary tables and scratch.
+/
bool irfftInto(T)(scope const(Complex!T)[] input, scope T[] output) @safe pure nothrow
    if (scalar!T)
{
    const count = irfftWorkspaceLength!T(output.length);
    if (count == size_t.max || input.length != output.length / 2 + 1) return false;
    return irfftInto(input, output, new Complex!T[count]);
}

/++ Params:
        A = Phobos-compatible allocator type.
        T = float or double.
        allocator = Supplies both output and temporary storage. Keep it alive
            until the returned array has been disposed with the same allocator.
        input = Preserved N / 2 + 1 nonnegative bins.
        n = Original positive real sample count N.
    Returns: Native array of N normalized real samples, or null on invalid lengths
        or a short allocation. Temporary storage is disposed before return.
    Throws: Propagates allocator exceptions.
+/
T[] makeIrfft(A, T)(ref A allocator, scope const(Complex!T)[] input, size_t n)
    if (scalar!T)
{
    const count = irfftWorkspaceLength!T(n);
    if (count == size_t.max || input.length != n / 2 + 1) return null;
    return allocateTransform!(irfftInto, T, Complex!T, T)(allocator, input, n, count);
}
