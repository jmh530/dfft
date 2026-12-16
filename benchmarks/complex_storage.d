// Experimental complex one-off transforms. Both directions use the same workspace.
module complex_storage;

import dfft : GeneralPlan, ComplexLayout;
import fft_allocation : allocateTransform;
import std.complex : Complex;
import std.array : overlap;

private enum scalar(T) = is(T == float) || is(T == double);

private size_t required(T)(ComplexLayout!T spec) @safe pure nothrow @nogc
{
    if (!spec.length || spec.scratchLength > size_t.max / (Complex!T).sizeof - spec.tableLength)
        return size_t.max;
    return spec.tableLength + spec.scratchLength;
}

/++ Params:
        T = float or double.
        n = Positive number of complex samples.
    Returns: Combined table and scratch count in Complex!T elements for
        fftInto or ifftInto. Zero for a singleton, size_t.max on invalid
        lengths or overflow.
+/
size_t fftWorkspaceLength(T)(size_t n) @safe pure nothrow @nogc
    if (scalar!T)
{
    return required(GeneralPlan!T.requirements(n));
}

private bool execute(bool inverse, T)(scope const(Complex!T)[] input,
    scope Complex!T[] output, scope Complex!T[] workspace) @safe pure nothrow @nogc
{
    const spec = GeneralPlan!T.requirements(input.length);
    const count = required(spec);
    if (count == size_t.max || output.length != input.length || workspace.length < count)
        return false;
    const inPlace = input.ptr == output.ptr;
    if ((!inPlace && overlap(input, output).length)
        || overlap(workspace, input).length || overlap(workspace, output).length)
        return false;

    auto tables = workspace[0 .. spec.tableLength];
    auto scratch = workspace[spec.tableLength .. count];
    spec.initialize(tables);
    if (!inPlace) output[] = input[];
    static if (inverse) spec.inverse(tables, output, scratch);
    else spec.forward(tables, output, scratch);
    return true;
}

/++ Params:
        T = float or double.
        input = N complex samples, preserved unless used as output.
        output = Exactly N unscaled complex bins. May be identical to input.
        workspace = Disjoint buffer of at least fftWorkspaceLength!T(N)
            complex elements. The required prefix is overwritten.
    Returns: True on success. Invalid lengths, partial input/output overlap,
        overlapping or short workspace return false without writing. No allocation.
+/
bool fftInto(T)(scope const(Complex!T)[] input, scope Complex!T[] output,
    scope Complex!T[] workspace) @safe pure nothrow @nogc
    if (scalar!T)
{
    return execute!false(input, output, workspace);
}

/++ Params:
        T = float or double.
        input = N complex samples, preserved unless used as output.
        output = Exactly N unscaled complex bins. May be identical to input.
    Returns: True on success. Invalid lengths or partial overlap return false
        without writing. Nonempty temporary storage uses the GC.
+/
bool fftInto(T)(scope const(Complex!T)[] input, scope Complex!T[] output)
    @safe pure nothrow
    if (scalar!T)
{
    const count = fftWorkspaceLength!T(input.length);
    if (count == size_t.max || input.length != output.length) return false;
    return fftInto(input, output, new Complex!T[count]);
}

/++ Params:
        A = Phobos-compatible allocator type.
        T = float or double.
        allocator = Supplies the result and temporary storage. Dispose the
            returned array with this allocator before it goes out of scope.
        input = N complex samples, preserved.
    Returns: Native array of N unscaled complex bins, or null for invalid
        lengths or short allocations. Temporary storage is released before return.
    Throws: Propagates allocator exceptions.
+/
Complex!T[] makeFft(A, T)(ref A allocator, scope const(Complex!T)[] input)
    if (scalar!T)
{
    const count = fftWorkspaceLength!T(input.length);
    if (count == size_t.max) return null;
    alias Z = Complex!T;
    return allocateTransform!(fftInto, T, Z, Z)(allocator, input, input.length, count);
}

/++ Params:
        T = float or double.
        input = N natural-order bins, preserved unless used as output.
        output = Exactly N normalized complex samples. May be identical to input.
        workspace = Disjoint buffer of at least fftWorkspaceLength!T(N)
            complex elements. The required prefix is overwritten.
    Returns: True on success. Invalid lengths, partial input/output overlap,
        overlapping or short workspace return false without writing. No allocation.
+/
bool ifftInto(T)(scope const(Complex!T)[] input, scope Complex!T[] output,
    scope Complex!T[] workspace) @safe pure nothrow @nogc
    if (scalar!T)
{
    return execute!true(input, output, workspace);
}

/++ Params:
        T = float or double.
        input = N natural-order bins, preserved unless used as output.
        output = Exactly N normalized complex samples. May be identical to input.
    Returns: True on success. Invalid lengths or partial overlap return false
        without writing. Nonempty temporary storage uses the GC.
+/
bool ifftInto(T)(scope const(Complex!T)[] input, scope Complex!T[] output)
    @safe pure nothrow
    if (scalar!T)
{
    const count = fftWorkspaceLength!T(input.length);
    if (count == size_t.max || input.length != output.length) return false;
    return ifftInto(input, output, new Complex!T[count]);
}

/++ Params:
        A = Phobos-compatible allocator type.
        T = float or double.
        allocator = Supplies the result and temporary storage. Dispose the
            returned array with this allocator before it goes out of scope.
        input = N natural-order bins, preserved.
    Returns: Native array of N normalized complex samples, or null for invalid
        lengths or short allocations. Temporary storage is released before return.
    Throws: Propagates allocator exceptions.
+/
Complex!T[] makeIfft(A, T)(ref A allocator, scope const(Complex!T)[] input)
    if (scalar!T)
{
    const count = fftWorkspaceLength!T(input.length);
    if (count == size_t.max) return null;
    alias Z = Complex!T;
    return allocateTransform!(ifftInto, T, Z, Z)(allocator, input, input.length, count);
}
