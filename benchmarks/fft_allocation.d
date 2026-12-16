// Shared implementation for the one-off allocator prototypes.
module fft_allocation;

import std.complex : Complex;

/++ Params:
        execute = Three-argument Into operation.
        T = Scalar precision of the transform.
        I, O = Input and result element types.
        A = Phobos-compatible allocator type.
        allocator = Owner of all requested storage.
        input = Preserved samples or bins.
        length = Positive result element count.
        count = Validated temporary count in complex elements.
    Returns: Result array to dispose with allocator, or null on failure.
    Throws: Propagates allocator exceptions.
+/
O[] allocateTransform(alias execute, T, I, O, A)(ref A allocator,
    scope const(I)[] input, size_t length, size_t count)
{
    import std.experimental.allocator : makeArray, dispose;

    auto output = allocator.makeArray!O(length);
    bool keep;
    scope(exit) if (!keep && output.length) allocator.dispose(output);
    if (output.length != length) return null;

    {
        Complex!T[] workspace;
        if (count) workspace = allocator.makeArray!(Complex!T)(count);
        scope(exit) if (workspace.length) allocator.dispose(workspace);
        if (workspace.length != count) return null;

        if (!execute(input, output, workspace)) return null;
    }
    keep = true;
    return output;
}
