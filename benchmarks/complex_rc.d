// Optional Mir integration for complex one-off transforms.
module complex_rc;

import mir.rc.array : RCArray;
import mir.ndslice.slice : Slice;
import complex_storage : fftInto, ifftInto, fftWorkspaceLength;
import std.complex : Complex;

private enum scalar(T) = is(T == float) || is(T == double);

/++ Params:
        T = float or double.
        input = Native array or RCArray of N complex samples, preserved.
    Returns: RCArray of N unscaled complex bins, empty for invalid lengths.
        Temporary storage is also RC.
    Throws: Propagates Mir allocation errors.
+/
RCArray!(Complex!T) rcFft(T)(scope const(Complex!T)[] input) @safe @nogc
    if (scalar!T)
{
    alias Owner = RCArray!(Complex!T);
    const count = fftWorkspaceLength!T(input.length);
    if (count == size_t.max) return Owner.init;
    auto output = Owner(input.length);
    auto work = Owner(count);
    if (!fftInto(input, output[], work[])) return Owner.init;
    return output;
}

/// ditto
auto rcFft(T)(scope auto ref const(RCArray!(Complex!T)) input) @safe @nogc
    if (scalar!T)
{
    return rcFft(input[]);
}

/++ Params:
        Iterator = Mir iterator over Complex!float or Complex!double.
        input = Contiguous vector of N complex samples, preserved.
    Returns: Contiguous RC slice of N unscaled complex bins, empty for invalid lengths.
    Throws: Propagates Mir allocation errors.
+/
auto rcFft(Iterator)(scope auto ref const(Slice!(Iterator, 1)) input) @safe @nogc
{
    return rcFft(input.lightScope.field).asSlice;
}

/++ Params:
        T = float or double.
        input = Native array or RCArray of N natural-order bins, preserved.
    Returns: RCArray of N normalized complex samples, empty for invalid lengths.
        Temporary storage is also RC.
    Throws: Propagates Mir allocation errors.
+/
RCArray!(Complex!T) rcIfft(T)(scope const(Complex!T)[] input) @safe @nogc
    if (scalar!T)
{
    alias Owner = RCArray!(Complex!T);
    const count = fftWorkspaceLength!T(input.length);
    if (count == size_t.max) return Owner.init;
    auto output = Owner(input.length);
    auto work = Owner(count);
    if (!ifftInto(input, output[], work[])) return Owner.init;
    return output;
}

/// ditto
auto rcIfft(T)(scope auto ref const(RCArray!(Complex!T)) input) @safe @nogc
    if (scalar!T)
{
    return rcIfft(input[]);
}

/++ Params:
        Iterator = Mir iterator over Complex!float or Complex!double.
        input = Contiguous vector of N natural-order bins, preserved.
    Returns: Contiguous RC slice of N normalized complex samples, empty for invalid lengths.
    Throws: Propagates Mir allocation errors.
+/
auto rcIfft(Iterator)(scope auto ref const(Slice!(Iterator, 1)) input) @safe @nogc
{
    return rcIfft(input.lightScope.field).asSlice;
}
